"""CPU tensors and injected exceptions. No CUDA or model downloads."""
from types import SimpleNamespace

import pytest

from v9lib import rank_runtime


def test_real_logps_split_preserves_order_counts_rng_and_gradients(monkeypatch):
    torch = pytest.importorskip("torch")
    from srgc_rebuttal.torch_backend import TorchBackend

    class Decoder(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.tokens = torch.nn.Embedding(10, 5)
            self.limit = 10
            self.calls = []

        def forward(self, input_ids, **_):
            n = len(input_ids)
            self.calls.append(n)
            if n > self.limit:
                torch.rand(4)
                raise torch.cuda.OutOfMemoryError("injected forward")
            return SimpleNamespace(last_hidden_state=self.tokens(input_ids))

    monkeypatch.setenv("V9_SPLIT_LOGPS", "1")
    model = torch.nn.Module()
    model.model = Decoder()
    model.lm_head = torch.nn.Linear(5, 10)
    klass = rank_runtime.forward_class(TorchBackend)
    backend = klass(model, SimpleNamespace(pad_token_id=0), {}, None, score_parameters=list(model.named_parameters()))
    sequences = [torch.tensor([1, 2, 3]), torch.tensor([4, 5, 6, 7]), torch.tensor([2, 3, 8])]
    reference = backend._logps_batch(sequences, 1)
    sum(row.sum() for row in reference).backward()
    expected = [p.grad.clone() for p in model.parameters()]
    model.zero_grad()
    model.model.limit = 1
    model.model.calls.clear()
    backend.cost_meter.begin()
    before = torch.get_rng_state()
    result = backend._logps_batch(sequences, 1)
    assert torch.equal(before, torch.get_rng_state())
    assert model.model.calls == [3, 1, 2, 1, 1]
    assert backend.cost_meter.finish(0)["counts"] == {"forward_responses": 3}
    assert len(result) == len(reference)
    for got, want in zip(result, reference):
        torch.testing.assert_close(got, want)
    sum(row.sum() for row in result).backward()
    for p, want in zip(model.parameters(), expected):
        torch.testing.assert_close(p.grad, want)


@pytest.mark.parametrize("training,n,enabled,oom", [(True, 2, 1, True), (False, 1, 1, True),
                                                     (False, 2, 0, True), (False, 2, 1, False)])
def test_unsafe_or_non_oom_never_retries(training, n, enabled, oom, monkeypatch):
    torch = pytest.importorskip("torch")
    monkeypatch.setenv("V9_SPLIT_LOGPS", str(enabled))
    error = torch.cuda.OutOfMemoryError if oom else RuntimeError

    class Broken:
        model = SimpleNamespace(training=training)
        calls = 0

        def _logps_batch(self, sequences, start):
            self.calls += 1
            raise error("injected")

    wrapped = rank_runtime.forward_class(Broken)()
    with pytest.raises(error):
        wrapped._logps_batch([0] * n, 1)
    assert wrapped.calls == 1


def _two_ranks(rank, directory):
    from datetime import timedelta
    import os
    import random

    import numpy as np
    import torch
    from v9lib import collective_watch

    os.environ.update(RANK=str(rank), WORLD_SIZE="2", GLOO_SOCKET_IFNAME="lo")
    dist = torch.distributed
    collective_watch.install()
    dist.init_process_group("gloo", rank=rank, world_size=2, timeout=timedelta(seconds=30),
                            init_method=(directory / "group").as_uri())
    try:
        def draw():
            return random.random(), np.random.random(), torch.rand(1).item()

        random.seed(rank + 10)
        np.random.seed(rank + 20)
        torch.manual_seed(rank + 30)
        capture = rank_runtime.gather_rng(torch)
        expected = draw()
        if rank == 0:
            torch.save({"rank_rng": capture}, directory / "payload")
        dist.barrier()
        saved = torch.load(directory / "payload", map_location="cpu", weights_only=False)
        rank_runtime.restore(torch, rank_runtime.local_rng(saved, torch)["rng"]["rank_local"])
        assert draw() == expected
        value = torch.tensor(rank + 1)
        dist.all_reduce(value)
        assert value.item() == 3 and dist._switch_watch.active is None
    finally:
        dist.destroy_process_group()


def test_two_cpu_ranks_gather_restart_and_collective(tmp_path, monkeypatch):
    import multiprocessing
    import time
    torch = pytest.importorskip("torch")
    if not torch.distributed.is_gloo_available():
        pytest.skip("CPU Gloo required")
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")
    ctx = multiprocessing.get_context("spawn")
    ranks = [ctx.Process(target=_two_ranks, args=(i, tmp_path)) for i in range(2)]
    try:
        for child in ranks:
            child.start()
        deadline = time.monotonic() + 100
        for child in ranks:
            child.join(max(0, deadline - time.monotonic()))
        assert [child.exitcode for child in ranks] == [0, 0]
    finally:
        for child in ranks:
            if child.is_alive():
                child.kill()
                child.join(5)
