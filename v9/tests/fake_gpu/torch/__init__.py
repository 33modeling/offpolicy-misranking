"""A torch without a GPU for the tests of gpu_check: FAKE_GPU="0:ok,1:hang,2:ecc" says how each GPU id behaves.
once-*: the fault shows only the first time (FAKE_GPU_DIR holds the marks)."""
import os
import time
from pathlib import Path

GPU = os.environ.get("CUDA_VISIBLE_DEVICES", "")
KIND = dict(x.split(":") for x in os.environ.get("FAKE_GPU", "").split(",") if x).get(GPU, "ok")
if KIND.startswith("once-"):
    mark = Path(os.environ["FAKE_GPU_DIR"]) / f"seen-{GPU}"
    KIND = "ok" if mark.exists() else KIND[5:]
    mark.touch()
if KIND == "noimport":
    raise ImportError("libtorch_cuda.so: cannot open shared object file")
if KIND == "slowimport":
    time.sleep(60)
int64 = "int64"
__version__ = "2.7.1+cu126"


def set_num_threads(n):
    pass


class version:
    cuda = None if KIND == "cpu" else "12.6"


class cuda:
    class OutOfMemoryError(RuntimeError):
        pass

    @staticmethod
    def mem_get_info(k):
        return ((8 if KIND == "held" else 0.2 if KIND == "full" else 79) * 2 ** 30, 80 * 2 ** 30)

    @staticmethod
    def synchronize():
        pass


class Flag:
    def __init__(self, ok):
        self.ok = ok

    def all(self):
        return self.ok


class Tensor:
    def __init__(self, n=0, role=""):
        self.n, self.role = n, role

    def __len__(self):
        return self.n

    def __matmul__(self, other):
        return Tensor(self.n, "product")

    def __eq__(self, other):
        return Flag(not (KIND == "wrong" and self.role == "product" or KIND == "weak" and self.role == "product" and self.n > 2000 or KIND == "badmemory" and self.role == "memory"
                         or KIND == "badsum" and self.role == "sum"))

    def __getitem__(self, k):
        return self if isinstance(k, slice) else -1.0

    def __float__(self):
        return -1.0

    def bitwise_xor_(self, k):
        return self


def zeros(n, device):
    if KIND == "hang":
        time.sleep(600)
    if KIND == "stubborn":
        import signal
        signal.signal(signal.SIGTERM, signal.SIG_IGN)
        time.sleep(600)
    if KIND == "ecc":
        raise RuntimeError("CUDA error: uncorrectable ECC error encountered")
    if KIND == "lost":
        raise RuntimeError("No CUDA GPUs are available")
    if KIND == "crash":
        os.kill(os.getpid(), 11)
    if KIND == "oom":
        raise cuda.OutOfMemoryError("CUDA out of memory")
    return Tensor(n)


def ones(n, m, device):
    return Tensor(n)


def full(shape, value, device):
    return Tensor(shape[0], "sum")


def arange(a, b=None, device=None, dtype=None):
    return Tensor(1 << 25 if b is None else b - a, "memory" if b is None else "")
