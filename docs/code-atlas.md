# offpolicy-misranking · Code and operations

[README](../README.md) · [SVG](./code-atlas.svg) · [Git `cb405158e7`](https://github.com/33modeling/offpolicy-misranking/tree/cb405158e7005acb9e12a909065239b5b72fac6e)

Selected 275 of 1305 candidate files. Links open that exact revision. This is a static analysis.

![offpolicy-misranking · Source evidence](./code-atlas.svg)

## 01 · Data flow

Each site is independent. Follow the calls to check whether they share the same data.

- **Input** · `read_text` [`v10/v10lib/engine.py:42`](https://github.com/33modeling/offpolicy-misranking/blob/cb405158e7005acb9e12a909065239b5b72fac6e/v10/v10lib/engine.py#L42) · `read_text` [`srgc_research/cli.py:126`](https://github.com/33modeling/offpolicy-misranking/blob/cb405158e7005acb9e12a909065239b5b72fac6e/srgc_research/cli.py#L126)
- **Process** · `json.loads` [`v10/v10lib/engine.py:44`](https://github.com/33modeling/offpolicy-misranking/blob/cb405158e7005acb9e12a909065239b5b72fac6e/v10/v10lib/engine.py#L44) · `process_guard` [`srgc_research/cli.py:47`](https://github.com/33modeling/offpolicy-misranking/blob/cb405158e7005acb9e12a909065239b5b72fac6e/srgc_research/cli.py#L47)
- **Storage** · `localStorage` [`research-bug-board/app.js:113`](https://github.com/33modeling/offpolicy-misranking/blob/cb405158e7005acb9e12a909065239b5b72fac6e/research-bug-board/app.js#L113) · `write_text` [`srgc_research/followup/__main__.py:112`](https://github.com/33modeling/offpolicy-misranking/blob/cb405158e7005acb9e12a909065239b5b72fac6e/srgc_research/followup/__main__.py#L112)
- **Output** · `print` [`srgc_research/cli.py:64`](https://github.com/33modeling/offpolicy-misranking/blob/cb405158e7005acb9e12a909065239b5b72fac6e/srgc_research/cli.py#L64) · `renderAnalysis` [`research-bug-board/app.js:1`](https://github.com/33modeling/offpolicy-misranking/blob/cb405158e7005acb9e12a909065239b5b72fac6e/research-bug-board/app.js#L1)

## 02 · Call sequence

[`srgc_research/cli.py:218`](https://github.com/33modeling/offpolicy-misranking/blob/cb405158e7005acb9e12a909065239b5b72fac6e/srgc_research/cli.py#L218) · `main` · Call sites

1. [`ArgumentParser:219`](https://github.com/33modeling/offpolicy-misranking/blob/cb405158e7005acb9e12a909065239b5b72fac6e/srgc_research/cli.py#L219)
2. [`add_argument:220`](https://github.com/33modeling/offpolicy-misranking/blob/cb405158e7005acb9e12a909065239b5b72fac6e/srgc_research/cli.py#L220)
3. [`parse_args:224`](https://github.com/33modeling/offpolicy-misranking/blob/cb405158e7005acb9e12a909065239b5b72fac6e/srgc_research/cli.py#L224)
4. [`loads:231`](https://github.com/33modeling/offpolicy-misranking/blob/cb405158e7005acb9e12a909065239b5b72fac6e/srgc_research/cli.py#L231)
5. [`read_text:231`](https://github.com/33modeling/offpolicy-misranking/blob/cb405158e7005acb9e12a909065239b5b72fac6e/srgc_research/cli.py#L231)
6. [`values:232`](https://github.com/33modeling/offpolicy-misranking/blob/cb405158e7005acb9e12a909065239b5b72fac6e/srgc_research/cli.py#L232)

Listed in source order. Branches, nesting and asynchronous calls can change runtime order.

## 03 · Change impact

Inspect direct dependents and reachable tests before editing. Totals include transitive dependents.

- **[`srgc_rebuttal/plan.py`](https://github.com/33modeling/offpolicy-misranking/blob/cb405158e7005acb9e12a909065239b5b72fac6e/srgc_rebuttal/plan.py)** · Dependents 31 · [`scripts/run_srgc_qwen35.py`](https://github.com/33modeling/offpolicy-misranking/blob/cb405158e7005acb9e12a909065239b5b72fac6e/scripts/run_srgc_qwen35.py), [`scripts/run_srgc_rebuttal.py`](https://github.com/33modeling/offpolicy-misranking/blob/cb405158e7005acb9e12a909065239b5b72fac6e/scripts/run_srgc_rebuttal.py), [`scripts/srgc_extra_plan.py`](https://github.com/33modeling/offpolicy-misranking/blob/cb405158e7005acb9e12a909065239b5b72fac6e/scripts/srgc_extra_plan.py), [`scripts/srgc_idle.py`](https://github.com/33modeling/offpolicy-misranking/blob/cb405158e7005acb9e12a909065239b5b72fac6e/scripts/srgc_idle.py) …
- **[`srgc_rebuttal/runtime.py`](https://github.com/33modeling/offpolicy-misranking/blob/cb405158e7005acb9e12a909065239b5b72fac6e/srgc_rebuttal/runtime.py)** · Dependents 28 · [`scripts/run_srgc_qwen35.py`](https://github.com/33modeling/offpolicy-misranking/blob/cb405158e7005acb9e12a909065239b5b72fac6e/scripts/run_srgc_qwen35.py), [`scripts/srgc_extra_plan.py`](https://github.com/33modeling/offpolicy-misranking/blob/cb405158e7005acb9e12a909065239b5b72fac6e/scripts/srgc_extra_plan.py), [`scripts/srgc_idle.py`](https://github.com/33modeling/offpolicy-misranking/blob/cb405158e7005acb9e12a909065239b5b72fac6e/scripts/srgc_idle.py), [`scripts/srgc_multi_queue.py`](https://github.com/33modeling/offpolicy-misranking/blob/cb405158e7005acb9e12a909065239b5b72fac6e/scripts/srgc_multi_queue.py) …
  - Tests · [`tests/test_srgc_v8_nodes.py`](https://github.com/33modeling/offpolicy-misranking/blob/cb405158e7005acb9e12a909065239b5b72fac6e/tests/test_srgc_v8_nodes.py)
- **[`src/select_rules.py`](https://github.com/33modeling/offpolicy-misranking/blob/cb405158e7005acb9e12a909065239b5b72fac6e/src/select_rules.py)** · Dependents 40 · [`src/c2_sweep.py`](https://github.com/33modeling/offpolicy-misranking/blob/cb405158e7005acb9e12a909065239b5b72fac6e/src/c2_sweep.py), [`src/experiment.py`](https://github.com/33modeling/offpolicy-misranking/blob/cb405158e7005acb9e12a909065239b5b72fac6e/src/experiment.py), [`src/first_interval.py`](https://github.com/33modeling/offpolicy-misranking/blob/cb405158e7005acb9e12a909065239b5b72fac6e/src/first_interval.py), [`src/fixed_gate.py`](https://github.com/33modeling/offpolicy-misranking/blob/cb405158e7005acb9e12a909065239b5b72fac6e/src/fixed_gate.py) …
  - Tests · [`tests/test_contract.py`](https://github.com/33modeling/offpolicy-misranking/blob/cb405158e7005acb9e12a909065239b5b72fac6e/tests/test_contract.py), [`tests/test_first_interval.py`](https://github.com/33modeling/offpolicy-misranking/blob/cb405158e7005acb9e12a909065239b5b72fac6e/tests/test_first_interval.py), [`tests/test_fixed_gate.py`](https://github.com/33modeling/offpolicy-misranking/blob/cb405158e7005acb9e12a909065239b5b72fac6e/tests/test_fixed_gate.py) …
- **[`src/rollout.py`](https://github.com/33modeling/offpolicy-misranking/blob/cb405158e7005acb9e12a909065239b5b72fac6e/src/rollout.py)** · Dependents 38 · [`src/benchmark_eval.py`](https://github.com/33modeling/offpolicy-misranking/blob/cb405158e7005acb9e12a909065239b5b72fac6e/src/benchmark_eval.py), [`src/experiment.py`](https://github.com/33modeling/offpolicy-misranking/blob/cb405158e7005acb9e12a909065239b5b72fac6e/src/experiment.py), [`src/fixed_gate_worker.py`](https://github.com/33modeling/offpolicy-misranking/blob/cb405158e7005acb9e12a909065239b5b72fac6e/src/fixed_gate_worker.py), [`src/hybrid.py`](https://github.com/33modeling/offpolicy-misranking/blob/cb405158e7005acb9e12a909065239b5b72fac6e/src/hybrid.py) …
  - Tests · [`tests/fake_bench_eval.py`](https://github.com/33modeling/offpolicy-misranking/blob/cb405158e7005acb9e12a909065239b5b72fac6e/tests/fake_bench_eval.py), [`tests/fake_trainer.py`](https://github.com/33modeling/offpolicy-misranking/blob/cb405158e7005acb9e12a909065239b5b72fac6e/tests/fake_trainer.py), [`tests/test_benchmark_eval.py`](https://github.com/33modeling/offpolicy-misranking/blob/cb405158e7005acb9e12a909065239b5b72fac6e/tests/test_benchmark_eval.py) …
- **[`src/grads.py`](https://github.com/33modeling/offpolicy-misranking/blob/cb405158e7005acb9e12a909065239b5b72fac6e/src/grads.py)** · Dependents 41 · [`src/experiment.py`](https://github.com/33modeling/offpolicy-misranking/blob/cb405158e7005acb9e12a909065239b5b72fac6e/src/experiment.py), [`src/fixed_gate_worker.py`](https://github.com/33modeling/offpolicy-misranking/blob/cb405158e7005acb9e12a909065239b5b72fac6e/src/fixed_gate_worker.py), [`src/hybrid.py`](https://github.com/33modeling/offpolicy-misranking/blob/cb405158e7005acb9e12a909065239b5b72fac6e/src/hybrid.py), [`src/low_order_backend.py`](https://github.com/33modeling/offpolicy-misranking/blob/cb405158e7005acb9e12a909065239b5b72fac6e/src/low_order_backend.py) …
  - Tests · [`tests/fake_bench_eval.py`](https://github.com/33modeling/offpolicy-misranking/blob/cb405158e7005acb9e12a909065239b5b72fac6e/tests/fake_bench_eval.py), [`tests/fake_trainer.py`](https://github.com/33modeling/offpolicy-misranking/blob/cb405158e7005acb9e12a909065239b5b72fac6e/tests/fake_trainer.py), [`tests/test_benchmark_eval.py`](https://github.com/33modeling/offpolicy-misranking/blob/cb405158e7005acb9e12a909065239b5b72fac6e/tests/test_benchmark_eval.py) …

## 04 · Architecture

The [structure map](./code-structure.svg) locates modules and declarations.

- **UI** · `button` [`research-bug-board/app.js:136`](https://github.com/33modeling/offpolicy-misranking/blob/cb405158e7005acb9e12a909065239b5b72fac6e/research-bug-board/app.js#L136) · `body` [`research-bug-board/index.html:2`](https://github.com/33modeling/offpolicy-misranking/blob/cb405158e7005acb9e12a909065239b5b72fac6e/research-bug-board/index.html#L2)
- **Network** · `fetch` [`research-bug-board/app.js:156`](https://github.com/33modeling/offpolicy-misranking/blob/cb405158e7005acb9e12a909065239b5b72fac6e/research-bug-board/app.js#L156) · `fetch` [`src/benchmark_eval.py:104`](https://github.com/33modeling/offpolicy-misranking/blob/cb405158e7005acb9e12a909065239b5b72fac6e/src/benchmark_eval.py#L104)
- **Persistence** · `localStorage` [`research-bug-board/app.js:113`](https://github.com/33modeling/offpolicy-misranking/blob/cb405158e7005acb9e12a909065239b5b72fac6e/research-bug-board/app.js#L113)

- [`./`](https://github.com/33modeling/offpolicy-misranking/tree/cb405158e7005acb9e12a909065239b5b72fac6e) → contains [`v10/`](https://github.com/33modeling/offpolicy-misranking/tree/cb405158e7005acb9e12a909065239b5b72fac6e/v10) · contains [`srgc_research/`](https://github.com/33modeling/offpolicy-misranking/tree/cb405158e7005acb9e12a909065239b5b72fac6e/srgc_research) · contains [`scripts/`](https://github.com/33modeling/offpolicy-misranking/tree/cb405158e7005acb9e12a909065239b5b72fac6e/scripts)
- [`v10/v10lib/engine.py`](https://github.com/33modeling/offpolicy-misranking/blob/cb405158e7005acb9e12a909065239b5b72fac6e/v10/v10lib/engine.py) → imports [`v10/v10lib/rule.py`](https://github.com/33modeling/offpolicy-misranking/blob/cb405158e7005acb9e12a909065239b5b72fac6e/v10/v10lib/rule.py)
- [`v10/v10lib/tasks.py`](https://github.com/33modeling/offpolicy-misranking/blob/cb405158e7005acb9e12a909065239b5b72fac6e/v10/v10lib/tasks.py) → imports [`v10/v10lib/rule.py`](https://github.com/33modeling/offpolicy-misranking/blob/cb405158e7005acb9e12a909065239b5b72fac6e/v10/v10lib/rule.py)
- [`srgc_research/cli.py`](https://github.com/33modeling/offpolicy-misranking/blob/cb405158e7005acb9e12a909065239b5b72fac6e/srgc_research/cli.py) → imports [`srgc_rebuttal/runtime.py`](https://github.com/33modeling/offpolicy-misranking/blob/cb405158e7005acb9e12a909065239b5b72fac6e/srgc_rebuttal/runtime.py) · imports [`scripts/srgc_extra_plan.py`](https://github.com/33modeling/offpolicy-misranking/blob/cb405158e7005acb9e12a909065239b5b72fac6e/scripts/srgc_extra_plan.py) · imports [`scripts/srgc_pair_inputs.py`](https://github.com/33modeling/offpolicy-misranking/blob/cb405158e7005acb9e12a909065239b5b72fac6e/scripts/srgc_pair_inputs.py)

## 05 · Repository references

No displayable direct references in sampled code, configuration or README.

## 06 · Storage and schema

No CREATE TABLE declarations found in scope. An ORM or external database may still exist.

- **Persistence** · `localStorage` [`research-bug-board/app.js:113`](https://github.com/33modeling/offpolicy-misranking/blob/cb405158e7005acb9e12a909065239b5b72fac6e/research-bug-board/app.js#L113)
- **Storage** · `localStorage` [`research-bug-board/app.js:113`](https://github.com/33modeling/offpolicy-misranking/blob/cb405158e7005acb9e12a909065239b5b72fac6e/research-bug-board/app.js#L113) · `write_text` [`srgc_research/followup/__main__.py:112`](https://github.com/33modeling/offpolicy-misranking/blob/cb405158e7005acb9e12a909065239b5b72fac6e/srgc_research/followup/__main__.py#L112)

## 07 · Build and release

Declaration order by file. Verify deployment status in the remote run history.

- [`requirements-dev.txt`](https://github.com/33modeling/offpolicy-misranking/blob/cb405158e7005acb9e12a909065239b5b72fac6e/requirements-dev.txt) · [`requirements-dev.txt:1`](https://github.com/33modeling/offpolicy-misranking/blob/cb405158e7005acb9e12a909065239b5b72fac6e/requirements-dev.txt#L1)
- [`requirements-gate.txt`](https://github.com/33modeling/offpolicy-misranking/blob/cb405158e7005acb9e12a909065239b5b72fac6e/requirements-gate.txt) · [`requirements-gate.txt:1`](https://github.com/33modeling/offpolicy-misranking/blob/cb405158e7005acb9e12a909065239b5b72fac6e/requirements-gate.txt#L1)
- [`requirements-switch-plots.txt`](https://github.com/33modeling/offpolicy-misranking/blob/cb405158e7005acb9e12a909065239b5b72fac6e/requirements-switch-plots.txt) · [`requirements-switch-plots.txt:1`](https://github.com/33modeling/offpolicy-misranking/blob/cb405158e7005acb9e12a909065239b5b72fac6e/requirements-switch-plots.txt#L1)
- [`requirements.txt`](https://github.com/33modeling/offpolicy-misranking/blob/cb405158e7005acb9e12a909065239b5b72fac6e/requirements.txt) · [`requirements.txt:1`](https://github.com/33modeling/offpolicy-misranking/blob/cb405158e7005acb9e12a909065239b5b72fac6e/requirements.txt#L1)
- [`srgc_rebuttal/requirements.txt`](https://github.com/33modeling/offpolicy-misranking/blob/cb405158e7005acb9e12a909065239b5b72fac6e/srgc_rebuttal/requirements.txt) · [`requirements.txt:1`](https://github.com/33modeling/offpolicy-misranking/blob/cb405158e7005acb9e12a909065239b5b72fac6e/srgc_rebuttal/requirements.txt#L1)
- [`configs/srgc_qwen35/requirements.txt`](https://github.com/33modeling/offpolicy-misranking/blob/cb405158e7005acb9e12a909065239b5b72fac6e/configs/srgc_qwen35/requirements.txt) · [`requirements.txt:1`](https://github.com/33modeling/offpolicy-misranking/blob/cb405158e7005acb9e12a909065239b5b72fac6e/configs/srgc_qwen35/requirements.txt#L1)

## 08 · Keeping this map current

The owner’s local updater checks new default branch commits and refreshes diagrams when inputs change. Manual edits to managed sections or a branch change stop automatic publication.

## 09 · Test evidence

588 candidate test files · 64 files directly referenced from tests. Static references do not measure execution or coverage.

Line coverage unknown. No usable coverage-summary.json at the root or in coverage/.

[`srgc_rebuttal/tests/distributed_mechanism_smoke.py`](https://github.com/33modeling/offpolicy-misranking/blob/cb405158e7005acb9e12a909065239b5b72fac6e/srgc_rebuttal/tests/distributed_mechanism_smoke.py), [`srgc_rebuttal/tests/distributed_smoke.py`](https://github.com/33modeling/offpolicy-misranking/blob/cb405158e7005acb9e12a909065239b5b72fac6e/srgc_rebuttal/tests/distributed_smoke.py), [`srgc_rebuttal/tests/test_audit_fixes.py`](https://github.com/33modeling/offpolicy-misranking/blob/cb405158e7005acb9e12a909065239b5b72fac6e/srgc_rebuttal/tests/test_audit_fixes.py), [`srgc_rebuttal/tests/test_build_cache.py`](https://github.com/33modeling/offpolicy-misranking/blob/cb405158e7005acb9e12a909065239b5b72fac6e/srgc_rebuttal/tests/test_build_cache.py), [`srgc_rebuttal/tests/test_build_inputs.py`](https://github.com/33modeling/offpolicy-misranking/blob/cb405158e7005acb9e12a909065239b5b72fac6e/srgc_rebuttal/tests/test_build_inputs.py), [`srgc_rebuttal/tests/test_cache_analysis.py`](https://github.com/33modeling/offpolicy-misranking/blob/cb405158e7005acb9e12a909065239b5b72fac6e/srgc_rebuttal/tests/test_cache_analysis.py), [`srgc_rebuttal/tests/test_checkpoint_backup.py`](https://github.com/33modeling/offpolicy-misranking/blob/cb405158e7005acb9e12a909065239b5b72fac6e/srgc_rebuttal/tests/test_checkpoint_backup.py), [`srgc_rebuttal/tests/test_child_tuning.py`](https://github.com/33modeling/offpolicy-misranking/blob/cb405158e7005acb9e12a909065239b5b72fac6e/srgc_rebuttal/tests/test_child_tuning.py) …

- [`v10/tests/toyrun.py:11`](https://github.com/33modeling/offpolicy-misranking/blob/cb405158e7005acb9e12a909065239b5b72fac6e/v10/tests/toyrun.py#L11) → [`v10/v10lib/__init__.py`](https://github.com/33modeling/offpolicy-misranking/blob/cb405158e7005acb9e12a909065239b5b72fac6e/v10/v10lib/__init__.py)
- [`v10/tests/test_rule.py:11`](https://github.com/33modeling/offpolicy-misranking/blob/cb405158e7005acb9e12a909065239b5b72fac6e/v10/tests/test_rule.py#L11) → [`v10/v10lib/__init__.py`](https://github.com/33modeling/offpolicy-misranking/blob/cb405158e7005acb9e12a909065239b5b72fac6e/v10/v10lib/__init__.py)
- [`v10/tests/test_stages.py:8`](https://github.com/33modeling/offpolicy-misranking/blob/cb405158e7005acb9e12a909065239b5b72fac6e/v10/tests/test_stages.py#L8) → [`v10/v10lib/__init__.py`](https://github.com/33modeling/offpolicy-misranking/blob/cb405158e7005acb9e12a909065239b5b72fac6e/v10/v10lib/__init__.py)
- [`v10/tests/test_engine_toy.py:11`](https://github.com/33modeling/offpolicy-misranking/blob/cb405158e7005acb9e12a909065239b5b72fac6e/v10/tests/test_engine_toy.py#L11) → [`v10/v10lib/__init__.py`](https://github.com/33modeling/offpolicy-misranking/blob/cb405158e7005acb9e12a909065239b5b72fac6e/v10/v10lib/__init__.py)
- [`v10/tests/test_engine_toy.py:12`](https://github.com/33modeling/offpolicy-misranking/blob/cb405158e7005acb9e12a909065239b5b72fac6e/v10/tests/test_engine_toy.py#L12) → [`v10/v10lib/engine.py`](https://github.com/33modeling/offpolicy-misranking/blob/cb405158e7005acb9e12a909065239b5b72fac6e/v10/v10lib/engine.py)
- [`v10/tests/test_gemma_entry.py:11`](https://github.com/33modeling/offpolicy-misranking/blob/cb405158e7005acb9e12a909065239b5b72fac6e/v10/tests/test_gemma_entry.py#L11) → [`v10/v10lib/__init__.py`](https://github.com/33modeling/offpolicy-misranking/blob/cb405158e7005acb9e12a909065239b5b72fac6e/v10/v10lib/__init__.py)

## 10 · Maintenance review

2 reference cycles (strongly connected groups) · 0 byte-identical file groups of at least 1 KiB.

- Cycle · [`scripts/srgc_sr_matched.py`](https://github.com/33modeling/offpolicy-misranking/blob/cb405158e7005acb9e12a909065239b5b72fac6e/scripts/srgc_sr_matched.py), [`scripts/srgc_sr_refresh.py`](https://github.com/33modeling/offpolicy-misranking/blob/cb405158e7005acb9e12a909065239b5b72fac6e/scripts/srgc_sr_refresh.py)
- Cycle · [`srgc_research/dispatch/gemma4/cli.py`](https://github.com/33modeling/offpolicy-misranking/blob/cb405158e7005acb9e12a909065239b5b72fac6e/srgc_research/dispatch/gemma4/cli.py), [`srgc_research/dispatch/gemma4/worker.py`](https://github.com/33modeling/offpolicy-misranking/blob/cb405158e7005acb9e12a909065239b5b72fac6e/srgc_research/dispatch/gemma4/worker.py)

Of 2195 named Python and JS/TS functions, 87 exceed 80 lines and 287 score above 15. The heuristic adds conditionals, loops, exception branches and logical expressions to a starting value of one.

- Length · [`_worker_loop_many:2047`](https://github.com/33modeling/offpolicy-misranking/blob/cb405158e7005acb9e12a909065239b5b72fac6e/scripts/srgc_v8_nodes.py#L2047) (891) · [`main:1060`](https://github.com/33modeling/offpolicy-misranking/blob/cb405158e7005acb9e12a909065239b5b72fac6e/src/rlzero_status.py#L1060) (736) · [`train:65`](https://github.com/33modeling/offpolicy-misranking/blob/cb405158e7005acb9e12a909065239b5b72fac6e/src/train_mopps_grpo.py#L65) (549)
- Branch score · [`_worker_loop_many:2047`](https://github.com/33modeling/offpolicy-misranking/blob/cb405158e7005acb9e12a909065239b5b72fac6e/scripts/srgc_v8_nodes.py#L2047) (331) · [`main:1060`](https://github.com/33modeling/offpolicy-misranking/blob/cb405158e7005acb9e12a909065239b5b72fac6e/src/rlzero_status.py#L1060) (273) · [`task_model:1215`](https://github.com/33modeling/offpolicy-misranking/blob/cb405158e7005acb9e12a909065239b5b72fac6e/scripts/v8_status.py#L1215) (179)
