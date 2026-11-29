# offpolicy-misranking 소프트웨어 설계

Off-policy Misranking RLVR Experiments


### 실행과 구성

`research-bug-board/app.js`, `research-bug-board/index.html`, `srgc_research/cli.py`, `srgc_research/worker.py`, `srgc_research/followup/__main__.py`, `srgc_research/dispatch/gemma4/cli.py`, `srgc_research/dispatch/gemma4/worker.py`, `srgc_research/dispatch/gemma4_it/cli.py`

### 모듈 연결

| 호출 또는 재노출 모듈 | 참조하는 로컬 모듈 |
|---|---|
| `research-bug-board/app.js` | `research-bug-board/analysis.mjs` |
| `srgc_research/cli.py` | `srgc_rebuttal/runtime.py`, `srgc_research/design.py`, `srgc_research/storage.py` |
| `srgc_research/worker.py` | `srgc_research/design.py`, `srgc_research/storage.py` |
| `srgc_research/followup/__main__.py` | `srgc_research/followup/common.py` |
| `srgc_research/dispatch/gemma4/cli.py` | `srgc_research/dispatch/gemma4/model.py`, `srgc_research/dispatch/gemma4/resume.py`, `srgc_research/dispatch/gemma4/storage.py` |
| `srgc_research/dispatch/gemma4/worker.py` | `srgc_rebuttal/runtime.py` |
| `srgc_research/dispatch/gemma4_it/cli.py` | `srgc_research/dispatch/gemma4_it/model.py`, `srgc_research/dispatch/gemma4_it/resume.py`, `srgc_research/dispatch/gemma4_it/storage.py` |
| `srgc_research/dispatch/gemma4_text/cli.py` | `srgc_research/dispatch/gemma4_text/model.py`, `srgc_research/dispatch/gemma4_text/resume.py`, `srgc_research/dispatch/gemma4_text/storage.py` |
| `srgc_research/dispatch/llama31/cli.py` | `srgc_research/dispatch/llama31/model.py`, `srgc_research/dispatch/llama31/resume.py`, `srgc_research/dispatch/llama31/storage.py` |
| `srgc_research/dispatch/llama31/worker.py` | `srgc_rebuttal/runtime.py` |

### 코드에서 찾을 수 있는 동작

| 구현 위치 | 함수 또는 타입 |
|---|---|
| `research-bug-board/app.js` | `evidenceItem`, `incident`, `commitRow`, `render`, `readUrl` |
| `srgc_research/cli.py` | `dependencies`, `launch_current`, `launch`, `prepare_datasets`, `run_queue` |
| `srgc_research/worker.py` | `execute`, `save`, `run`, `claim`, `main` |
| `srgc_research/followup/__main__.py` | `main` |
| `srgc_research/dispatch/gemma4/cli.py` | `print_failure`, `validate_saved`, `prepare_missing`, `admit_with_smoke`, `parse_args` |
| `srgc_research/dispatch/gemma4/worker.py` | `bind_runtime`, `runtime_signature`, `write_worker`, `drain`, `worker` |
| `srgc_research/dispatch/gemma4_it/cli.py` | `print_failure`, `validate_saved`, `prepare_missing`, `admit_with_smoke`, `parse_args` |

### 브라우저 상태

- `research-bug-board/app.js`에서 `getItem`, `setItem` 연산을 사용합니다.

### 변경 검증

관련 검사는 `research/v8-sequential-cohorts-20261110/test_real_v8_cpu_three_worker_0.json`, `research/v8-sequential-cohorts-20261110/test_real_v8_three_workers_aut0.json`, `srgc_rebuttal/tests/distributed_mechanism_smoke.py`, `srgc_rebuttal/tests/distributed_smoke.py`, `srgc_rebuttal/tests/test_audit_fixes.py`, `srgc_rebuttal/tests/test_build_cache.py`, `srgc_rebuttal/tests/test_build_inputs.py`에서 확인할 수 있습니다.

### 관련 프로젝트 문서

`AGENTS.md`, `docs/FOLLOWUP_GENERALIZATION_DESIGN.md`, `docs/SELECTION_GATE_DESIGN_2026-09-12.md`

### 요청과 상태 변경

- `research-bug-board/app.js` — 처리하는 이벤트는 `click`, `input`, `change`, `hashchange`입니다. 상태 접근에는 `localStorage.getItem`, `localStorage.setItem`을 사용합니다.

### 적용 문서

- `AGENTS.md` (15행)

### 구성요소 간 처리 흐름

- `research-bug-board/app.js:51` · `render` → {`status`, `writeUrl`, `values`, `lastAt`}
- `research-bug-board/app.js:33` · `incident` → {`status`, `safe`}
- `research-bug-board/analysis.mjs:25` · `renderAnalysis` → {`id`, `esc`, `commit`} / 호출 경계 `commit`
- `research-bug-board/analysis.mjs:7` · `commit` → {`sha`, `esc`}

### 테스트로 고정한 동작

- test_unversioned_code_cache_cannot_resume_or_relabel_receipts (`srgc_rebuttal/tests/test_build_cache.py`)
- test_math_gold_and_evaluation_only_dataset_rejection (`srgc_rebuttal/tests/test_build_inputs.py`)
- test_invalid_validation_and_cache_are_not_silently_coerced (`srgc_rebuttal/tests/test_build_inputs.py`)

검토 기준 커밋은 `6b78243694dccf2322c6e85ce89190825920be38`입니다.
