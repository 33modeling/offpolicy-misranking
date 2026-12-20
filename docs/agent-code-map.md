<!-- repo-navigation:begin -->
## 에이전트 작업 가이드 · offpolicy-misranking

Off-policy Misranking RLVR Experiments.

- 위의 프로젝트별 규칙을 먼저 따른다. 아래 내용은 코드 탐색과 변경 검증을 위한 보충 지침이다.
- 작업 전 읽을 문서 · `README.md`, `docs/ARCHITECTURE.md`, `docs/CODE_MAP_2026-09-17.md`, `docs/SWITCH_V9_X23_X24_DESIGN.md`.

### 변경 지점 찾기

- 환경·빌드 설정 · `requirements.txt`, `srgc_rebuttal/requirements.txt`, `configs/srgc_qwen35/requirements.txt`. 버전과 작업 디렉터리를 확인하고 기존 잠금 파일을 유지한다.
- `v9/run.sh`
- 명령 진입 — `srgc_research/cli.py` · `run_queue`, `main`, `dependencies`, `launch_current` · `argparse`, `torch`, `json.dump`
- 진입 후보 — `research-bug-board/app.js` · `render`, `renderChanges`, `status`, `day` · `localStorage`, `fetch`, `URL.createObjectURL`
- 데이터 — `src/data.py` · `_load_rows_first`, `_run_untrusted_python`, `_parse_math_expression`, `_load_rows_any` · `subprocess`, `json.dump`, `read_text`
- `src/model_matrix.py` · `_check_snapshot`, `_load_config`, `_load_specs`, `_require_runtime` · `argparse`, `json.dump`, `write_text`
- 평가 — `src/benchmark_eval.py` · `fetch`, `load_set`, `evaluate`, `main` · `fetch`, `argparse`, `json.dump`
- 핵심 로직 — `src/score_artifacts.py` · `ScoreArtifactError`, `_load_object`, `_score_map`, `ScoreArtifacts` · `read_text`
- `src/fresh_validation.py` · `validation_layout` · `json.dump`, `write_text`, `read_text`

### 함께 추적할 참조

- `srgc_research/cli.py`에서 참조하는 경로 · `srgc_research/rank.py`, `srgc_research/launch.py`, `srgc_rebuttal/runtime.py`, `srgc_research/design.py`.
- `research-bug-board/app.js`에서 참조하는 경로 · `research-bug-board/analysis.mjs`, `research-bug-board/data.json`, `research-bug-board/commits.json`, `research-bug-board/model-analysis.json`.
- `src/data.py`에서 참조하는 경로 · `src/code_sandbox.py`.
- `src/benchmark_eval.py`에서 참조하는 경로 · `src/evidence_downstream.py`, `src/rollout.py`.
- 이름이나 형식을 바꾸기 전에 참조 측의 기본값과 경로 해석을 확인한다. 직접 적힌 참조만으로 동적 로딩이나 모든 호출 관계가 드러나지는 않는다.
- 작성 당시 변경 이력에서 함께 살펴볼 파일 · `v8/experiments/switching/runner.py`, `v8/experiments/tests/test_budget_extension_runner.py`, `v9/export.sh`. 작업 시점에는 `git log -5 --oneline -- .`에서 범위를 다시 확인한다.

### 작업 순서와 회귀 기준

- `srgc_research/cli.py`의 `main` 본문에서 `run_queue`, `status`, `prepare_datasets` 호출을 확인한다. 반환 형식이나 예외 처리를 바꾸면 이 호출부의 분기도 검토한다.
- `research-bug-board/app.js` · `render` 정의 부근의 `writeUrl`, `openHash` 호출을 대조한다. 입력 가공과 결과 반영 중 어느 단계에서 값이 달라지는지 나눠 본다.
- `src/data.py`의 `load_prompts` 본문에서 `_split`, `_require_online`, `_candidate_roots`, `_load_rows_first` 호출을 확인한다. 반환 형식이나 예외 처리를 바꾸면 이 호출부의 분기도 검토한다.
- `research-bug-board/app.js` · `click`, `input`, `change`, `hashchange` 이벤트 등록 지점을 찾는다. 동일 동작에서 핸들러가 두 번 불리거나 화면 전환 후 남는지 확인한다.
- 작은 고정 입력으로 전처리 전후 표본 수, 분할 키, 텐서 모양과 누락 처리부터 확인한다. 지표 변경은 수작업으로 계산 가능한 예에서 분모와 집계 순서를 대조한다.
- 기준군과 변경군의 시드·설정·데이터 버전·평가 예산을 맞춘다. 기존 산출물을 덮지 않는다. 짧은 로컬 검증으로 전체 실험 결과를 추론하지 않고 유료 자원이나 장시간 학습을 시작하지 않는다.
- `research-bug-board/app.js` · 빈 저장소와 이전 버전 데이터로 각각 시작한다. 읽기 실패가 정상 데이터 덮어쓰기로 이어지지 않는지 확인한다.
- `research-bug-board/app.js` · 느린 응답, 실패 응답, 이전 요청이 나중에 도착한 경우를 대역으로 확인한다. 외부 연결 없이 재현 가능하게 한다.
- `srgc_research/cli.py` · 저장 직전 실패를 가정해 원본 보존 여부를 확인한다. 새 결과를 다시 읽어 키와 항목 수를 대조한다.

### 검증과 인계

- `tests/test_benchmark_eval.py`에서 `src/benchmark_eval.py` 참조를 확인한다. 검토할 사례 · `test_conversions_extract_gold_answers`, `test_bindings_results_and_status`.
- `tests/test_v8_status_model.py` 검토할 사례 · `test_random_queues_keep_every_invariant`, `test_every_view_prints_the_same_numbers`.
- 빠른 구문 검사 · `python3 -m py_compile srgc_research/cli.py`, `python3 -m py_compile src/data.py`. 파싱 성공만으로 동작을 판정하지 않는다.
- 검사 후보 · `src/validate_v4_27b.py` — `validate_run`, `validate_matrix`.
- 검사 후보 · `scripts/check_data.sh`.
- 검사 후보 · `tests/fake_trainer.py` — `parse`, `main`.
- 검사 후보 · `tests/test_v8_export.py` — `run`, `make_checkout`.
- 좁은 범위로 재현할 때는 테스트의 사전 조건과 외부 의존성을 먼저 읽고 `python3 -m pytest -q tests/test_model_matrix.py` 중 해당하는 명령을 선택한다.
- 작업 전후 `git status --short`로 기존 변경을 구분한다. `git diff --cached --check`와 `git diff --cached --stat`으로 커밋 범위를 확인한다. 실행한 검사와 미실행 사유를 구분하고 인증값과 개인 자료는 제외한다.
<!-- repo-navigation:end -->
