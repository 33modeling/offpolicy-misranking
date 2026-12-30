# 문서 목록

일은 [AGENTS.md](../AGENTS.md)로 시작한다. 여기는 더 찾아볼 것이 있을 때 쓴다. 코드와 등록 파일이 문서 경로를 적어 두었으므로 문서를 옮기거나 이름을 바꾸지 않는다.

## 지금 쓰는 문서

| 필요한 것 | 문서 |
|---|---|
| 상태 화면의 모든 줄, 오류별 조치, 오래 지켜보기, 고칠 파일과 시험 | [docs/OPERATOR.md](OPERATOR.md) |
| 진행 기록 | [PROGRESS.md](../PROGRESS.md) |
| V9 단계별 설명 | [v9/README.md](../v9/README.md) |
| V9 x23, x24 설계 | [docs/SWITCH_V9_X23_X24_DESIGN.md](SWITCH_V9_X23_X24_DESIGN.md) |
| V9 x25~x28 설계 | [v9/DESIGN-REVISION-2026-12-16.md](../v9/DESIGN-REVISION-2026-12-16.md) |
| V9 코드 점검 | [v9/AUDIT-2026-12-16.md](../v9/AUDIT-2026-12-16.md) |
| V10 전환 규칙 | [v10/README.md](../v10/README.md) |
| V11 실험 | [v11/README.md](../v11/README.md) |
| V8 (V9가 결과를 읽는다) | [docs/V8_MULTINODE_H100.md](V8_MULTINODE_H100.md) |
| 실험 코드 버그 기록 | [research-bug-board/README.md](../research-bug-board/README.md) |
| 코드 구조 | [docs/code-atlas.md](code-atlas.md) |

## 지난 기록

그때의 설계, 점검, 결과다. 안에 적힌 명령은 지금 실행하지 않는다.

| 문서 | 제목 |
|---|---|
| [AUDIT_CHECKLIST_2026-08-31.md](../AUDIT_CHECKLIST_2026-08-31.md) | End-to-End RLVR Audit Checklist |
| [AUDIT_RESULT_2026-08-31.md](../AUDIT_RESULT_2026-08-31.md) | End-to-End RLVR Audit Result |
| [BACKLOG.md](../BACKLOG.md) | Off-policy Misranking Backlog |
| [docs/ADDITIVE_CORRECTION.md](ADDITIVE_CORRECTION.md) | Additive Correction And Terminal TayPO-2 Comparison |
| [docs/ARCHITECTURE.md](ARCHITECTURE.md) | offpolicy-misranking 소프트웨어 설계 |
| [docs/CACHED_SR_GRADIENT_AUDIT.md](CACHED_SR_GRADIENT_AUDIT.md) | Cached SR versus current gradient |
| [docs/CFCS_PROPOSAL.md](CFCS_PROPOSAL.md) | Cross-Fitted Correction Selection |
| [docs/CFCS_RESULTS_2026-09-11.md](CFCS_RESULTS_2026-09-11.md) | CFCS: implementation and falsification results |
| [docs/CHECKPOINT_PRESERVATION.md](CHECKPOINT_PRESERVATION.md) | Checkpoint preservation |
| [docs/CODE_MAP_2026-09-17.md](CODE_MAP_2026-09-17.md) | 코드 지도 — 무엇이 무엇을 하는가 |
| [docs/CONTINUOUS_SELECTOR_HISTORY.md](CONTINUOUS_SELECTOR_HISTORY.md) | Continuous Selector Histories |
| [docs/CURRENT_EXPERIMENTS.md](CURRENT_EXPERIMENTS.md) | Gemma 생성·채점 수정 — 2026-10-21 |
| [docs/DATA_ROLLOUT_INTERVENTIONS_2026-10-07.md](DATA_ROLLOUT_INTERVENTIONS_2026-10-07.md) | Switch의 데이터 구성과 rollout을 바꾸는 추가 실험 |
| [docs/E5_CHECKPOINT_EXPORT.md](E5_CHECKPOINT_EXPORT.md) | E5 Checkpoint Export |
| [docs/E5_REDUCED_RUN.md](E5_REDUCED_RUN.md) | Reduced E5: does the selected data actually train better? (2026-09-10) |
| [docs/E5_REVIEW_2026-09-11.md](E5_REVIEW_2026-09-11.md) | Reduced E5 Review And Repairs |
| [docs/EXPERIMENT.md](EXPERIMENT.md) | RLVR Experiment Contract |
| [docs/EXPERIMENTS_COMPLETE_GUIDE_KO.md](EXPERIMENTS_COMPLETE_GUIDE_KO.md) | 전체 실험 명세와 완료 기준 |
| [docs/EXPERIMENT_OPERATIONS_AUDIT_2026-09-21.md](EXPERIMENT_OPERATIONS_AUDIT_2026-09-21.md) | Experiment Operations Audit: 2026-09-21 |
| [docs/EXPERIMENT_QUEUE_AUDIT_2026-09-20.md](EXPERIMENT_QUEUE_AUDIT_2026-09-20.md) | Experiment Queue Audit |
| [docs/EXPERIMENT_RESULTS_LEDGER_KO.md](EXPERIMENT_RESULTS_LEDGER_KO.md) | 수행한 실험과 결과 기록 |
| [docs/EXTENSIONS_2026-09-07.md](EXTENSIONS_2026-09-07.md) | Registered extensions E1-E6 (2026-09-07) |
| [docs/FIXED_CHECKPOINT_GATE.md](FIXED_CHECKPOINT_GATE.md) | Fixed-Checkpoint Reuse Gate |
| [docs/FOLLOWUP_AUDIT_2026-09-06.md](FOLLOWUP_AUDIT_2026-09-06.md) | Follow-up audit: September 6, 2026 |
| [docs/FOLLOWUP_GENERALIZATION_DESIGN.md](FOLLOWUP_GENERALIZATION_DESIGN.md) | Follow-up: does the misranking regime map generalize? (design, 2026-09-06) |
| [docs/GEMMA4_ANSWER_STOP_2026-10-22.md](GEMMA4_ANSWER_STOP_2026-10-22.md) | Gemma PT 응답 종료 규칙과 text-v4 재시작 — 2026-10-22 |
| [docs/GEMMA4_CACHE_FIRST_2026-10-21.md](GEMMA4_CACHE_FIRST_2026-10-21.md) | Gemma 초기 캐시 우선 실행 — 2026-10-21 |
| [docs/GEMMA4_EVAL_RESUME_2026-10-23.md](GEMMA4_EVAL_RESUME_2026-10-23.md) | Gemma 중간 평가 중단 시 복구와 status 구분 |
| [docs/GEMMA4_INITIAL_POLICY_AUDIT_2026-10-21.md](GEMMA4_INITIAL_POLICY_AUDIT_2026-10-21.md) | Gemma 4 학습 전 성공률 코드 점검 — 2026-10-21 |
| [docs/GEMMA4_IT_FRESH_START.md](GEMMA4_IT_FRESH_START.md) | Gemma 4 12B IT fresh start |
| [docs/GEMMA4_MATH_CACHE_HANDOFF_2026-10-22.md](GEMMA4_MATH_CACHE_HANDOFF_2026-10-22.md) | Gemma IT: MATH 캐시 후 바로 MATH 학습 |
| [docs/GEMMA4_MBPP_EARLY_PREFIX_2026-10-29.md](GEMMA4_MBPP_EARLY_PREFIX_2026-10-29.md) | Gemma MBPP cache·prefix 선행 배정 — 2026-10-29 |
| [docs/GEMMA4_MBPP_EARLY_PREFIX_2026-10-31_ARMS.md](GEMMA4_MBPP_EARLY_PREFIX_2026-10-31_ARMS.md) | Gemma MBPP arm도 MATH가 남아 있을 때 배정 — 2026-10-31 |
| [docs/GEMMA4_NODE_ACTIVITY_2026-10-22.md](GEMMA4_NODE_ACTIVITY_2026-10-22.md) | Local node / active 집계 누락 수정 |
| [docs/GEMMA4_OPERATIONAL_AUDIT_2026-10-21.md](GEMMA4_OPERATIONAL_AUDIT_2026-10-21.md) | Gemma 시작·중지와 모델 연결 실행 점검 — 2026-10-21 |
| [docs/GEMMA4_PRETRAINED_REPRODUCTION_2026-10-21.md](GEMMA4_PRETRAINED_REPRODUCTION_2026-10-21.md) | Gemma 4 12B 학습 전 생성 오류 재현 |
| [docs/GEMMA4_TEXT_RUN_2026-10-21.md](GEMMA4_TEXT_RUN_2026-10-21.md) | Gemma 4 생성·채점 수정과 새 실행 |
| [docs/GEMMA_DISPATCH_FIXES_2026-10-31.md](GEMMA_DISPATCH_FIXES_2026-10-31.md) | Gemma IT 배정·재시작·OOM 수정 — 2026-10-31 저녁 |
| [docs/GEMMA_FINAL_ONLY_EVALUATION_2026-10-28.md](GEMMA_FINAL_ONLY_EVALUATION_2026-10-28.md) | Gemma 중간 평가 생략과 최종 결과 우선 |
| [docs/GEMMA_SWITCH_RESTART_2026-10-31.md](GEMMA_SWITCH_RESTART_2026-10-31.md) | Gemma switch가 25번 검사 단계를 반복하던 문제 (2026-10-31) |
| [docs/GPU_NCCL_AUDIT_2026-09-19.md](GPU_NCCL_AUDIT_2026-09-19.md) | GPU and NCCL Runtime Audit - 2026-09-19 |
| [docs/INCIDENT_2026-09-07_lost_night.md](INCIDENT_2026-09-07_lost_night.md) | 2026-09-07 night: six nodes, twenty-four H100s, one point of progress |
| [docs/INCIDENT_MULTI_CLUSTER_LOCK_2026-09-01.md](INCIDENT_MULTI_CLUSTER_LOCK_2026-09-01.md) | Multi-Cluster Admission Lock Incident |
| [docs/INCIDENT_RLVR_OBJECTIVE_2026-08-31.md](INCIDENT_RLVR_OBJECTIVE_2026-08-31.md) | Incident: SFT Was Substituted for RLVR |
| [docs/INFORMATION_RESULTS_2026-10-10.md](INFORMATION_RESULTS_2026-10-10.md) | Information 실험 결과 분석 — 2026-10-10 |
| [docs/INTERMEDIATE_REWARD_RECORDING.md](INTERMEDIATE_REWARD_RECORDING.md) | Gemma / Llama 중간 reward 기록 |
| [docs/LIGHT_GATE_V2.md](LIGHT_GATE_V2.md) | V2 One-Shot Screen |
| [docs/LIMITATION_EXPERIMENTS_KO.md](LIMITATION_EXPERIMENTS_KO.md) | V6 Limitations 대응 실험: 우선순위·목적·실행 |
| [docs/LLAMA_QWEN_INIT_AUDIT_2026-10-21.md](LLAMA_QWEN_INIT_AUDIT_2026-10-21.md) | Llama·Qwen 입력·생성·초기 채점 점검 — 2026-10-21 |
| [docs/LOW_ORDER_PRIOR_ART_AND_RATIONALE_2026-09-12.md](LOW_ORDER_PRIOR_ART_AND_RATIONALE_2026-09-12.md) | Low-order reuse: prior art, implementation rationale, and launch decision |
| [docs/LOW_ORDER_REUSE_RUN.md](LOW_ORDER_REUSE_RUN.md) | Low-order reuse experiment |
| [docs/MATH_VERIFIER_BUG_2026-09-08.md](MATH_VERIFIER_BUG_2026-09-08.md) | MATH-500 verifier bug (found 2026-09-08, during the running matrix) |
| [docs/MBPP_BUDGET_RECOVERY_2026-09-20.md](MBPP_BUDGET_RECOVERY_2026-09-20.md) | MBPP Exhausted-Allocation Recovery |
| [docs/MBPP_DISPATCH_2026-10-31.md](MBPP_DISPATCH_2026-10-31.md) | MBPP dispatch follow-up — 2026-10-31 |
| [docs/MBPP_FIVE_BRANCH_REPAIR.md](MBPP_FIVE_BRANCH_REPAIR.md) | MBPP Five-Branch Follow-Up |
| [docs/MBPP_LIVE_WORK_PROTECTION_2026-09-20.md](MBPP_LIVE_WORK_PROTECTION_2026-09-20.md) | Live work protection: MBPP and shared launcher |
| [docs/MBPP_OFFPOLICY_CALIBRATION.md](MBPP_OFFPOLICY_CALIBRATION.md) | MBPP Off-Policy Calibration Follow-Up |
| [docs/MBPP_QUEUE_READINESS_2026-09-20.md](MBPP_QUEUE_READINESS_2026-09-20.md) | MBPP queue readiness correction |
| [docs/MBPP_SELECTION_RUN.md](MBPP_SELECTION_RUN.md) | MBPP Selection Experiments |
| [docs/MBPP_STATUS_REFRESH_2026-09-20.md](MBPP_STATUS_REFRESH_2026-09-20.md) | MBPP Status Refresh |
| [docs/MBPP_WHY_ANALYSIS_2026-09-20.md](MBPP_WHY_ANALYSIS_2026-09-20.md) | MBPP uploaded why analysis |
| [docs/METHOD_CHOICE.md](METHOD_CHOICE.md) | Method Choice And Measurement Checks |
| [docs/METHOD_DECISION_2026-09-12.md](METHOD_DECISION_2026-09-12.md) | Methodology before implementation |
| [docs/MODEL_COMPARISON_2026-10-31.md](MODEL_COMPARISON_2026-10-31.md) | Qwen·Llama·Gemma IT: 모델 차이와 최근 변경 영향 |
| [docs/MOPPS_COMPARISON.md](MOPPS_COMPARISON.md) | MoPPS online-selector comparison |
| [docs/N12_N13_CHECKPOINT_DIAGNOSTICS.md](N12_N13_CHECKPOINT_DIAGNOSTICS.md) | N12·N13 구현과 기존 checkpoint 재사용 — 2026-10-18 |
| [docs/NET_GAIN_GATE_V3.md](NET_GAIN_GATE_V3.md) | V3 Cost-Inclusive Continuation Gate |
| [docs/NET_GATE_EXECUTION_CORRECTIONS_2026-09-14.md](NET_GATE_EXECUTION_CORRECTIONS_2026-09-14.md) | Execution And ETA Corrections |
| [docs/NET_GATE_OOM_2026-09-14.md](NET_GATE_OOM_2026-09-14.md) | Net-Gate Autograd OOM Diagnosis |
| [docs/NEW_EXPERIMENT_IDEAS_2026-10-06.md](NEW_EXPERIMENT_IDEAS_2026-10-06.md) | Switch 신규 실험: 목적·우선순위·실행 계획 |
| [docs/OBSIDIAN_EXPERIMENT_SYNTHESIS_2026-09-12.md](OBSIDIAN_EXPERIMENT_SYNTHESIS_2026-09-12.md) | Connecting the Obsidian research to the current experiments |
| [docs/OLMO3_RLZERO_RUNBOOK.md](OLMO3_RLZERO_RUNBOOK.md) | OLMo-3 RL-Zero Runbook |
| [docs/ONE_SHOT_SELECTION_GATE.md](ONE_SHOT_SELECTION_GATE.md) | One-shot selection gate |
| [docs/PAIR_CHECKPOINT_HASH_DIAGNOSIS.md](PAIR_CHECKPOINT_HASH_DIAGNOSIS.md) | Pair checkpoint/hash diagnosis |
| [docs/PAIR_FINISH_SAVED_POLICIES.md](PAIR_FINISH_SAVED_POLICIES.md) | Finish the two saved Pair policies without changing the original experiment |
| [docs/PAIR_STARTUP_ISOLATION_2026-09-21.md](PAIR_STARTUP_ISOLATION_2026-09-21.md) | Pair Startup Isolation |
| [docs/PAPER_RESULTS_TXT.md](PAPER_RESULTS_TXT.md) | Current Paper Data |
| [docs/POSTMORTEM_2026-09-06.md](POSTMORTEM_2026-09-06.md) | 2026-09-06 postmortem — what the assistant got wrong today (written by Claude, at the operator's request) |
| [docs/QWEN35_9B_RUNBOOK.md](QWEN35_9B_RUNBOOK.md) | Qwen3.5-9B replication — 2026-09-06 |
| [docs/QWEN35_FINAL_EVALUATION_2026-10-12.md](QWEN35_FINAL_EVALUATION_2026-10-12.md) | Qwen SRGC가 275/275에서 오래 보이는 이유 — 2026-10-12 |
| [docs/QWEN35_SAFETY_REPAIR_2026-09-06.md](QWEN35_SAFETY_REPAIR_2026-09-06.md) | Qwen3.5 execution safety repair |
| [docs/QWEN35_SRGC_AUDIT_KO.md](QWEN35_SRGC_AUDIT_KO.md) | Qwen3.5-9B 실행 코드 추가 감사 |
| [docs/QWEN35_SRGC_KO.md](QWEN35_SRGC_KO.md) | Qwen3.5-9B 온라인 전환 확장 |
| [docs/QWEN38_27B_RUNBOOK.md](QWEN38_27B_RUNBOOK.md) | Qwen3.8-27B post-trained replication |
| [docs/QWEN_STATUS_REVIEW_2026-09-11.md](QWEN_STATUS_REVIEW_2026-09-11.md) | Complete Qwen Status |
| [docs/REBUTTAL_COMMANDS_KO.md](REBUTTAL_COMMANDS_KO.md) | 실험 실행 안내 |
| [docs/RECENT_PAPER_EXPERIMENT_SURVEY_2026-10-06.md](RECENT_PAPER_EXPERIMENT_SURVEY_2026-10-06.md) | 최근 추가 논문들의 추가 실험과 Switch 후속 설계 |
| [docs/REFERENCE_AXES_RUN.md](REFERENCE_AXES_RUN.md) | Reference Sampling: Existing Cluster Checkout |
| [docs/REPOSITORY_AUDIT_2026-10-06.md](REPOSITORY_AUDIT_2026-10-06.md) | 전체 코드 저장소 점검 |
| [docs/REPOSITORY_AUDIT_2026-10-31.md](REPOSITORY_AUDIT_2026-10-31.md) | Repository debugging and launcher diagnostics — 2026-10-31 |
| [docs/RESULTS_EXPORT_AUDIT_2026-09-22.md](RESULTS_EXPORT_AUDIT_2026-09-22.md) | Results export audit |
| [docs/REVIEW_2026-09-13_V3.md](REVIEW_2026-09-13_V3.md) | V3 Reviewer And Code Audit, 2026-09-13 |
| [docs/REVIEW_NOTE_2026-09-06.md](REVIEW_NOTE_2026-09-06.md) | 검수 메모 (2026-09-06) — Claude 작성, 검증되지 않은 부분 명시 |
| [docs/REVIEW_SCHEDULE_2027_KO.md](REVIEW_SCHEDULE_2027_KO.md) | ICLR 2027 리뷰·rebuttal 준비 일정 |
| [docs/RLOO_EXPERIMENT.md](RLOO_EXPERIMENT.md) | Matched RLOO Continuations |
| [docs/SELECTION_GATE_DESIGN_2026-09-12.md](SELECTION_GATE_DESIGN_2026-09-12.md) | Pre-selection gate: experiment and implementation design |
| [docs/SELECTION_RUNTIME_AUDIT_2026-09-15.md](SELECTION_RUNTIME_AUDIT_2026-09-15.md) | Switch / MoPPS runtime audit, 2026-09-15 |
| [docs/SELECTION_SWITCH_BUGFIX_LOG.md](SELECTION_SWITCH_BUGFIX_LOG.md) | Selection Switch Bug-Fix Log |
| [docs/SELECTION_SWITCH_EXPERIMENT.md](SELECTION_SWITCH_EXPERIMENT.md) | Does the gate switch to random at the right learning state? |
| [docs/SELECTION_SWITCH_REPORT_ANALYSIS_2026-09-15.md](SELECTION_SWITCH_REPORT_ANALYSIS_2026-09-15.md) | Switch and MoPPS report analysis: 2026-09-15 |
| [docs/SELECTION_SWITCH_RUN.md](SELECTION_SWITCH_RUN.md) | Selected-prefix switching experiment |
| [docs/SELECTOR_PAIR_COST_MEASUREMENT.md](SELECTOR_PAIR_COST_MEASUREMENT.md) | Figure 3 Prospective Cost Measurement |
| [docs/SELECTOR_PAIR_CURVE_PROGRESS_2026-09-20.md](SELECTOR_PAIR_CURVE_PROGRESS_2026-09-20.md) | Pair curve observation and queue waits |
| [docs/SELECTOR_PAIR_RUN.md](SELECTOR_PAIR_RUN.md) | 같은 상태에서의 selector 전환 검증 |
| [docs/SRGC_GPU_TIME_ACCOUNTING_V2.md](SRGC_GPU_TIME_ACCOUNTING_V2.md) | SRGC GPU time accounting v2 |
| [docs/SRGC_MODEL_CHAIN.md](SRGC_MODEL_CHAIN.md) | Qwen → Llama → Gemma 자동 연결 |
| [docs/SRGC_READY_IDLE_FIX_2026-10-12.md](SRGC_READY_IDLE_FIX_2026-10-12.md) | Qwen·Llama·Gemma READY/IDLE 배정 수정 |
| [docs/SRGC_REPEATED_CHECKS.md](SRGC_REPEATED_CHECKS.md) | Repeated SR-GC Checks |
| [docs/SRGC_SELECTION_INFORMATION.md](SRGC_SELECTION_INFORMATION.md) | SRGC 선택 정보 분석 코드 |
| [docs/SRGC_SWITCH_REWARDS.md](SRGC_SWITCH_REWARDS.md) | Executed SR-GC Switch Rewards |
| [docs/SRGC_SWITCH_STATUS_KO.md](SRGC_SWITCH_STATUS_KO.md) | SRGC status의 전환 시점 표시 |
| [docs/STAGE_MECHANISM_EXPERIMENTS_2026-10-06.md](STAGE_MECHANISM_EXPERIMENTS_2026-10-06.md) | 초반 On-policy 성능 이득: 선별 대조와 원인 분석 |
| [docs/STAGE_ROLLOUT_ANALYSIS_KO.md](STAGE_ROLLOUT_ANALYSIS_KO.md) | 저장된 rollout·보상 곡선 분석과 이후 실행의 기록 |
| [docs/STARTUP_LOCK_RETRY_2026-10-31.md](STARTUP_LOCK_RETRY_2026-10-31.md) | Worker 등록 전 잠금 대기와 자동 재시도 |
| [docs/STARTUP_REGISTRATION_2026-10-31.md](STARTUP_REGISTRATION_2026-10-31.md) | Worker startup registration and plan-lock contention — 2026-10-31 |
| [docs/STATUS_CURRENT_2026-10-23.md](STATUS_CURRENT_2026-10-23.md) | status 화면의 현재 결과·GPU 시간 |
| [docs/STATUS_PHASE_PROGRESS_2026-09-22.md](STATUS_PHASE_PROGRESS_2026-09-22.md) | Separate Phase Progress in MBPP, Pair and RLOO |
| [docs/STATUS_TABLE_AUDIT_2026-09-20.md](STATUS_TABLE_AUDIT_2026-09-20.md) | Status table and node identity audit |
| [docs/SWITCH_ADDITIONAL_EXPERIMENTS_2026-10-06.md](SWITCH_ADDITIONAL_EXPERIMENTS_2026-10-06.md) | Switch 추가 실험: 전환 시점과 반복 확인의 기여 |
| [docs/TAYPO_COMPARISON.md](TAYPO_COMPARISON.md) | TayPO And The Proposed Additive Scoring Estimator |
| [docs/V7_ADDITIONAL_EXPERIMENT_AUDIT_2026-10-20.md](V7_ADDITIONAL_EXPERIMENT_AUDIT_2026-10-20.md) | V7 additional experiment audit — 2026-10-20 |
| [docs/V7_CUDA_FAILURE_FIXES_2026-10-06.md](V7_CUDA_FAILURE_FIXES_2026-10-06.md) | CUDA failure handling and memory fixes — 2026-10-06 |
| [docs/V7_EXPERIMENT_CODE_AUDIT_2026-09-29.md](V7_EXPERIMENT_CODE_AUDIT_2026-09-29.md) | V7 experiment code audit - 2026-09-29 |
| [docs/V7_EXPERIMENT_CODE_AUDIT_2026-10-04.md](V7_EXPERIMENT_CODE_AUDIT_2026-10-04.md) | Experiment code audit October 4 2026 |
| [docs/V7_EXPERIMENT_FIXES_2026-09-29.md](V7_EXPERIMENT_FIXES_2026-09-29.md) | V7 experiment repairs - 2026-09-29 |
| [docs/V7_EXPERIMENT_FIXES_2026-10-04.md](V7_EXPERIMENT_FIXES_2026-10-04.md) | Experiment runtime fixes October 4 2026 |
| [docs/V7_RECENT_CODE_DEBUG_2026-09-29.md](V7_RECENT_CODE_DEBUG_2026-09-29.md) | 최근 SR-GC 실행 코드 디버깅 — 2026-09-29 |
| [docs/VERIFY_MBPP_STATUS_STARTUP_2026-09-20.md](VERIFY_MBPP_STATUS_STARTUP_2026-09-20.md) | MBPP 시작 즉시 종료·status 표시 문제 검증 (2026-09-20) |
| [docs/WORKER_HANDOFF.md](WORKER_HANDOFF.md) | OLMo3 first, independent experiments only after completion |
| [docs/results/2026-08-24/PROVENANCE_STATUS.md](results/2026-08-24/PROVENANCE_STATUS.md) | 2026-08-24 v4 Readout Provenance Status |
| [docs/results/2026-08-24/READOUT.md](results/2026-08-24/READOUT.md) | 판독 보고서 |
| [docs/reviews-cache-analysis-2026-10-01.md](reviews-cache-analysis-2026-10-01.md) | Cache analysis and worker regression checks |
| [docs/reviews/2026-09-08-fresh-audit/REPORT.md](reviews/2026-09-08-fresh-audit/REPORT.md) | math500/s0 fresh 신뢰도 및 코드 감사 — 2026-09-08 |
| [docs/reviews/2026-09-17-runtime-review.md](reviews/2026-09-17-runtime-review.md) | Runtime Change Review, 2026-09-17 |
| [research/v8-sequential-cohorts-20261110/README.md](../research/v8-sequential-cohorts-20261110/README.md) | V8 sequential experiment dispatch |
| [srgc_rebuttal/CLUSTER.md](../srgc_rebuttal/CLUSTER.md) | Multi-node execution for rebuttal seeds |
| [srgc_rebuttal/COSTS.md](../srgc_rebuttal/COSTS.md) | Reproduction and measured costs |
| [srgc_rebuttal/DATASETS.md](../srgc_rebuttal/DATASETS.md) | Running the switching experiment on other datasets |
| [srgc_rebuttal/EXISTING_CODE_REVIEW.md](../srgc_rebuttal/EXISTING_CODE_REVIEW.md) | Existing code consulted for V7 execution |
| [srgc_rebuttal/README.md](../srgc_rebuttal/README.md) | SR-GC rebuttal: online switching and extra-seed cost experiments |
| [srgc_rebuttal/REBUTTAL_READY.md](../srgc_rebuttal/REBUTTAL_READY.md) | 추가 시드 실험 준비 — 2026-09-27 |
| [srgc_rebuttal/VALIDATION.md](../srgc_rebuttal/VALIDATION.md) | Recover orphan-held GPU locks before admission on 2026-09-28 |
| [v8/experiments/README.md](../v8/experiments/README.md) | V8 추가 실험 코드 / V8 additional experiments (E0–E10) |
| [v9/X15-DIAG-REQUEST.md](../v9/X15-DIAG-REQUEST.md) | X15 hang: evidence request |
