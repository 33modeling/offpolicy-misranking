"""What scripts/progress.py needs to know about this repository. A new stage needs one line in GROUPS."""
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
TITLE = "offpolicy-misranking (프롬프트 선택 논문, V9·V10·V11)"
UNIT = ("작업 1개 = `status`의 실험 하나. 단계 대부분은 클러스터의 V8 실행과 앞 단계 결과를 읽어야 작업 수가 정해지므로 "
        "PC에서는 전체 수를 셀 수 없다. 앞 단계가 끝나면 전체 수가 늘 수 있다.")
LIVE = "$WORK/v9/progress/LIVE.md"
PATHS = ("v9/v9lib",)
GROUPS = (
    ("X1", "Staged·SR·Alignment 비교(업데이트 275)"),
    ("E1", "V10: 저장된 상태에서 통계량 측정"),
    ("E2", "V10: seq 규칙, 시드 5-9, 8개 묶음"),
    ("E3", "V10: seq 규칙, 새 시드 10-14"),
    ("E5", "V10: seq와 캐시 1회 재작성"),
    ("E4", "V10: 양방향 전환(조건 충족 시)"),
    ("X2", "같은 계산량 비교"),
    ("X5", "측정"),
    ("X3", "업데이트 400까지"),
    ("X4", "새 시드 10-14"),
    ("X8", "갱신 주기 대조"),
    ("X9", "온라인 SR 기준선"),
    ("X10", "예산에 따른 전환 시점"),
    ("X11", "동적 샘플링 기준선"),
    ("X12", "공개 벤치마크"),
    ("X13", "Random 뒤 SR(초기 단계 대조)"),
    ("X14", "SR 뒤 Alignment(순서 반대)"),
    ("X15", "업데이트당 프롬프트 16개"),
    ("X16", "전환 때 SR 캐시 재작성"),
    ("X17", "변화량 측정, 시드 6-9"),
    ("X21", "Random 고정 뒤 SR(같은 배치 반복 대조)"),
    ("X19", "25 업데이트마다 평가 곡선"),
    ("X20", "업데이트 275 상태를 응답 32개로 재채점"),
    ("X23", "새 시드 10-14(OLMo MBPP, Qwen MBPP·MATH)"),
    ("X24", "학습률을 바꾼 비교(OLMo MATH)"),
    ("X25", "학습 풀 밖의 MATH 벤치마크"),
    ("X26", "같은 계산량: Staged 연장, 캐시 비용 포함"),
    ("X27", "초기 모델부터의 단계 대조"),
    ("X28", "DAPO(rollout 재사용)와 MoPPS"),
    ("F1", "V11: 확인용 묶음에서 T19·T3·N3·F50"),
    ("F2", "V11: 통계량 D의 분할과 해상도"),
    ("F3", "V11: 저장 상태에서 1·25 업데이트 분기"),
    ("F4", "V11: 전환 뒤의 D와 성공률"),
    ("F5", "V11: 복귀, 캐시 재작성, 다른 캐시 선택기"),
    ("F6", "V11: 비용을 넣은 규칙"),
    ("F7", "V11: 같은 GPU 시간, 업데이트 400까지"),
    ("F8", "V11: 25 업데이트 고정과 재채점 간격"),
    ("F9", "V11: 초기 모델에서 시작, 저비용 기준선"),
    ("F10", "V11: seq의 외부 벤치마크"),
    ("F11", "V11: MATH-500을 시험 세트로, 새 문제 풀"),
    ("F12", "V11: GRPO 대신 RLOO"),
    ("F13", "V11: 프롬프트 난이도 구성 변경"),
    ("F14", "V11: 새 시드 15-19(사람이 열 때까지 닫힘)"),
    ("F15", "V11: 업데이트 525까지, 검사 계속(OLMo)"),
    ("F16", "V11: 다른 학습률에서 주 규칙(OLMo MATH)"),
    ("F17", "V11: 학습 보상으로 갱신하는 성공률(OLMo)"),
    ("F18", "V11: 문제를 바꿔 가며 쓰는 Alignment(OLMo)"),
    ("F19", "V11: 기사와 거짓말쟁이 논리 문제(OLMo)"),
)


def plan():
    sys.path.insert(0, str(REPO / "v9"))
    from v9lib import env
    what = dict(GROUPS)
    return [{"id": s, "label": what.get(s.upper(), s), "group": s.upper(), "total": None, "exp_total": None}
            for s in env.STAGES if s not in ("freeze-tau", "collect")]
