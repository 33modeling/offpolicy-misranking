# switch-v9 실험 설계 수정 (2026-12-16)

기준 커밋 `522e3f4`. 결함의 근거와 코드 위치는 `v9/AUDIT-2026-12-16.md`에 있다. 이 문서는 결함이 있거나 검정력이 부족한
실험의 수정 설계를 정한다.

## 원칙

- 끝났거나 돌고 있는 단계(x1–x24)의 정의, task id, run id, 결과 파일은 바꾸지 않는다. 수정 설계는 새 단계 x25–x28로 들어가고
  큐에서 x24 뒤, collect 앞에 놓인다.
- 이미 측정한 값은 버리지 않는다. 설계가 논문 서술과 다른 실험은 값을 그대로 두고 이름과 해석을 고친다.
- 실패와 음의 결과도 표에 남긴다. 측정하지 않은 칸은 `\pending` 또는 `unmeasured`로 남는다.
- 노드 명령은 그대로 `git pull --ff-only && sh v9/run.sh`다.

## 가능성 판단(실행 전)

모든 대조는 5개 seed의 대응 차이다. X1 OLMo MATH에서 Staged − SR은 +0.98 pp [−0.96, +2.92], Staged − Alignment는
+1.03 pp [−0.67, +2.72]였다. 구간 폭에서 역산한 대응 차이의 표준편차는 약 1.4–1.6 pp다.

- n = 5에서 95% 구간의 반폭은 약 1.9 pp다. 차이가 2 pp보다 작으면 구간이 0을 포함한다.
- 1 pp 차이를 검정력 80%로 잡으려면 seed가 약 19개 필요하다. 2 pp는 약 7개면 된다.
- 따라서 x27, x28은 "2 pp 이상의 차이가 있는가"에만 답한다. 차이가 그보다 작으면 결과는 "구분되지 않음"으로 적고,
  방향만으로 우열을 쓰지 않는다.

단계별 판단:

| 단계 | 기대 | 근거 | 판단 |
|---|---|---|---|
| x25 | 방법 간 차이 1 pp 안팎, 구간은 0 포함 | 500문항 × 4응답은 held-out(300 × 8)과 같은 크기의 잡음. X1 차이가 1 pp | 결과가 순위를 가를 가능성은 낮다. 목적은 "훈련 풀 밖 MATH에서도 방향이 뒤집히지 않는다"의 확인 |
| x26 sym | Staged(연장) − SR@B가 X2의 −0.10(OLMo MATH), −1.03(OLMo MBPP)보다 0에 가까워짐 | 남은 예산은 seed당 수 update. 275 근처의 기울기는 25 update당 0.1–0.3 pp | 부호가 바뀔 가능성은 낮다. X2의 비대칭을 없앤 값으로 교체하는 것이 목적 |
| x26 cache | SR, Staged가 Alignment보다 불리해짐 | OLMo MATH에서 cache 6.52 GPU-h는 B 21.39 GPU-h의 30%. SR은 update당 약 0.065 GPU-h이므로 약 100 update를 잃는다 | "동일 연산에서 SR/Staged가 낫다"는 주장은 cache를 예산에 넣으면 유지되지 않을 수 있다. 이 표는 그 경계를 보여 주는 음의 결과가 될 가능성이 높다 |
| x27 | Staged − (Random→SR), Staged − SR(0부터) 모두 2 pp 미만 | X1에서 Random 39.4, SR 39.6, Staged 40.6. 초반 50 update의 차이가 275에서 1 pp를 넘기 어렵다 | Alignment 구간의 고유 효과를 유의하게 보일 가능성은 낮다(약 20–30%). 보이지 않으면 "Staged의 이득은 Alignment 구간 고유의 것이라고 말할 수 없다"로 적는다 |
| x28 | DAPO(재사용)와 MoPPS는 Random보다 0–2 pp 높고 SR, Staged와 구분되지 않음 | 두 방법 모두 중간 난이도 프롬프트를 고른다. SR의 기준(성공률 0.5 근처)과 같은 방향 | Staged가 둘보다 유의하게 높을 가능성은 낮다. 동률이거나 MoPPS가 높으면 그대로 보고한다 |

## 실험별 수정

비용은 X1의 실측(update 25→275, OLMo MATH: Random 16.66, Alignment 31.72, SR 16.36, Staged 17.82 GPU-h)에서 계산했다.
평가 비용은 실측값을 확인하지 못해 GPU-h로 적지 않고 평가 횟수로 적는다.

### X12 → x25: 훈련 풀 밖 MATH 벤치마크

- 결함: MATH 코호트의 후보 400문항과 검증 100문항이 MATH-500 전체다. 오염 필터가 500문항을 모두 지워 평가할 문항이 없고,
  0으로 나누는 오류로 65개 task가 실패했다(OLMo MATH 25, Qwen MATH 20, Llama MATH 20).
- 수정: X12의 MATH-500 칸은 "해당 없음"으로 확정한다(task를 만들지 않는다). AIME24, AIME25, AMC23, HumanEval은 그대로다.
  x25는 Hendrycks MATH test 5,000문항에서 MATH-500과 겹치지 않는 4,500문항 중 500문항을 고정 규칙(정규화한 문제문의
  SHA-256 오름차순)으로 뽑은 `mathrest`로 같은 측정을 한다. 문항당 4응답, 코호트의 채점기를 그대로 쓴다.
- 가설: update 275 스냅숏의 방법 간 순위가 held-out과 같은 방향이다.
- 팔: X1의 네 방법과 X11. 코호트: OLMo MATH, Qwen MATH. seed 5–9.
- 지표와 검정: 정답률, seed 대응 차이, 95% 대응 t 구간.
- 반증: Staged − SR 또는 Staged − Alignment의 구간 전체가 0 아래에 있으면 "held-out 결과가 훈련 풀 밖에서도 유지된다"가
  기각된다.
- 비용: 평가 45회(스냅숏당 2,000응답, eval-final 2,400응답과 비슷한 크기). 학습 없음.
- 기존 결과: X12에서 끝난 AIME/AMC/HumanEval 값은 유효하다. AIME(30문항)와 AMC23(40문항)은 한 문항이 3.3 pp, 2.5 pp라
  1–2 pp 차이를 가르지 못한다. 방향 참고로만 쓴다.
- 문헌: Hendrycks et al. 2021(MATH); MATH-500은 Lightman et al. 2023(PRM800K)의 test 분할 부분집합이다.

### 동일 연산 비교(X2, X10, 본문 equal-compute) → x26

- 결함 1(비대칭): X2는 B를 Staged의 평균 비용으로 잡고 SR은 B까지 연장하지만, 자기 비용이 B보다 작은 Staged seed는 275에서
  멈춘다. 남은 예산이 버려진다.
- 결함 2(cache): B는 초기 모델의 성공률 cache를 만드는 비용을 뺀 값이다. SR과 Staged만 cache를 쓴다.
- 수정 x26 sym: Staged를 X2의 SR과 같은 방식으로 B까지 연장해 평가한다. 코호트 OLMo MATH, OLMo MBPP. seed 5–9.
- 수정 x26 cache: V8 예산 B에서 SR과 Staged는 B − cache(seed) 안의 마지막 저장 상태, Alignment는 B 안의 마지막 저장
  상태에서 평가한다. 예산 파일 `frozen/x26_cache_budget.json`은 비용 기록만 읽고 한 번만 쓴다. 코호트 넷. seed 5–9.
- 가설: (sym) 예산을 다 쓴 Staged는 SR@B보다 낮지 않다. (cache) cache 비용을 예산에 넣어도 Staged는 Alignment보다 낮지 않다.
- 지표와 검정: held-out 보상, 대응 차이, 95% 구간. cache 부분의 세 대조는 Holm 보정.
- 반증: (sym) Staged(연장) − SR@B의 구간이 0 아래. (cache) Staged − Alignment의 구간이 0 아래이면 "cache가 이미 있을 때만
  동일 연산 우위"로 주장을 좁힌다.
- 비용: sym은 seed당 최대 수십 update의 SR 연장(코호트 둘 합쳐 5 GPU-h 미만)과 평가 10회. cache는 저장된 스냅숏의 평가만
  한다(최대 40회, X19가 같은 스냅숏을 평가했으면 파일을 다시 쓴다).
- 남는 한계: 예산 안의 끝점은 25 update 간격의 저장 상태다. 쓰지 못한 예산은 Alignment가 최대 약 3 GPU-h, SR이 최대 약
  1.6 GPU-h다. `x26_budget.tex`의 비용 열이 실제로 쓴 비용을 보여 준다. 끝점을 예산에 정확히 맞추는 재실행은 넣지 않았다.
  Alignment의 선택 비용이 25 update 블록의 처음에 한꺼번에 들어 블록 중간 끝점이 Alignment에 불리해지기 때문이다.
- 기존 결과: X2, X10, 본문 equal-compute 값은 "cache가 이미 있고, 끝점은 저장 상태"라는 정의 아래 유효하다. X2의
  Staged@B 행은 "275에서 멈춘 Staged"로 표기한다.
- 문헌: Dehghani et al. 2021(The Efficiency Misnomer: 비용 척도에 무엇을 넣는지에 따라 순위가 바뀐다).

### X13, X14, X21 → x27: Alignment 구간의 분리

- 결함: 모든 팔이 Alignment 25 update 접두를 공유한다. τ0 = 50이므로 X13(Random 25–50 → SR), X14(SR 25–50 →
  Alignment), X21은 Staged와 25 update 한 블록만 다르다. "SR" 팔도 Alignment 0–25 뒤의 SR이다.
- 수정: 초기 모델에서 시작하는 세 팔을 추가한다. 0–τ0 구간 전체가 팔 사이의 차이가 된다.
  - `sr0`: SR 0 → 275
  - `random0_then_sr`: Random 0 → τ0, 그 뒤 SR
  - `sr0_then_alignment`: SR 0 → τ0, 그 뒤 Alignment(순서 반전)
- 비교 대상: 같은 seed의 Staged(Alignment 0 → τ0 → SR), Alignment, SR(X1). 코호트 OLMo MATH. seed 5–9. update 275.
- 가설: Staged > random0_then_sr(선택 없는 워밍업보다 낫다), Staged > sr0(Alignment 구간이 기여한다),
  Staged > sr0_then_alignment(순서가 중요하다).
- 지표와 검정: update 275의 held-out 보상, 대응 차이, 95% 구간, 세 대조 Holm 보정. 25 update마다의 held-out 곡선과
  훈련 배치 보상을 따로 내보낸다.
- 반증: Staged − random0_then_sr의 구간이 0을 포함하면 "Alignment 구간의 효과"를 워밍업 일반의 효과와 구분하지 못한 것이다.
  Staged − sr0_then_alignment가 0을 포함하면 순서 주장을 쓰지 않는다.
- 비용: seed당 sr0 18.0 + random0 3.3 + random0→SR 14.7 + sr0→Alignment 28.5 = 64.5 GPU-h, 5 seed 약 323 GPU-h.
  곡선 평가는 seed당 팔마다 9회다.
- 주의: x27의 0–25 구간은 V8 접두 파일이 아니라 같은 seed로 새로 학습한다. Staged는 V8 접두에서 이어진 기존 run이다.
- 기존 결과: X13, X14, X21 값은 유효하고 "25–50 한 블록의 교체"로 표기한다.
- 선행 연구와의 관계: DEPO(arXiv 2509.01321)는 오프라인 선별 뒤 온라인 필터링을 하는 2단계 방법이다. 싼 단계가 먼저
  오는 반대 순서이고, `sr0_then_alignment`가 그 순서에 해당하는 대조다.
- 문헌: Bengio et al. 2009(curriculum learning: 초반 데이터 순서의 효과); Mindermann et al. 2022(RHO-LOSS: hold-out
  기울기 정보로 고른 예제의 이득); Killamsetty et al. 2021(GRAD-MATCH: 검증 기울기 정합 선택).

### X9, X11 → x28: 발표된 온라인 기준선

- 결함(X11): DAPO의 dynamic sampling은 정답률이 0과 1 사이인 프롬프트의 **그 샘플**로 학습한다(Yu et al. 2025,
  arXiv 2503.14476, Sec. 3.2, Eq. 11, Algorithm 1). X11은 필터에 쓴 응답을 버리고 학습 때 새로 생성한다. 걸러진 프롬프트가
  다시 전부 정답이거나 전부 오답일 수 있고 생성 비용이 두 번 든다.
- 결함(X9): 전체 풀(400 × 8응답)의 cache를 25 update마다 다시 만든다. 발표된 방법이 아니고 "cache가 항상 최신이면"의
  상한 대조다.
- 수정 `dapo_reuse`: 슬롯마다 후보를 차례로 생성해 처음 나온 혼합(0 < 정답 수 < 8) 프롬프트를 채택하고, 그 생성 결과를
  그대로 학습에 쓴다. 후보가 다하면 슬롯의 첫 후보로 채운다. 스캔 생성은 선택 비용으로 계상한다. 구현은 학습용 난수
  seed로 미리 생성해 같은 응답을 재현하는 방식이고, update마다 "미리 읽은 배치 평균 = 학습한 배치 평균"을 기록한다.
- 수정 `mopps`: MoPPS(Qu et al., KDD 2026, arXiv 2507.04632). 프롬프트별 Beta(1,1) 사후분포, 후보 64개(배치 4 × 16)에서
  Thompson 표본이 0.5에 가장 가까운 4개를 고르고, 학습한 응답의 정오로 사후분포를 한 번 갱신한다. 감쇠 1.0. 추가 생성이
  없다. 학습 응답을 읽기 위한 사전 생성 시간은 알고리즘 비용 밖의 별도 항목으로 기록하고 표에 적는다.
- 왜 필요한가: 학습 응답만으로 갱신하는 성공률 사후분포(MoPPS, BOTS(arXiv 2510.26374), TSC(arXiv 2611.39369),
  GRESO(arXiv 2506.02177) 계열)는 cache만큼 싸고 모델 변화를 따라간다. cache나 Alignment 구간이 필요한지를 직접 묻는
  기준선이고, X9와 X11은 이를 대신하지 못한다. 이 계열에서 MoPPS를 고른 이유는 추가 생성이 없고, 공개 구현의 기본값이
  정해져 있으며, 저장소에 이전 버전(V4–V8)의 MoPPS 구현과 비교 문서(`docs/MOPPS_COMPARISON.md`, `src/mopps.py`)가 있어
  설정을 대조할 수 있기 때문이다. GRESO(보상 이력으로 무분산 프롬프트를 건너뛰는 필터), BOTS, TSC는 실행하지 않고
  관련 연구로 서술한다.
- 서술할 때 지킬 선행 연구: 초기 모델의 성공률을 한 번 측정해 선택 점수로 쓰는 것은 Hard Examples(arXiv 2508.14094)와
  sGPO(arXiv 2606.08854)가 먼저 했다. SR 팔은 "기존 점수"로 적고, 새로 주장하는 것은 전환 일정이다.
- DAPO와 다른 점: 배치 4 × 8(DAPO는 512 × 16), 후보 풀이 유한(40), DAPO의 clip, token-level loss, overlong shaping은 넣지
  않는다. 이름은 "DAPO dynamic sampling(재사용)"이다.
- 팔: dapo_reuse, mopps. 비교 대상: Random, SR, Staged, Alignment(X1), X11, X9. 코호트 OLMo MATH. seed 5–9. V8 접두(25)에서
  시작, update 275.
- 가설: Staged는 두 온라인 기준선보다 낮지 않다(동일 update). 비용은 표에 같이 적는다.
- 지표와 검정: update 275 held-out 보상, 대응 차이, 95% 구간, Staged 대 두 기준선 Holm 보정, 방법별 알고리즘 비용.
- 반증: Staged − mopps 또는 Staged − dapo_reuse의 구간이 0 아래이면 "cache 기반 선택이 온라인 선택에 뒤지지 않는다"가
  기각된다.
- 비용: dapo_reuse는 Random 16.7 GPU-h에 스캔 생성이 더해져 seed당 17–25 GPU-h, mopps는 사전 생성을 포함해 17–22 GPU-h.
  5 seed 합계 약 170–235 GPU-h. 곡선 평가는 seed당 팔마다 9회.
- 비용 표기: dapo_reuse의 비용 열은 run의 실측 알고리즘 비용(스캔 + 학습)이다. 학습 단계가 채택된 응답을 한 번 더
  생성하므로 한 번만 생성하는 구현보다 크다. 그 몫은 백엔드가 따로 잰 경우 표 아래 주석에 적는다.
- 기존 결과: X9, X11 값은 유효하다. X11은 "필터 후 재생성", X9는 "전체 cache 주기 갱신(상한 대조)"으로 표기한다.

### X16(전환 시점에 cache 한 번 재구축): 구현 완료, 큐에 있음

- 상태: 코드, 표(`x16_refresh.tex`, `x18_rule.tex`), 큐 등록(x15 뒤, x17 앞)이 모두 되어 있다. 원고의 TODO와 큐 목록에만
  빠져 있다. 설계 변경은 없다.
- 내용: τ0의 궤적 스냅숏에서 cache를 현재 정책으로 한 번 다시 만든 뒤 SR로 275까지. 코호트 넷, seed 5–9. update 275와
  V8 예산 B에서 평가한다(재구축 비용 포함).
- 가설: Staged-refresh ≥ Staged(전환 시점의 cache 노후가 손실을 만든다면 재구축이 이를 줄인다).
- 반증: Staged-refresh − Staged의 구간이 0을 포함하면 τ0 = 50에서 cache 노후는 측정 가능한 손실이 아니다. 동일 연산에서
  Staged-refresh가 Staged보다 낮으면 재구축 비용이 이득보다 크다.
- 한계: B보다 싸게 끝난 run은 275에서 평가하고 연장하지 않는다(X2와 같은 방향의 보수적 처리).
- 비용: seed당 Staged 꼬리(τ0→275, 약 15 GPU-h)에 재구축 1회(OLMo MATH cache 6.5 GPU-h 수준)를 더한 값. OLMo 두 코호트는
  seed당 약 21 GPU-h, 5 seed 약 107 GPU-h씩이다. Qwen 두 코호트는 SR 비용(80–90 GPU-h)에 재구축이 더해져 seed당
  약 100 GPU-h 이상이고, cache 재구축 실측값을 확인하지 못해 합계를 적지 않는다.
- 문헌: sGPO의 재프로파일링, TSC와 Aperture(arXiv 2610.25325)의 고정 점수 노후 측정.

### X8(hold 대조): 설계 유지

- 판정: 결함 없음. Alignment가 한 배치를 25 update 동안 유지하는 것과 같은 조건을 SR, Random에 주어 "선택 기준"과 "배치
  유지"를 분리한다. Staged-hold는 τ0의 궤적 스냅숏에서 시작한다.
- 한계: n = 5라 2 pp 미만의 차이는 가르지 못한다. 모든 팔이 Alignment 0–25 접두를 공유한다.
- 반증: SR-hold − SR 또는 Random-hold − Random의 구간이 0 위에 있으면 Alignment의 이득 일부가 배치 유지에서 온 것이다.
- 추가 실행 없음.

### X10(0.75 B, 1.25 B): 설계 유지, 해석 한정

- 판정: 예산 정의와 끝점 규칙은 본문 equal-compute와 같다. cache 비용이 빠져 있고 끝점이 저장 상태라는 두 한계를 그대로
  갖는다. 0.75 B에서는 SR과 Staged도 25 간격 끝점에서 평가된다.
- 조치: 값은 유지한다. cache를 넣은 비교는 x26 cache가 B에서만 한다. 0.75 B, 1.25 B의 cache 포함 비교는 x26의 결과를
  보고 정한다.

### X5(표류와 신뢰도): 재실행 없음, 표기 보완

- |p_t − p_β|는 8응답 추정치 둘의 차이다. p가 0.2–0.5일 때 같은 p에서 뽑은 두 추정치의 평균 절대 차이는 0.15–0.20이다.
  OLMo MATH의 0.18–0.21은 이 바닥에 가깝다. 표의 값은 표류의 상한 추정으로 적는다.
- 바닥값은 기록된 프롬프트별 행(`x5/s*/u*/rows.jsonl`)에서 GPU 없이 계산할 수 있다. 이번 커밋에는 넣지 않았다.

### Llama 범위

- Llama 두 코호트에서 Staged는 두 선택기보다 낮았다(MATH에서 Staged − SR −1.27 pp [−2.29, −0.25]). 이 결과는 X1 표에
  그대로 남긴다.
- 새 단계 x25–x28은 논문의 네 설정(OLMo-3, Qwen3.5 × MATH, MBPP) 안에서만 돈다. X12의 Llama task는 계획에 남는다(X12를
  바꾸지 않기 위해서). Llama MATH의 MATH-500 20개는 "해당 없음"이 된다.

### seed 수

- x4, x23의 seed 10–14는 분할과 cache를 seed 5의 번들과 공유하고 학습 난수만 바꾼다. "10 seed"는 학습 난수의 반복이다.
- 1 pp 수준의 주장을 하려면 seed 약 19개가 필요하다. OLMo MATH 네 팔을 seed 15–23까지 늘리면 약 9 × 82.6 = 743 GPU-h다.
  이번 커밋에는 넣지 않았다. x27, x28의 결과를 본 뒤 정한다.

## 실행 순서와 비용 요약

| 단계 | 내용 | 학습 GPU-h(추정) | 평가 |
|---|---|---|---|
| x16 | 전환 시점 cache 재구축(기존 단계, 변경 없음) | OLMo 약 107 × 2, Qwen 미산정 | 최종 20회 + 예산 끝점 |
| x25 | 훈련 풀 밖 MATH 벤치마크 | 0 | 45회 |
| x26 | Staged를 B까지 연장, cache 포함 예산 | 5 미만 | 최대 50회 |
| x27 | 초기 모델에서 시작하는 구간 대조 | 약 323 | 최종 15회 + 곡선 135회 |
| x28 | DAPO(재사용), MoPPS | 약 170–235 | 최종 10회 + 곡선 90회 |

곡선 평가는 다른 단계에 준비된 일이 없을 때만 잡힌다.

## 결과 파일

collect가 기존 출력 폴더에 추가로 쓴다: `x25_bench.tex`, `x26_budget.tex`, `x27_phase.tex`, `x28_baselines.tex`,
`revision_train_rewards.csv`(모든 단계 모든 run의 25 update 구간별 훈련 배치 보상),
`revision_heldout_rewards.csv`(모든 평가 항목의 held-out 보상, 미측정은 `unmeasured`). 두 파일의 값은 섞지 않는다.
`results.json`에는 `x25`–`x28` 키와 대응 구간의 정확한 t 값(`ci_low_exact`, `ci_high_exact`, `p_two_sided_exact`)이 들어간다.
