
# similarity.py — 두 인물의 속성 유사도를 Gower 방식으로 계산한다.
# Gower = 항목마다 알맞은 채점법으로 0~1 점수를 내고 → 가중 평균한다.
import math

# ---- 설정값: 결과를 보며 같이 조정할 숫자들 ----
# 시대를 시간 순서로 줄 세운 것. 리스트에서 위치(index) 차이 = 시대가 몇 칸 떨어졌나.
ERA_ORDER = ["고조선", "삼국", "남북국", "고려", "조선 전기", "조선 후기", "개항기", "일제강점기", "현대"]
ADJACENT_ERA_SCORE = 0.0          # 바로 옆 시대일 때 주는 일부 점수. 0.5→0(2026-12-07): 시대 길이가 들쭉날쭉해 700년 떨어진 짝도 받고, 가까운 짝은 연도 점수와 겹침
SAME_ERA_OTHER_STATE_SCORE = 0.5  # 같은 시대의 다른 나라(예: 고구려·백제)에 주는 일부 점수
YEAR_SCALE = 100                  # 연도 곡선 척도: 100년 차이면 점수가 e^-1 ≈ 0.37
WEIGHTS = {"era": 25, "state": 20, "roles": 20, "fields": 20, "year": 45}  # 항목별 무게(합 130, 비율로 작동). 연도만 15→45(2026-12-07): 시기 비율 54%, 시대와 중복 세기 피함

# ---- 항목별 채점 함수: 모두 0~1을 돌려준다 ----
def era_score(a, b):
    """시대: 같으면 1, 한 칸 차이면 일부 점수, 그 이상이면 0."""
    gap = abs(ERA_ORDER.index(a["era"]) - ERA_ORDER.index(b["era"]))  # 칸 수 차이
    if gap == 0:
        return 1.0
    if gap == 1:
        return ADJACENT_ERA_SCORE
    return 0.0


def state_score(a, b):
    """국가: 같은 나라면 1, 나라는 다르지만 같은 시대면 일부 점수, 아니면 0."""
    # "해당 없음"끼리는 같은 나라로 치지 않는다(나라가 없다는 뜻이지 같은 나라가 아니므로).
    if a["state"] == b["state"] and a["state"] != "해당 없음":
        return 1.0
    if a["era"] == b["era"]:
        return SAME_ERA_OTHER_STATE_SCORE
    return 0.0


def jaccard(set_a, set_b):
    """Jaccard = 겹친 개수 / 합친 개수. 둘 다 없는 값은 세지 않는다."""
    set_a, set_b = set(set_a), set(set_b)  # 리스트 → 집합(중복 제거, &·| 연산 가능)
    union = set_a | set_b                  # 합집합: 둘 중 하나라도 가진 값
    if not union:                          # 둘 다 비어 있으면 0으로 나누기가 되니 막는다
        return 0.0
    return len(set_a & set_b) / len(union) # &는 교집합: 둘 다 가진 값


def cosine(set_a, set_b):
    """코사인 = 겹친 개수 / √(A 개수 × B 개수). 한쪽에만 있는 값을 Jaccard보다 덜 깎는다.
    (2026-12-07) 값이 몇 개 붙었는지는 DB 작성 때의 우연이라, 개수에 덜 휘둘리는 쪽을 고름."""
    set_a, set_b = set(set_a), set(set_b)   # 리스트 → 집합
    if not set_a or not set_b:              # 한쪽이 비면 분모가 0 → 막는다
        return 0.0
    overlap = len(set_a & set_b)            # 둘 다 가진 값의 개수
    return overlap / math.sqrt(len(set_a) * len(set_b))  # 예: [군사,경제,외교] vs [군사] → 1/√3 = 0.58


def mid_year(fig):
    """활동 기간의 가운데 해. 기간 길이가 달라도 한 점으로 비교하려고 쓴다."""
    ap = fig["active_period"]
    return (ap["start"] + ap["end"]) / 2


def year_score(a, b):
    """활동 연도: 가우스 곡선(2026-12-07 결정). 차이 0년이면 1, 척도(100년)를 넘으면 급하게 0에 가까워진다."""
    d = abs(mid_year(a) - mid_year(b))  # 몇 년 떨어졌나
    return math.exp(-(d / YEAR_SCALE) ** 2)  # 가우스: 차이를 척도로 나눠 제곱 → 가까우면 거의 안 깎고, 멀면 급히 0 (25년 0.94, 50년 0.78, 100년 0.37, 200년 0.02)


# ---- Gower: 항목 점수를 모아 가중 평균 ----
def gower(a, b):
    """최종 속성 점수(0~1)와 항목별 점수를 함께 돌려준다(왜 그 점수인지 보려고)."""
    parts = {
        "era": era_score(a, b),
        "state": state_score(a, b),
        "roles": cosine(a["roles"], b["roles"]),    # Jaccard → 코사인(2026-12-07)
        "fields": cosine(a["fields"], b["fields"]),
        "year": year_score(a, b),
    }
    # 가중 평균 = Σ(무게 × 점수) / Σ무게
    total = sum(WEIGHTS[k] * parts[k] for k in parts) / sum(WEIGHTS.values())
    return total, parts