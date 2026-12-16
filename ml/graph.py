# graph.py — 4단계: 사건·이름으로 바로 이어진 짝에 가산점을 준다.
# 선 = (1) 관련 사건이 하나라도 같다  (2) 한쪽 업적 글에 상대 이름이 나온다.
# 사용법: python graph.py [인물 이름 ...]
import sys
from collections import Counter
from itertools import combinations
from load_data import load_figures
from similarity import gower

LINK_BONUS = 0.1  # 선이 있는 짝에 더하는 점수(2026-12-16 결정). 1을 넘는 값은 6단계 보정에서 맞춘다


def search_names(figures):
    """{인물 id: 업적 글에서 찾을 이름}. 잘못 찾기 쉬운 이름은 None으로 두어 찾지 않는다."""
    base = {f["id"]: f["name"].split("(")[0] for f in figures}  # "무왕(발해)" → "무왕"
    count = Counter(base.values())
    # 두 글자 이름은 다른 낱말 속에 섞여 나올 수 있고, 같은 이름이 둘이면 누구인지 모른다
    return {i: n if len(n) >= 3 and count[n] == 1 else None for i, n in base.items()}


# ---- 핵심 계산 ----
def has_link(a, b, names):
    """두 사람이 사건이나 이름으로 바로 이어져 있으면 True."""
    # 관련 사건 목록에 같은 사건이 하나라도 있으면 선이 있다(&는 겹친 것만 남긴다)
    if set(a["related_events"]) & set(b["related_events"]):
        return True
    # 업적 문장들을 하나의 긴 글로 붙여, 상대 이름이 나오는지 양쪽 다 본다
    text_a = " ".join(a["achievements"])
    text_b = " ".join(b["achievements"])
    name_a, name_b = names[a["id"]], names[b["id"]]
    if name_b and name_b in text_a:  # 이름이 None이면 건너뛴다
        return True
    if name_a and name_a in text_b:
        return True
    return False


def score_with_bonus(a, b, names):
    """Gower 점수에, 선이 있으면 가산점을 더한다."""
    total, parts = gower(a, b)  # parts(항목별 점수)는 여기서 안 쓴다
    if has_link(a, b, names):
        total += LINK_BONUS
    return total


# ---- 출력 ----
if __name__ == "__main__":
    figs = load_figures()
    names = search_names(figs)
    by_name = {f["name"]: f for f in figs}
    links = sum(has_link(a, b, names) for a, b in combinations(figs, 2))
    print(f"이어진 짝: {links}개")
    for name in sys.argv[1:] or ["최영"]:
        t = by_name[name]
        scored = sorted(((score_with_bonus(t, o, names), o) for o in figs if o is not t),
                        key=lambda x: x[0], reverse=True)[:10]
        print(f"== {name} 상위 10명 (* = 가산점 받음)")
        for rank, (s, o) in enumerate(scored, 1):
            print(f"{rank:>2}. {o['name']} {s:.3f}{' *' if has_link(t, o, names) else ''}")
