# baselines.py — 비교 기준(전체 멀티핫 코사인·전체 Jaccard)을 계산해 지금 방식(Gower)과 비교한다.
# 전체 멀티핫 = 항목 구분 없이 한 사람의 값을 전부 한 줄로 늘어놓은 것.
#   예: 세종대왕 → {시대:조선 전기, 국가:조선, 역할:국왕, 분야:정치, 분야:학문, 분야:과학기술} (6칸이 1, 나머지 0)
# 연도는 숫자라 멀티핫에 못 넣는다 → 비교 기준에는 연도가 없다(이것도 차이의 일부).
# 사용법: python baselines.py [기준 인물 이름 ...]
import math
import statistics
import sys
from load_data import load_figures
import similarity
from similarity import gower, jaccard


def tokens(fig):
    """한 사람의 모든 범주 값을 '항목:값' 꼴로 모은다. 항목을 붙여야 다른 항목의 같은 글자가 섞이지 않는다."""
    t = {f"era:{fig['era']}"}
    if fig["state"] != "해당 없음":  # Gower와 같게: '해당 없음'끼리 같은 나라로 치지 않음
        t.add(f"state:{fig['state']}")
    t |= {f"role:{r}" for r in fig["roles"]}
    t |= {f"field:{v}" for v in fig["fields"]}
    return t


def cosine_all(a, b):
    ta, tb = tokens(a), tokens(b)
    return len(ta & tb) / math.sqrt(len(ta) * len(tb))


def jaccard_all(a, b):
    return jaccard(tokens(a), tokens(b))


def gower_no_year(a, b):
    _, parts = gower(a, b)
    w = {k: v for k, v in similarity.WEIGHTS.items() if k != "year"}
    return sum(w[k] * parts[k] for k in w) / sum(w.values())


METHODS = {
    "Gower(지금)": lambda a, b: gower(a, b)[0],
    "Gower(연도 뺌)": lambda a, b: gower_no_year(a, b),  # 비교 기준과 같은 정보만 쓰게 해서 '항목별 채점' 효과만 본다
    "전체 코사인": cosine_all,
    "전체 Jaccard": jaccard_all,
}


def mid(f):
    ap = f["active_period"]
    return (ap["start"] + ap["end"]) / 2


def main():
    figs = load_figures()
    top = {}  # 방법 → {인물 이름: 상위 5명 이름 목록}
    print("방법          | 점수 종류 수 | 1위 동점 인물 수 | 상위5 평균 연도 차 | 상위5 Gower와 겹침")
    for name, fn in METHODS.items():
        distinct, tied_first, gaps, top[name] = set(), 0, [], {}
        for t in figs:
            scored = sorted(((fn(t, o), o) for o in figs if o is not t), key=lambda x: -x[0])
            distinct |= {round(s, 6) for s, _ in scored}
            if abs(scored[0][0] - scored[1][0]) < 1e-9:  # 1위가 혼자가 아니면 순위를 못 가린 것
                tied_first += 1
            gaps += [abs(mid(t) - mid(o)) for _, o in scored[:5]]
            top[name][t["name"]] = [o["name"] for _, o in scored[:5]]
        overlap = statistics.mean(
            len(set(top[name][n]) & set(top["Gower(지금)"][n])) for n in top[name])
        print(f"{name:<12} | {len(distinct):>10} | {tied_first:>14} | {statistics.mean(gaps):>14.0f}년 | {overlap:.2f}/5")

    by = {f["name"]: f for f in figs}
    for n in sys.argv[1:] or ["세종대왕", "장보고"]:
        print(f"\n== {n} 상위 5명")
        for name, fn in METHODS.items():
            scored = sorted(((fn(by[n], o), o) for o in figs if o is not by[n]), key=lambda x: -x[0])[:5]
            print(f"  {name:<12}", ", ".join(f"{o['name']}({s:.2f})" for s, o in scored))


if __name__ == "__main__":
    main()
