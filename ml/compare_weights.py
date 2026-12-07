# compare_weights.py — 무게 세트 여러 개를 나란히 놓고 순위가 어떻게 바뀌는지 본다.
# 사용법: python compare_weights.py [기준 인물] [보여줄 개수]
import sys
from load_data import load_figures
import similarity

# 비교할 무게 세트: 이름 → {항목: 무게}. 필요하면 여기에 세트를 더한다.
WEIGHT_SETS = {
    "지금": {"era": 25, "state": 20, "roles": 20, "fields": 20, "year": 15},
    "시기35+35": {"era": 35, "state": 20, "roles": 20, "fields": 20, "year": 35},
    "시기30+30": {"era": 30, "state": 20, "roles": 20, "fields": 20, "year": 30},
    "연도만45": {"era": 25, "state": 20, "roles": 20, "fields": 20, "year": 45},
}


def ranking(target, figures):
    """현재 similarity.WEIGHTS로 target 기준 순위(이름 리스트, 높은 순)를 만든다."""
    scored = [(similarity.gower(target, o)[0], o["name"]) for o in figures if o is not target]
    scored.sort(reverse=True)
    return scored


def confusable_mean_rank(figures):
    """참고용: 헷갈리는 인물(confusable_ids) 짝이 상대 기준 순위에서 평균 몇 위에 오나(낮을수록 위)."""
    by_id = {f["id"]: f for f in figures}
    ranks = []
    for f in figures:
        names = [n for _, n in ranking(f, figures)]
        for cid in f["confusable_ids"]:
            if cid in by_id:
                ranks.append(names.index(by_id[cid]["name"]) + 1)
    return sum(ranks) / len(ranks)


def main():
    name = sys.argv[1] if len(sys.argv) > 1 else "세종대왕"
    top_n = int(sys.argv[2]) if len(sys.argv) > 2 else 10
    figures = load_figures()
    target = next(f for f in figures if f["name"] == name)
    original = dict(similarity.WEIGHTS)

    for label, weights in WEIGHT_SETS.items():
        similarity.WEIGHTS.clear()
        similarity.WEIGHTS.update(weights)  # gower()가 읽는 전역 무게를 잠시 바꾼다
        total = sum(weights.values())
        time_share = (weights["era"] + weights["year"]) / total
        print(f"== {label}  {weights}  시기 비율 {time_share:.0%}  "
              f"헷갈리는 짝 평균 순위 {confusable_mean_rank(figures):.1f}위")
        for i, (score, other) in enumerate(ranking(target, figures)[:top_n], 1):
            print(f"  {i:2}. {other:<8} {score:.3f}")

    similarity.WEIGHTS.clear()
    similarity.WEIGHTS.update(original)


if __name__ == "__main__":
    main()
