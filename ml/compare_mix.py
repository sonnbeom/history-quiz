# compare_mix.py — 6단계: 속성 점수(Gower+가산점)에 글 점수(LSA+sroberta)를 몇 % 섞을지 비교한다.
# 최종 = 속성 × (1−글 비율) + 글 × 글 비율
# 글 점수: RRF 값을 정답 인물마다 최고 1, 최저 0으로 맞춘 것(rrf값) / 순위를 고르게 1~0으로 편 것(순위백분위)
#   / LSA·sroberta 점수를 모든 정답에 같은 기준으로 맞춘 것(절대, combine.py. 최종 채택)
# 채점은 종합 등급 nDCG@10(정답 인물 12명). 판정 없는 후보는 0등급으로 친다.
# 사용법: python compare_mix.py   (결과 정리: docs/ml_combine_experiments.md)
import statistics
import numpy as np
from load_data import load_figures
from choose_text import tables, ranking, confusable_rank, RRF_K
from graph import score_with_bonus, search_names
from collect_judgments import collect
from ndcg import TARGETS, GAINS, ndcg, bootstrap
from similarity import mid_year
from combine import text_scores_abs

SHARES = (0, 0.1, 0.2, 0.3, 0.4, 0.5, 1)
EXAMPLES = [("고종", "순종"), ("고종", "김옥균"), ("고종", "최충헌"),
            ("세종대왕", "성종(조선)"), ("세종대왕", "이성계"), ("세종대왕", "지증왕")]


def text_scores(tabs, n):
    """글 순위표들을 RRF로 섞어 0~1 점수로 바꾼다. → (rrf값 표, 순위백분위 표). 행 = 정답 인물."""
    by_value, by_rank = np.zeros((n, n)), np.zeros((n, n))
    for i in range(n):
        s = np.zeros(n)
        for tab in tabs:
            for r, j in enumerate(ranking(tab, i)):
                s[j] += 1 / (RRF_K + r + 1)
        others = [j for j in range(n) if j != i]
        lo, hi = s[others].min(), s[others].max()
        by_value[i, others] = (s[others] - lo) / (hi - lo)
        for r, j in enumerate(sorted(others, key=lambda j: -s[j])):
            by_rank[i, j] = 1 - r / (n - 2)
    return by_value, by_rank


if __name__ == "__main__":
    figs = load_figures()
    ids, tab = tables()
    n = len(ids)
    fig = {f["id"]: f for f in figs}
    names = search_names(figs)
    name = [fig[i]["name"] for i in ids]
    attr = np.array([[score_with_bonus(fig[a], fig[b], names) if a != b else 0 for b in ids] for a in ids])
    grades = {t: collect(t, s)[0] for t, s in TARGETS}
    years = [mid_year(fig[i]) for i in ids]
    base = {}  # 이득 → 글 0%일 때 정답 인물별 nDCG

    for label, text in zip(("rrf값", "순위백분위", "절대"), (*text_scores([tab["lsa"], tab["sroberta"]], n),
                                                        text_scores_abs(tab["lsa"], tab["sroberta"]))):
        for w in SHARES:
            mixed = (1 - w) * attr + w * text
            order = [ranking(mixed, i) for i in range(n)]
            print(f"\n[{label}] 글 {w:.0%}")
            for gname, gain in GAINS.items():
                vals = []
                for t, _ in TARGETS:
                    top = [name[j] for j in order[name.index(t)][:10]]
                    vals.append(ndcg(top, {**{x: 0 for x in top}, **grades[t]}, gain))
                base.setdefault(gname, vals)
                win, (lo, hi) = bootstrap(vals, base[gname])
                print(f"  nDCG({gname}) 평균 {statistics.mean(vals):.3f} 최저 {min(vals):.3f}"
                      f" | 글 0%를 이긴 비율 {win:.0%} [{lo:+.3f}, {hi:+.3f}]")
            avg, top10 = confusable_rank(lambda i: order[i], figs, ids)
            gap = statistics.mean(abs(years[i] - years[j]) for i in range(n) for j in order[i][:10])
            print(f"  헷갈리는 짝 {avg:.2f}위, 10위 안 {top10:.0%} | 상위 10명 연도 차 {gap:.0f}년")
            print("  " + ", ".join(f"{a}–{b} {order[name.index(a)].index(name.index(b)) + 1}위" for a, b in EXAMPLES))
