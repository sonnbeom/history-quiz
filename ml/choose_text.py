# choose_text.py — 5단계: 글 방법 고르기 근거. 12명 본 시험 점수를 평균 말고 다른 각도로 본다.
#   - 안정성: 최저점, 표준편차, 정답 인물별 꼴찌 횟수
#   - 섞기: 두 방법의 순위를 RRF(1/(60+순위) 합)로 섞은 것도 같은 시험으로 채점
#     (섞은 방법의 상위 10명 중 판정 안 받은 사람은 0등급으로 친다 → 점수의 하한)
#   - 헷갈리는 짝 잣대: confusable_ids가 평균 몇 위에 오는지
# 사용법: python choose_text.py
import statistics
import numpy as np
from load_data import load_figures
from lsa import build_matrix, cosine_rows, lsa
from tfidf import build
from embed import build as build_embed
from collect_judgments import collect
from ndcg import TARGETS, GAINS, ndcg, bootstrap

BASE = ("bm25", "lsa", "sroberta", "minilm", "bge", "bge_whole")
MIXES = [("bm25", "sroberta"), ("bm25", "bge"), ("lsa", "sroberta"), ("sroberta", "bge")]
RRF_K = 60


def tables(aliases=BASE[2:]):
    """글 방법별 점수 표. aliases로 필요한 임베딩 모델만 고를 수 있다(점수표는 sroberta만 쓴다)."""
    ids, _, X = build_matrix(build())
    t = {"bm25": cosine_rows(X), "lsa": cosine_rows(lsa(X, 25)[0])}
    for alias in aliases:
        eids, M = build_embed(alias)
        assert eids == ids
        t[alias] = cosine_rows(M)
    return ids, t


def ranking(table, i):
    """i번째 사람 기준 나머지 사람 순서(인덱스)."""
    return [j for j in np.argsort(-table[i]) if j != i]


def rrf(tabs, i, n):
    score = np.zeros(n)
    for tab in tabs:
        for r, j in enumerate(ranking(tab, i)):
            score[j] += 1 / (RRF_K + r + 1)
    score[i] = -1
    return [j for j in np.argsort(-score) if j != i]


def confusable_rank(order_of, figs, ids):
    """헷갈리는 짝이 평균 몇 위(1부터)에 오는지, 10위 안 비율."""
    pos = {fid: k for k, fid in enumerate(ids)}
    ranks = []
    for f in figs:
        order = order_of(pos[f["id"]])
        where = {j: r + 1 for r, j in enumerate(order)}
        ranks += [where[pos[c]] for c in f.get("confusable_ids", []) if c in pos]
    return statistics.mean(ranks), sum(r <= 10 for r in ranks) / len(ranks)


if __name__ == "__main__":
    figs = load_figures()
    ids, tab = tables()
    n = len(ids)
    name_of = {fid: f["name"] for fid, f in zip(ids, sorted(figs, key=lambda f: ids.index(f["id"])))}
    name_of = {f["id"]: f["name"] for f in figs}
    pos = {f["name"]: ids.index(f["id"]) for f in figs}

    methods = {m: (lambda i, m=m: ranking(tab[m], i)) for m in BASE}
    for a, b in MIXES:
        methods[f"{a}+{b}"] = lambda i, a=a, b=b: rrf([tab[a], tab[b]], i, n)

    grades = {t: collect(t, s)[2] for t, s in TARGETS}
    scores = {g: {} for g in GAINS}
    unjudged = {}
    for m, order_of in methods.items():
        miss = 0
        for gname, gain in GAINS.items():
            vals = []
            for t, _ in TARGETS:
                top = [name_of[ids[j]] for j in order_of(pos[t])[:10]]
                g = {**{x: 0 for x in top}, **grades[t]}
                if gname == "그대로":
                    miss += sum(x not in grades[t] for x in top)
                vals.append(ndcg(top, g, gain))
            scores[gname][m] = vals
        unjudged[m] = miss

    for gname in GAINS:
        print(f"\n[이득 {gname}] 방법          평균   최저(누구)          표준편차  꼴찌횟수  판정없는후보")
        base_vals = {m: scores[gname][m] for m in BASE}
        worst = [min(BASE, key=lambda m: base_vals[m][k]) for k in range(len(TARGETS))]
        for m, v in scores[gname].items():
            lo = min(range(len(v)), key=v.__getitem__)
            last = worst.count(m) if m in BASE else "-"
            print(f"  {m:18} {statistics.mean(v):.3f}  {v[lo]:.3f}({TARGETS[lo][0]:6})  {statistics.stdev(v):.3f}    {last!s:4}    {unjudged[m]}")
        print("  bootstrap(sroberta와 비교, 이긴 비율 / 차이 95% 구간):")
        for m, v in scores[gname].items():
            if m != "sroberta":
                win, (lo_, hi) = bootstrap(v, scores[gname]["sroberta"])
                print(f"    {m:18} − sroberta  {win:.1%}  [{lo_:+.3f}, {hi:+.3f}]")

    print("\n헷갈리는 짝 평균 순위 / 10위 안")
    for m, order_of in methods.items():
        avg, top10 = confusable_rank(order_of, figs, ids)
        print(f"  {m:18} {avg:5.1f}  {top10:.0%}")
