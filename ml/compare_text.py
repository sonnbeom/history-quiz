# compare_text.py — 글 방법(BM25 / LSA / 임베딩 4종)을 같은 잣대로 비교한다.
# 잣대(참고용): 헷갈리는 짝(confusable_ids)이 상대 기준 순위에서 평균 몇 위인가, 10위 안에 든 비율.
# 사용법: python compare_text.py
import numpy as np
from load_data import load_figures
from tfidf import build as build_bm25
from lsa import build_matrix, lsa, cosine_rows
from embed import build as build_embed


def confusable_stats(ids, sim, figs):
    """sim: 사람 × 사람 유사도. (평균 순위, 10위 안 비율, 짝 수)."""
    pos = {fid: n for n, fid in enumerate(ids)}
    ranks = []
    for f in figs:
        i = pos[f["id"]]
        order = [j for j in np.argsort(-sim[i]) if j != i]   # 자기 자신 빼고 높은 순
        for cid in f["confusable_ids"]:
            if cid in pos:
                ranks.append(order.index(pos[cid]) + 1)
    ranks = np.array(ranks)
    return ranks.mean(), (ranks <= 10).mean(), len(ranks)


if __name__ == "__main__":
    figs = load_figures()
    ids, _, X = build_matrix(build_bm25())
    methods = {"BM25": cosine_rows(X), "LSA k=25": cosine_rows(lsa(X, 25)[0])}
    for alias in ["sroberta", "minilm", "bge", "bge_whole"]:
        eids, M = build_embed(alias)
        assert eids == ids, "인물 순서가 다름"
        methods[alias] = cosine_rows(M)
    print(f"{'방법':<10} 평균 순위  10위 안")
    for name, sim in methods.items():
        mean, top10, n = confusable_stats(ids, sim, figs)
        print(f"{name:<10} {mean:7.1f}위  {top10:6.0%}")
    print(f"(헷갈리는 짝 {n}개)")
