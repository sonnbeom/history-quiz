# judge.py — 5단계 시험지: 후보를 모으고, AI가 답한 관계·나라·역할을 종합 등급(0~3)으로 바꾼다.
# 사용법: python judge.py 의천   → 후보 목록(점수와 순위는 숨기고 섞은 순서 3가지)
import random
import sys
from load_data import load_figures
from graph import score_with_bonus, search_names
from lsa import build_matrix, cosine_rows, lsa
from tfidf import build
from embed import build as build_embed

EMBED_MODELS = ("sroberta", "minilm", "bge", "bge_whole")

SAME_PERIOD_GAP = 50  # 활동 기간이 겹치거나 이 햇수 안이면 같은 시기
ROLE_SIMILAR = 2      # 역할 점수가 이 값 이상이면 "닮았다"


def period_gap(a, b):
    """활동 기간 사이의 빈 햇수. 겹치면 0. 예: 이성계(~1398)와 세조(1455~)는 57."""
    pa, pb = a["active_period"], b["active_period"]
    return max(0, pa["start"] - pb["end"], pb["start"] - pa["end"])


def grade(gap, relation, same_state, role):
    """3 매우 가까움 / 2 가까움 / 1 조금 관련 / 0 거의 무관."""
    if relation in ("같은 편", "반대편", "직접"):
        return 3
    same_period = gap <= SAME_PERIOD_GAP
    if same_period and same_state:
        return 2
    if same_period or relation == "후손" or role >= ROLE_SIMILAR:
        return 1
    return 0


def pool(target, figs, top=10):
    """{방법 이름: 상위 top명의 id}. 방법마다 뽑은 사람을 합치면 후보가 된다."""
    others = [f for f in figs if f["id"] != target["id"]]
    names = search_names(figs)
    ids, _, X = build_matrix(build())
    t = ids.index(target["id"])
    scores = {"gower": {o["id"]: score_with_bonus(target, o, names) for o in others}}
    tables = {"bm25": cosine_rows(X), "lsa": cosine_rows(lsa(X, 25)[0])}
    for alias in EMBED_MODELS:   # 5단계: 본 시험에서 채점할 임베딩 방법도 후보를 낸다
        eids, M = build_embed(alias)
        assert eids == ids, "인물 순서가 다름"
        tables[alias] = cosine_rows(M)
    for method, table in tables.items():
        scores[method] = {o["id"]: table[t, ids.index(o["id"])] for o in others}
    return {m: sorted(s, key=s.get, reverse=True)[:top] for m, s in scores.items()}


if __name__ == "__main__":
    figs = load_figures()
    by_id = {f["id"]: f for f in figs}
    target = next(f for f in figs if f["name"] == sys.argv[1])
    cands = sorted({i for top in pool(target, figs).values() for i in top})
    for seed in (1, 2, 3):
        order = random.Random(seed).sample(cands, len(cands))
        print(f"== 순서 {seed} ({len(order)}명)")
        for i in order:
            f, p = by_id[i], by_id[i]["active_period"]
            print(f"{f['name']}({f['state']}, {p['start']}~{p['end']})")
