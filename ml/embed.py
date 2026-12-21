# embed.py — 5단계: 문장 임베딩으로 인물 벡터를 만든다.
# 결정(2026-12-21): 128토큰 제한 때문에 문장별로 임베딩한 뒤 인물마다 하나로 합친다.
#                  bge-m3는 글 통째로 넣은 것(whole)도 같이 만든다.
# 사용법: python embed.py [모델 별명] [인물 이름 ...]   예) python embed.py sroberta 세종대왕
#         모델 별명: sroberta, minilm, bge, bge_whole
import json
import sys
from pathlib import Path
import numpy as np
from load_data import load_figures
from text_tokens import HINTS_PATH
from lsa import cosine_rows

MODELS = {
    "sroberta": "jhgan/ko-sroberta-multitask",
    "minilm": "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2",
    "bge": "BAAI/bge-m3",
}
CACHE_DIR = Path(__file__).resolve().parent / "embeddings"   # 계산 결과 저장(다시 돌릴 때 빠르게)


def figure_sentences(fig, hints):
    """한 사람의 문장 목록 = 업적 + 힌트 2~5단계(text_tokens.figure_text와 같은 재료, 합치지 않고 문장 그대로)."""
    return list(fig["achievements"]) + [h["text"] for h in hints.get(fig["id"], []) if h["level"] >= 2]


def figure_vector(sent_vecs):
    """한 사람의 문장 벡터들(문장 수 × 차원)을 벡터 하나(차원)로 합친다. (사용자 요청으로 Claude가 입력)
    각 문장 벡터는 길이 1로 맞춰져 있어 문장마다 한 표씩. 평균의 크기는 문장 수에 따라 달라지지만 코사인은 방향만 본다."""
    return np.mean(np.stack(sent_vecs), axis=0)


def build(alias):
    """{모델 별명} → (인물 id 목록, 인물 벡터 행렬). 처음 한 번 계산하고 embeddings/에 저장한다."""
    CACHE_DIR.mkdir(exist_ok=True)
    figs = load_figures()
    ids = [f["id"] for f in figs]
    with open(HINTS_PATH, encoding="utf-8") as f:
        hints = json.load(f)
    sents = {f["id"]: figure_sentences(f, hints) for f in figs}

    whole = alias.endswith("_whole")
    model_name = MODELS[alias.removesuffix("_whole")]
    cache = CACHE_DIR / f"{alias}.npy"   # 문장별은 문장 벡터 그대로, 통째는 인물 벡터 저장
    if cache.exists():
        raw = np.load(cache, allow_pickle=True)
    else:
        from sentence_transformers import SentenceTransformer   # 느린 import라 필요할 때만
        model = SentenceTransformer(model_name)
        if whole:   # 글 통째로: 한 사람 = 문장 하나
            raw = model.encode([" ".join(sents[i]) for i in ids], normalize_embeddings=True)
        else:       # 문장별: 모든 문장을 한꺼번에 넣고, 사람별로 다시 나눈다
            flat = [s for i in ids for s in sents[i]]
            vecs = model.encode(flat, normalize_embeddings=True, show_progress_bar=True)
            raw, start = [], 0
            for i in ids:
                n = len(sents[i])
                raw.append(vecs[start:start + n])
                start += n
            raw = np.array(raw, dtype=object)
        np.save(cache, raw, allow_pickle=True)

    if whole:
        return ids, np.asarray(raw, dtype=float)
    return ids, np.stack([figure_vector(v) for v in raw])


if __name__ == "__main__":
    alias = sys.argv[1] if len(sys.argv) > 1 else "sroberta"
    names = sys.argv[2:] or ["세종대왕"]
    name_of = {f["id"]: f["name"] for f in load_figures()}
    ids, M = build(alias)
    print(f"{alias}: 사람 {M.shape[0]} × 차원 {M.shape[1]}")
    sim = cosine_rows(M)
    for name in names:
        i = next(n for n, fid in enumerate(ids) if name_of[fid] == name)
        order = np.argsort(-sim[i])
        top = [(name_of[ids[j]], sim[i, j]) for j in order if j != i][:5]
        print(f"{name} 상위 5명:", ", ".join(f"{n}({s:.3f})" for n, s in top))
