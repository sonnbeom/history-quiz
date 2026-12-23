# vector_db.py — 5단계 (6): 벡터 DB 체험. numpy 전체 계산 vs FAISS vs Chroma 비교.
# 벡터 DB는 유사도 방법이 아니라 "가까운 벡터를 빨리 찾는" 보관·검색 도구. 우리 앱(119명)은 numpy로 충분하고, 이건 학습용.
# 사용법: python vector_db.py [인물 이름] [가짜 벡터 수]   예) python vector_db.py 세종대왕 100000
#   1부: 진짜 119명(sroberta)으로 상위 10명이 셋 다 같은지
#   2부: 가짜 벡터 N개로 늘려서 만드는 시간·찾는 시간·정확도(recall@10) 비교
import sys
import time
import tempfile
import numpy as np
import faiss
import chromadb
from load_data import load_figures
from embed import build

K = 10


def normalize(M):
    """길이 1로 맞추면 내적 = 코사인."""
    M = np.asarray(M, dtype="float32")
    return M / np.linalg.norm(M, axis=1, keepdims=True)


def numpy_top(M, q, k):
    """기준: 전부 계산해서 정렬(정확)."""
    s = M @ q
    return list(np.argsort(-s)[:k])


def faiss_flat(M):
    idx = faiss.IndexFlatIP(M.shape[1])      # 전부 비교(정확). numpy와 같은 일을 C++로
    idx.add(M)
    return idx


def faiss_hnsw(M, ef=64):
    idx = faiss.IndexHNSWFlat(M.shape[1], 32, faiss.METRIC_INNER_PRODUCT)   # 근사: 이웃 그래프를 타고 이동
    idx.hnsw.efSearch = ef
    idx.add(M)
    return idx


def faiss_ivf(M, nprobe=8):
    nlist = max(1, int(np.sqrt(len(M))))     # 묶음 수 ≈ √N
    q = faiss.IndexFlatIP(M.shape[1])
    idx = faiss.IndexIVFFlat(q, M.shape[1], nlist, faiss.METRIC_INNER_PRODUCT)   # 근사: 묶음 몇 개만 뒤짐
    idx.train(M)
    idx.add(M)
    idx.nprobe = nprobe
    return idx


def faiss_top(idx, q, k):
    _, I = idx.search(q[None, :], k)
    return list(I[0])


def chroma_collection(M, metas=None, path=None):
    client = chromadb.PersistentClient(path=path) if path else chromadb.EphemeralClient()
    name = f"c{time.time_ns()}"
    col = client.create_collection(name, metadata={"hnsw:space": "cosine"})   # Chroma 안은 HNSW
    ids = [str(i) for i in range(len(M))]
    step = 5000                               # 한 번에 넣을 수 있는 양에 한도가 있다
    for s in range(0, len(M), step):
        kw = {"ids": ids[s:s + step], "embeddings": M[s:s + step].tolist()}
        if metas:
            kw["metadatas"] = metas[s:s + step]
        col.add(**kw)
    return col


def chroma_top(col, q, k, where=None):
    r = col.query(query_embeddings=[q.tolist()], n_results=k, where=where)
    return [int(x) for x in r["ids"][0]]


def recall(found, truth):
    return len(set(found) & set(truth)) / len(truth)


def timed(fn, *a, **kw):
    t = time.perf_counter()
    out = fn(*a, **kw)
    return out, time.perf_counter() - t


def part1(name):
    figs = load_figures()
    by_id = {f["id"]: f for f in figs}
    ids, M = build("sroberta")
    M = normalize(M)
    i = next(n for n, fid in enumerate(ids) if by_id[fid]["name"] == name)
    q = M[i]
    nm = lambda j: by_id[ids[j]]["name"]

    truth = [j for j in numpy_top(M, q, K + 1) if j != i][:K]
    res = {
        "numpy": truth,
        "faiss Flat": [j for j in faiss_top(faiss_flat(M), q, K + 1) if j != i][:K],
        "faiss HNSW": [j for j in faiss_top(faiss_hnsw(M), q, K + 1) if j != i][:K],
        "faiss IVF": [j for j in faiss_top(faiss_ivf(M, nprobe=2), q, K + 1) if j != i][:K],
    }
    metas = [{"era": by_id[f]["era"], "state": by_id[f]["state"]} for f in ids]
    col = chroma_collection(M, metas)
    res["Chroma"] = [j for j in chroma_top(col, q, K + 1) if j != i][:K]

    print(f"== 1부: {name} 상위 {K}명 (sroberta, 119명) ==")
    for k, v in res.items():
        print(f"{k:11s} recall {recall(v, truth):.1f} | " + ", ".join(nm(j) for j in v))

    era = by_id[ids[i]]["era"]
    f = [j for j in chroma_top(col, q, K + 1, where={"era": era}) if j != i][:K]
    print(f"Chroma 조건 검색(era={era}만): " + ", ".join(nm(j) for j in f))


def part2(n):
    rng = np.random.default_rng(0)
    d = 768
    # 완전 무작위면 '가까운 것'이 의미 없으므로 덩어리(주제) 200개 주변에 흩뿌린다
    centers = normalize(rng.normal(size=(200, d)))
    M = normalize(centers[rng.integers(0, 200, n)] + 0.08 * rng.normal(size=(n, d)))
    Q = M[rng.choice(n, 50, replace=False)]
    truths = [numpy_top(M, q, K) for q in Q]

    print(f"\n== 2부: 가짜 벡터 {n:,}개 × {d}차원, 질문 50개 ==")
    print(f"{'방법':12s} {'만들기(초)':>10s} {'질문당(ms)':>10s} {'recall@10':>10s}")
    _, t = timed(lambda: [numpy_top(M, q, K) for q in Q])
    print(f"{'numpy':12s} {0:10.2f} {t / len(Q) * 1000:10.2f} {1.0:10.3f}")

    builders = [("faiss Flat", faiss_flat), ("faiss HNSW", faiss_hnsw), ("faiss IVF", faiss_ivf)]
    for label, b in builders:
        idx, tb = timed(b, M)
        found, tq = timed(lambda: [faiss_top(idx, q, K) for q in Q])
        r = np.mean([recall(f, t_) for f, t_ in zip(found, truths)])
        print(f"{label:12s} {tb:10.2f} {tq / len(Q) * 1000:10.2f} {r:10.3f}")

    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:   # Windows에선 Chroma가 파일을 붙잡고 있어 삭제 실패를 무시
        col, tb = timed(chroma_collection, M, None, tmp)   # 디스크에 저장하는 방식
        found, tq = timed(lambda: [chroma_top(col, q, K) for q in Q])
        r = np.mean([recall(f, t_) for f, t_ in zip(found, truths)])
        print(f"{'Chroma':12s} {tb:10.2f} {tq / len(Q) * 1000:10.2f} {r:10.3f}")
        del col


if __name__ == "__main__":
    name = sys.argv[1] if len(sys.argv) > 1 else "세종대왕"
    n = int(sys.argv[2]) if len(sys.argv) > 2 else 100000
    part1(name)
    part2(n)
