# lsa.py — 3단계: LSA. BM25 점수표(사람 × 단어)를 SVD로 '주제 축 k개'로 줄인 뒤 코사인으로 비교한다.
# 노리는 것: 글자는 달라도 같은 이웃 단어와 함께 나오는 단어(예: 왕·국왕)를 같은 주제 축에 모은다.
# 사용법: python lsa.py [k] [인물 이름 ...]   예: python lsa.py 25 세종대왕
import sys
import numpy as np
from load_data import load_figures
from tfidf import build


def build_matrix(vecs):
    """{인물 id: {단어: BM25 점수}} → (인물 id 목록, 단어 목록, 표 X).
    X[i, j] = i번째 사람 글에서 j번째 단어의 BM25 점수. 안 나온 단어는 0. 크기 119 × 단어 수."""
    ids = list(vecs)
    words = sorted({w for v in vecs.values() for w in v})
    col = {w: j for j, w in enumerate(words)}          # 단어 → 열 번호
    X = np.zeros((len(ids), len(words)))
    for i, fid in enumerate(ids):
        for w, s in vecs[fid].items():
            X[i, col[w]] = s
    return ids, words, X


def lsa(X, k):
    """BM25 점수표 X(사람 × 단어)를 주제 k개로 줄여 (사람 위치, 단어 위치)를 돌려준다."""
    # SVD: 큰 주제부터 차례로 찾는다(곱하고 더하기 반복 → 빼기 → 다음 주제, 노트 3절).
    #   U: 사람별 주제 숫자, S: 주제 크기(큰 순), Vt: 단어별 주제 숫자
    U, S, Vt = np.linalg.svd(X, full_matrices=False)
    people = U[:, :k] * S[:k]      # 사람 위치 (사람 수 × k)
    words = Vt[:k].T * S[:k]       # 단어 위치 (단어 수 × k)
    return people, words


def cosine_rows(M):
    """M의 모든 행끼리 코사인을 한 번에 계산한 표(행 수 × 행 수)."""
    norms = np.linalg.norm(M, axis=1, keepdims=True)
    norms[norms == 0] = 1                               # 0으로 나누기 방지
    U = M / norms
    return U @ U.T


if __name__ == "__main__":
    k = int(sys.argv[1]) if len(sys.argv) > 1 else 25
    names = sys.argv[2:] or ["세종대왕"]
    figs = load_figures()
    name_of = {f["id"]: f["name"] for f in figs}
    ids, words, X = build_matrix(build())
    people, word_vecs = lsa(X, k)
    print(f"표 크기: 사람 {X.shape[0]} × 단어 {X.shape[1]} → 주제 축 {k}개")

    sim = cosine_rows(people)
    for name in names:
        i = next(n for n, fid in enumerate(ids) if name_of[fid] == name)
        order = np.argsort(-sim[i])
        top = [(name_of[ids[j]], sim[i, j]) for j in order if j != i][:5]
        print(f"{name} 상위 5명:", ", ".join(f"{n}({s:.3f})" for n, s in top))

    # 동의어 점검: 단어 두 개가 '어떤 사람들 글에 나오나'로 얼마나 닮았나. 원래 표(열끼리) vs LSA 후.
    before = cosine_rows(X.T)
    after = cosine_rows(word_vecs)
    wi = {w: j for j, w in enumerate(words)}
    for a, b in [("왕", "국왕"), ("왜군", "왜구"), ("불교", "승려")]:
        if a in wi and b in wi:
            print(f"단어 {a}–{b}: 원래 {before[wi[a], wi[b]]:.3f} → LSA {after[wi[a], wi[b]]:.3f}")
