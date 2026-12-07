# tfidf.py — 2단계: 글(업적 + 힌트 2~5단계)의 명사로 두 인물의 글 유사도를 계산한다(기본 BM25, 비교용 TF-IDF).
# TF = 그 사람 글에 몇 번 나왔나, IDF = 흔한 단어일수록 작게(log(전체 인원 ÷ 나오는 사람 수)).
# 사용법: python tfidf.py [인물 이름 ...]
import math
import sys
from collections import Counter
from load_data import load_figures
from text_tokens import load_tokens


def compute_idf(tokens_by_id):
    """단어마다 IDF = log(전체 인원 ÷ 그 단어가 나오는 사람 수). 예: 1명 4.78, 39명 1.12, 119명 0."""
    n = len(tokens_by_id)                                           # 전체 인원(119)
    df = Counter(w for ws in tokens_by_id.values() for w in set(ws))  # set: 한 사람이 여러 번 써도 1명으로 셈
    return {w: math.log(n / c) for w, c in df.items()}


def tfidf_vector(tokens, idf):
    """한 사람의 {단어: TF × IDF}. 예: 세종의 '시행' = 2회 × 2.58 = 5.16."""
    tf = Counter(tokens)                       # 단어 → 나온 횟수
    return {w: c * idf[w] for w, c in tf.items()}


BM25_K1 = 1.2   # 반복을 얼마나 덜 칠지. 작을수록 두 번째 언급부터 점수가 빨리 멈춘다(표준값)
BM25_B = 0.75   # 글 길이 보정 정도. 코사인이 크기로 나누므로 효과는 거의 없음(0과 비교해 상위5 차이 0.01명), 표준값 유지


def bm25_vector(tokens, idf, avg_len, k1=BM25_K1, b=BM25_B):
    """한 사람의 {단어: BM25 점수}. TF 대신 '포화된 TF'를 쓴다: 1번 1.00, 2번 1.38, 3번 1.57, 6번 1.83.
    (2026-12-07) 두 번 나온 단어는 대개 업적·힌트에 같은 사실을 또 쓴 중복이라, 반복을 덜 치는 BM25를 고름."""
    tf = Counter(tokens)
    length_ratio = len(tokens) / avg_len                 # 이 사람 글 길이 ÷ 평균 길이(평균이면 1)
    return {w: idf[w] * c * (k1 + 1) / (c + k1 * (1 - b + b * length_ratio))
            for w, c in tf.items()}


def cosine_vec(a, b):
    """코사인 = Σ(겹친 단어의 A 점수 × B 점수) / (A 크기 × B 크기). 크기 = √(점수 제곱의 합).
    1단계 집합 코사인과 같은 원리인데, 겹친 단어마다 1점 대신 두 사람의 점수를 곱해 더한다."""
    dot = sum(v * b[w] for w, v in a.items() if w in b)     # 겹친 단어만 곱해서 더함
    size_a = math.sqrt(sum(v * v for v in a.values()))
    size_b = math.sqrt(sum(v * v for v in b.values()))
    if size_a == 0 or size_b == 0:                          # 글이 비거나 모든 단어 IDF가 0이면 막는다
        return 0.0
    return dot / (size_a * size_b)


def build(method="bm25"):
    """{인물 id: 벡터}. 기본은 BM25, 비교용으로 method="tfidf"도 된다. 다른 코드가 가져다 쓴다."""
    toks = load_tokens()
    idf = compute_idf(toks)
    if method == "tfidf":
        return {i: tfidf_vector(ws, idf) for i, ws in toks.items()}
    avg_len = sum(len(ws) for ws in toks.values()) / len(toks)   # 평균 명사 수(45.3)
    return {i: bm25_vector(ws, idf, avg_len) for i, ws in toks.items()}


if __name__ == "__main__":
    figs = load_figures()
    by_name = {f["name"]: f for f in figs}
    vecs = build()
    for name in sys.argv[1:] or ["세종대왕"]:
        t = by_name[name]
        scored = sorted(((cosine_vec(vecs[t["id"]], vecs[o["id"]]), o["name"]) for o in figs if o is not t),
                        reverse=True)[:5]
        print(f"{name} 상위 5명:", ", ".join(f"{n}({s:.3f})" for s, n in scored))
