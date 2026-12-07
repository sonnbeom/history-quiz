# text_tokens.py — 인물마다 글(업적 + 힌트 2~5단계)을 모아 명사만 뽑는다. 2단계 TF-IDF의 재료.
# 결정(2026-12-07): 명사만 남긴다(일반명사 NNG, 고유명사 NNP). 숫자는 연도라 Gower가 이미 세므로 뺀다.
# 사용법: python text_tokens.py [인물 이름 ...]
import json
import sys
from collections import Counter
from pathlib import Path
from kiwipiepy import Kiwi
from load_data import load_figures

HINTS_PATH = Path(__file__).resolve().parent.parent / "content" / "hints.json"
KEEP_TAGS = {"NNG", "NNP"}  # 남길 조각 종류: 일반명사, 고유명사
_kiwi = Kiwi()              # 분석기는 만들 때 느리니 한 번만 만든다


def figure_text(fig, hints):
    """한 사람의 글 = 업적 문장들 + 힌트 2~5단계. 힌트 1단계는 속성을 문장으로 옮긴 것이라 뺀다."""
    parts = list(fig["achievements"])
    parts += [h["text"] for h in hints.get(fig["id"], []) if h["level"] >= 2]
    return " ".join(parts)


def phrase_names(figs):
    """통째로 한 단어로 칠 이름 목록(2026-12-07 결정: 이름으로 묶기).
    관련 사건(related_events) 이름 중 분석기가 2개 이상 명사로 쪼개는 것만 고른다. 예: '4군 6진' → 군·진.
    긴 이름부터 찾게 정렬한다('동학 농민 운동' 안의 짧은 이름이 먼저 잡히지 않도록)."""
    names = {e for f in figs for e in f["related_events"]}
    split = [e for e in names if sum(t.tag in KEEP_TAGS for t in _kiwi.tokenize(e)) >= 2]
    return sorted(split, key=len, reverse=True)


def nouns(text, phrases=()):
    """문장을 쪼개 명사 조각만 돌려준다. 같은 명사가 두 번 나오면 두 번 들어간다(TF가 셀 몫).
    phrases에 있는 이름은 글에서 먼저 찾아 통째로 넣고, 그 자리는 지워서 다시 쪼개지지 않게 한다."""
    found = []
    for name in phrases:
        found += [name] * text.count(name)   # 나온 횟수만큼 넣는다
        text = text.replace(name, "그것")    # 찾은 자리는 대명사로 바꾼다(빈칸이면 뒤 조사 '을'이 명사로 잘못 잡힘). 대명사는 명사 목록에서 빠진다
    return found + [t.form for t in _kiwi.tokenize(text) if t.tag in KEEP_TAGS]


def load_tokens():
    """{인물 id: 명사 리스트}. 다른 2단계 코드가 가져다 쓴다."""
    with open(HINTS_PATH, encoding="utf-8") as f:
        hints = json.load(f)
    figs = load_figures()
    phrases = phrase_names(figs)
    return {fig["id"]: nouns(figure_text(fig, hints), phrases) for fig in figs}


if __name__ == "__main__":
    figs = {f["id"]: f for f in load_figures()}
    toks = load_tokens()
    df = Counter(w for ws in toks.values() for w in set(ws))  # 단어마다 '몇 명의 글에 나오나'
    lens = [len(ws) for ws in toks.values()]
    print(f"1인당 명사 수: 평균 {sum(lens)/len(lens):.1f}, 최소 {min(lens)}, 최대 {max(lens)}")
    print(f"단어 종류: {len(df)}개, 이 중 1명에게만 나오는 단어: {sum(1 for c in df.values() if c == 1)}개")
    print("가장 흔한 단어(몇 명):", ", ".join(f"{w}({c})" for w, c in df.most_common(25)))
    for name in sys.argv[1:] or ["세종대왕"]:
        fid = next(i for i, f in figs.items() if f["name"] == name)
        print(f"\n== {name}: ", ", ".join(f"{w}({df[w]})" for w in toks[fid]))
