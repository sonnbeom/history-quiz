# 화면·수집 데이터 (2026-12-29 확정)

흐름과 API는 `docs/service_sequence.md`를 따른다.

## 0. UI 방향 (2026-12-29 사용자)
- 꼬맨틀류(`ref-image/ref-screen/`) 구조를 참고하고, 만들어 둔 도트 이미지를 쓴다. 전체는 옛풍.
- 시안: `design/mockup.template.html`, 만들기 `node tools/build_mockup.js 출력.html`. **2026-12-29 확정.** 앱은 이 시안대로 만든다. 링크: https://claude.ai/artifact/47YU4G1jHaWSNwGVX96w36 (사용자 계정에서만 열림)
- 결과는 글 복사가 아니라 **정답 카드 이미지 저장**(도트 이미지·이름·몇 번째에 맞혔는지·최고 순위·업적). "정답 숨기기"(기본 켜짐)를 켜면 그림자와 "???"로 저장한다.
- 서비스 이름은 **뉘시오**.
- 규칙은 화면 가운데 뜨는 창으로 보여 준다.
- 남은 도트 이미지 75명은 TODO: `img-prompt/todo.md`. 그 전에는 갓 쓴 그림자를 쓴다.
- 예상 이용자는 100명 정도라 무료 한도는 걱정하지 않는다.

## 1. 화면
페이지는 하나. 상태에 따라 가운데 영역만 바뀐다. 휴대폰 세로 화면을 기준으로 한 줄로 쌓는다.

위에서부터: 머리글(뉘시오·날짜·규칙) → 도트 일월오봉도와 인물 그림자·말풍선 → 이름 입력 → 힌트 → 낸 이름 표 → 하단 문구. 넓은 화면에서는 힌트가 오른쪽 칸으로 간다.

- **낸 이름 표:** 번호·도트 이미지·이름·유사도(소수 첫째 자리)·순위. 방금 낸 이름은 맨 위에 고정하고 나머지는 점수 높은 순.
- **순위 색과 말풍선:** 10위 안 빨강 "거의 다 왔소!", 30위 안 노랑 "제법 가깝소.", 그 밖은 파랑 "한참 멀었소."
- **정답 공개:** 5번 틀린 뒤 버튼이 나오고, 누르면 한 번 더 확인한다.
- **끝난 뒤:** 전체 순위 보기, 이미지 저장.

| 상태 | 보이는 것 |
|---|---|
| 푸는 중 | 힌트, 입력창, 시도 목록. 5번 틀리면 정답 공개 버튼 |
| 맞힘 | 입력창 자리에 정답 영역. 그림자가 도트 인물로 바뀐다 |
| 포기 | 맞힘과 같고, 말풍선만 "나는 ○○라오." |
| 오류 | 짧은 안내와 다시 시도 버튼. 입력한 이름은 지우지 않는다 |

**정답 영역:** 이름·별칭, 도트 이미지(없으면 갓 쓴 그림자), 시대·나라·활동 시기, 업적, 힌트 5개, 출처 링크, "다음 문제까지 남은 시간".
- 활동 시기: 음수는 "기원전 N년", 시작이 null이면 "?~끝 연도", `approx`면 "무렵"을 붙인다.
- 출제 횟수는 숫자 대신 "자주 출제" 같은 표현만 쓴다.

**하단 문구(필수):**
- "한국교육과정평가원·국사편찬위원회와 관계없는 개인 서비스입니다."
- "인물 정보 출처: 한국민족문화대백과사전 등(정답 화면에 링크)."

**입력:** 자동완성에서 고른 인물만 제출한다. 이미 낸 인물은 목록에서 흐리게 하고 못 고르게 한다.

- 정답은 도트 이미지가 있는 44명부터 낸다. 그 안에서 섞는다.

## 2. 수집 데이터 (D1)
```sql
CREATE TABLE daily_puzzle (
  date      TEXT PRIMARY KEY,        -- 한국 시간 'YYYY-MM-DD'
  figure_id TEXT NOT NULL
) WITHOUT ROWID;

CREATE TABLE attempts (
  player_id  TEXT NOT NULL,          -- 익명 쿠키의 무작위 id
  date       TEXT NOT NULL,
  attempt_no INTEGER NOT NULL CHECK (attempt_no >= 1),
  figure_id  TEXT NOT NULL,
  created_at TEXT NOT NULL,          -- UTC
  PRIMARY KEY (player_id, date, attempt_no),
  UNIQUE (player_id, date, figure_id)
) WITHOUT ROWID;

CREATE TABLE results (               -- 끝난 문제만. 줄이 없으면 푸는 중
  player_id     TEXT NOT NULL,
  date          TEXT NOT NULL,
  status        TEXT NOT NULL CHECK (status IN ('solved', 'gave_up')),
  attempt_count INTEGER NOT NULL,
  finished_at   TEXT NOT NULL,       -- UTC
  PRIMARY KEY (player_id, date)
) WITHOUT ROWID;
```
- 점수와 순위는 저장하지 않는다. 정답과 낸 인물을 알면 점수표에서 바로 나온다.
- 정답 시도와 결과는 한 번에(D1 batch) 저장해서 하나만 남는 일이 없게 한다.
- 인물 정보·힌트·점수표는 DB에 넣지 않고 Workers에 파일로 넣는다.

**이 데이터로 알 수 있는 것:** 날짜별 참여자 수, 정답률, 평균 시도 횟수(문제 난이도), 정답마다 자주 나온 오답(헷갈리는 인물), 나중의 랭킹.

**모으지 않는 것:** IP, 기기 정보, 이메일, 이름, 목록에 없는 입력 글자.

## 3. 나중에
닉네임·소셜 로그인, 랭킹, 지난 문제 보기, 통계 화면, 사이드바 광고.

**TODO:** 국악 등 옛풍 BGM. 처음에는 꺼 두고 버튼으로 켠다. 광고를 붙일 수 있으니 상업적 이용이 되는 음원만 쓴다.
