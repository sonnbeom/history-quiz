# 진행 상황 — 한국사 인물 맞히기 퀴즈 콘텐츠

새 세션에서는 이 파일만 읽고 이어서 진행한다. 이번 범위는 **콘텐츠만** (개발은 나중에 따로).

## 작업 규칙 (사용자 지시)
- 한 번에 한 단계만. 단계가 끝나면 5줄 이내로 보고(한 일 / 바뀐 파일 / 확인 방법 / 다음 단계 / 문제·결정 필요)하고 멈춘다. 사용자 승인 전에는 다음 단계로 가지 않는다.
- 단계마다 이 파일을 갱신하고 git 커밋한다.
- 범위 밖 작업은 하지 않고 보고에 제안으로만 적는다.
- 속성 값은 content/schema.md 목록 안에서만. 목록 변경은 보고에 제안 → 승인 후 반영.
- **앱 구성에 중요한 의사결정은 정할 때마다 md에 기록한다**(2026-12-29, 사소한 것은 제외). 무엇을·왜·버린 대안·한계를 적는다. ml은 `docs/ml_roadmap.md` "결정 기록"(실험 표는 별도 문서), 앱·서비스·배포는 `docs/app_design.md`.

## 에이전트 (.claude/agents/)
| 에이전트 | 산출물 | 비고 |
|---|---|---|
| exam-researcher | content/research/exam_figures.md | WebSearch, WebFetch |
| figure-db-builder | content/schema.md, content/figures.json | model: sonnet |
| hint-writer | content/hints.json | 힌트 5개, 1번 가장 어려움 |
| fact-checker | content/review.md | WebSearch, WebFetch, 독립 검수, 파일 수정 안 함 |

참고: 에이전트 파일은 만든 세션에서는 바로 로드되지 않는다. 그 세션에서는 general-purpose 에이전트에게 해당 정의 파일을 읽고 따르게 해서 실행했다. 새 세션에서는 이름으로 바로 호출하면 된다.

## 단계
- [x] 1. exam-researcher → exam_figures.md (2026-11-26 완료, 사용자 승인 대기)
- [x] 2. figure-db-builder → schema.md (2026-11-26)
- [x] 3. 샘플 10명: figure-db-builder → hint-writer → fact-checker 반복 (2026-11-26 완료, 4차 검수 통과)
- [x] 4. 나머지 인물 힌트·검수 — 전 묶음 완료(119명 검수 통과, 2026-11-28)
- [x] 5. 최종 정리: 전체 인물 수, 시대별 분포, 자주 나온 검수 문제, 사용자가 직접 확인할 출처 이용 조건 — docs/final_summary.md (2026-11-28)

## 다음 할 일 (2026-12-30, 새 세션은 이것부터)
**유명 인물 40명 사실 검수.** 사용자가 clear한 뒤 새 세션에서 하기로 했다. 사용자가 "검수 시작"이라고 하면 fact-checker 4개에 10명씩 맡긴다.
- 데이터는 `node tools/extract.js id... --hints --conf`로 뽑아 프롬프트에 넣어 준다. 볼 것: 속성(나라·신분·활동 연도·사건 등), 힌트 5개의 사실 여부, 힌트가 다른 인물에게도 들어맞는지. 에이전트는 인물 데이터를 고치지 않는다.
- 넷이 `content/review.md`에 동시에 쓰면 서로 덮어쓰니, 결과를 `content/review_famous_1.md`~`_4.md`에 따로 쓰게 하고 나중에 합친다.
- 1묶음: dan-gun jumong on-jo bak-hyeok-geo-se geunchogo sosurim beopheung eulji-mun-deok yeon-gae-so-mun gye-baek
- 2묶음: uija seondeok gim-yu-sin won-hyo ui-sang seo-hui gang-gam-chan mun-ik-jeom jeong-mong-ju jang-yeong-sil
- 3묶음: sin-sa-im-dang yi-hwang yi-i yi-sun-sin ryu-seong-ryong gwak-jae-u heo-jun heo-gyun jeong-yak-yong bak-ji-won
- 4묶음: gim-hong-do sin-yun-bok gim-jeong-ho myeongseong yu-gwan-sun yun-bong-gil yi-bong-chang hong-beom-do gim-jwa-jin sin-chae-ho
- 특히 볼 곳: 신윤복 활동 시기(어림), 문익점 끝 연도 1389, 신사임당 시작 연도 1522(어림), 선덕여왕 사건에 넣은 첨성대(백과사전 선덕여왕 항목에는 없음).
- 검수 뒤: 고친 것이 있으면 점수표를 다시 계산한다(`ml/embeddings/`의 옛 `sroberta.npy`를 먼저 옮긴 뒤 `ml/combine.py`). 테스트하고 배포한다.
- **아직 사용자 승인 전:** 검수를 통과한 40명을 1월 출제 일정(D1)에 섞는 것. Claude는 추천했다. 안 섞으면 2027-04-27 뒤에야 나온다. 정답 순서는 채팅에 쓰거나 커밋하지 않는다.

## 현재 상태 (새 세션은 여기부터) — 2026-12-29
- 콘텐츠: 처음 119명(힌트 595개)은 검수 통과(`docs/final_summary.md`).
- **유명 인물 40명 추가(2026-12-30 사용자 승인), 모두 159명·힌트 795개.** 기출 2회 미만이지만 널리 알려진 인물이다(이순신, 김유신, 강감찬, 유관순 등). 근거는 한국민족문화대백과사전 인물 항목이고, Claude가 쓰면서 항목 본문과 대조했다. fact-checker 독립 검수는 아직 안 했다. 점수표도 159명으로 다시 계산해 배포했다. 지금은 답으로 낼 수만 있고 **출제 일정(D1)에는 아직 넣지 않았다**(그림이 들어온 뒤 넣는다). 신윤복은 작품 연도가 전하지 않아 활동 시기를 아버지의 화원 봉직기로 어림했다.
- 인물 도트 이미지: 1차 35명 + 2차 8명 + 의천, 그때까지 44명 완료(`assets/portraits/`). 진행표·규칙은 `img-prompt/README.md`.
- **ml 완료(2026-12-29)**: 최종 점수표 `ml/scores.json`. 서비스 시퀀스 결정 완료(2026-12-29, `docs/service_sequence.md`). 수집 데이터·화면(UI 시안) 확정(2026-12-29, `docs/screen_data.md`). 서비스 이름은 **뉘시오**.
- **앱 1차 구현 완료(2026-12-29, 로컬에서만 확인)**: `api/`(Hono·D1, 테스트 9개), `web/`(React). 실행 방법은 `docs/app_design.md` "기술 스택".
- **배포함(2026-12-29)**: https://nwisio.pages.dev . (처음 올린 https://nwisio.nwisio.workers.dev 는 이름이 두 번 들어가 옮겼고, 2026-12-29 사용자 승인으로 삭제함.) **2026-12-30 공개**(사용자 결정으로 일정을 이틀 앞당김). 문제는 2027-04-27까지 있다. D1 `nwisio`에 정답 119일치(~2027-04-29), 순서 사본은 사용자 PC `private/daily_puzzle.sql`. 2027-04-29 전에 이어 넣어야 한다.
- **도메인 연결(2026-12-30):** https://nwisio.com . 가비아에서 사고(만료 2027-12-30, 그 전에 연장) 네임서버는 Cloudflare, Pages 프로젝트 `nwisio`의 사용자 지정 도메인으로 이었다. 옛 주소 nwisio.pages.dev도 열리지만 쿠키가 달라 기록은 따로다. `www`는 아직 없다.
- **다시 배포하는 법**: 맨 위 폴더에서 `npm run deploy`.
- **도트 이미지**: 총 131명(2026-12-30). 1순위 18명, 2순위 29명, 유명 인물 40명 완료. 남은 28명(모두 3순위)은 `img-prompt/todo.md`. 이미지 작업 중지 결정은 풀렸다.
- **2순위까지 이미지 완료(2026-12-29).** 3순위 28명을 더 만들지는 사용자가 정한다(안 만들면 갓 쓴 그림자로 나옴).
- **화면 말투를 사극풍으로 바꾸고 소문내기 버튼·링크 미리보기 추가(2026-12-29).** 기준은 `docs/screen_data.md` "말투".
- **관리자 페이지(2026-12-30):** `/admin`. 열쇠는 `private/admin_key.txt`와 Pages 비밀값 `ADMIN_KEY`(로컬은 `api/.dev.vars`). 이름을 낸 사람만 센다. 오늘 정답과 다가올 인물도 모두 보인다(사용자 결정). 코드는 `api/src/admin.ts`, `web/src/Admin.tsx`.
- **하루 다섯 번으로 제한(2026-12-30 사용자 결정):** 다섯 번 안에 못 맞히면 바로 정답이 나온다. 정답 공개 버튼과 `/api/reveal`은 없앴다. 결과 값 이름은 `gave_up` 그대로다. 예전 문서의 "5번 뒤 계속 도전"은 이 결정으로 바뀌었다.
- **검색 등록 준비(2026-12-30):** `robots.txt`, `sitemap.xml`, 대표 주소, 화면이 뜨기 전 소개 글을 넣었다. 네이버·구글 소유 확인 코드는 사용자가 받아 오면 `web/index.html`에 넣는다.
- 구현은 Claude가 다 한다. 이력서에 쓸 만한 비중 있는 문제만 먼저 사용자와 토의한다. 구현 전에 정할 것은 모두 정했다(React, `workers.dev`로 시작, 정답 순서는 사용자 PC. `docs/app_design.md`).
- 앱 개발(ml만 코드 있음). 구조·스택·순서는 `docs/app_design.md`(2026-12-02 결정). 순서: ml(유사도, 사용자와 함께 설계) → 서비스 시퀀스 → 데이터·화면 → 프론트·백 구현. 지킬 점은 `docs/final_summary.md` 5·6절. ml 단계표는 `docs/ml_roadmap.md`(체크박스로 진행 표시). ml 기록은 `docs/ml_roadmap.md` "현재 위치".
- 지난 단계별 기록·TODO는 `docs/progress_archive.md`(Grep으로만 찾기).
- 환경: node는 PATH에 있음(2026-12-01 확인).

## 결정된 사항
- 2026-11-26: 사용자가 단계별 승인 없이 끝까지 진행하라고 지시했다("승인 없이 계속, 모두 허용"). 단계마다 progress 기록과 커밋은 계속한다. schema 변경 제안은 오케스트레이터가 판단해 반영하고 여기에 기록한다.
- 대상: 수능 기준 학생. 목표 인물 100~150명. 인물당 힌트 5개.
- 조사 기간: 기본 3년(수능 2025~2027학년도 본시험, 한능검 심화 2024~2026 시행), 인물 100명 미만이면 5년. 6·9월 모의평가 제외.

