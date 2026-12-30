# 앱 설계 결정 (2026-12-02)

## 게임 규칙
- 매일 정답 인물 1명. 사용자가 인물 이름을 입력하면 정답과의 **유사도(100점 만점)** 를 보여 준다. 정답은 100, 오답은 최대 99.
- 시도 번호(1, 2, 3 ...)와 함께 기록한다. 유사도 순위(정답을 뺀 118명 중 N위)도 보여 준다.
- **힌트(A안)**: 시작 때 힌트 1(가장 어려움) 공개, 오답마다 다음 힌트 공개(최대 5). 힌트는 인물당 5개(`content/hints.json`).
- 5번 실패 후 "정답 공개" 버튼이 나온다. 누르기 전까지 계속 도전할 수 있다(6번째부터는 새 힌트 없음).
- 출처는 정답 공개 후에만 보여 준다(출처 제목에 인물 이름이 들어 있음).
- 나중에: 사용자 랭킹(맞힌 시도 횟수 기준), 닉네임·회원가입(소셜 로그인 우선), 시도 로그.
- LLM은 쓰지 않는다. 앱 규칙은 `docs/final_summary.md` 5·6절을 따른다.

## 유사도 (ml/)
- Python으로 **오프라인**에서 계산하고, 결과(인물 수×인물 수 점수표, 2026-12-30부터 159×159)만 배포한다. 서비스는 표를 조회만 한다.
- 이유: 학습 목표(사용자가 Python으로 유사도를 직접 설계해 배우고 싶어 함) + Workers에서는 ML 라이브러리를 못 돌림.
- **최종 점수 결정(2026-12-29)**: 속성 점수 0.8 + 글 점수 0.2, 절대평가(최종 ÷ 1.08 × 99, 정답 100). 앱은 `ml/scores.json`(119×119)을 조회한다. 근거와 비율별 결과는 `docs/ml_combine_experiments.md`. 아래 후보 방법·초안 배점은 처음 구상이고, 실제 결정은 `docs/ml_roadmap.md` "결정 기록"에 있다.
- 후보 방법(쉬운 순): 멀티핫 코사인 → TF-IDF(+kiwipiepy) → 단어 임베딩 → 문장 임베딩(sentence-transformers, 로컬 무료) → 그래프(related_events, confusable_ids).
- 초안 배점(속성 기반): era 25(인접 시대 일부), state 20, roles 20(Jaccard), fields 20(Jaccard), active_period 15(300년 이상 차이면 0). 시작점일 뿐이며 **사용자와 함께 설계·튜닝**한다. 코드는 설계 합의 후에 쓴다.
- **"비슷하다"의 정의(2026-12-02 사용자 합의)**: (가) 분류(시대·국가·역할·분야)를 바탕에 깔고, (나) 내용(업적·사건 키워드)으로 정답 근처를 가려낸다. (다) `confusable_ids`는 비중 축이 아니라 따로 얹는 보너스.
  - 근거: 추측 게임이라 유사도는 정답 쪽 기울기여야 한다. 멀티핫은 거의 모든 쌍에서 0이 아닌 값을 줘서 초반 신호가 된다. TF-IDF는 희소해서 대부분 0이고 같은 사건을 공유할 때만 튀므로 바탕이 될 수 없고, 정답 근처 구분용이다.
- 임베딩은 LLM이 아니고 로컬에서 무료로 돈다. 인물 데이터가 바뀔 때만 다시 계산하면 되므로 매일 배치는 필요 없다. 매일 필요한 일(정답 선정, 통계)은 GitHub Actions cron으로 가능.

## 배포 (무료 필수)
- **2026-12-29 갱신:** Pages 없이 **Workers 하나(정적 파일 포함) + D1**을 추천안으로 둔다. 무료 한도(API 하루 10만 건, D1 쓰기 하루 10만 줄, 정적 파일 무제한)는 공식 문서로 확인함. 예상 이용자 100명이라 충분하다. 구현 시작 때 확정.
- **Cloudflare Pages + Workers + D1**. 카드 없이 무료 플랜이라 과금이 불가능하고, 한도를 넘으면 요청이 막힐 뿐이다.
- 정답은 서버(Workers)에만 둔다. 광고 수익 가능성이 있어 Vercel Hobby(비상업 약관)는 제외.
- 1단계는 DB 없이 시작해도 되지만, 회원·닉네임·로그를 넣을 예정이라 D1은 일찍 붙인다.
- 탈락한 대안: GitHub Pages(서버 없음), Firebase(함수 유료), Render 등의 Python 서버(무료는 잠듦).

- **주소(2026-12-30):** `nwisio.com`(가비아에서 구입, Pages에 연결). 처음 주소는 `nwisio.pages.dev`. 처음에는 Workers에 올렸는데 주소가 `nwisio.nwisio.workers.dev`로 이름이 두 번 들어가서 Pages로 옮겼다(`pages/`, `tools/build_pages.js`). 무료이고 DB와 API 코드는 같다. 한계: Cloudflare는 새 프로젝트에 Workers를 권하므로 도메인을 사면 Workers로 돌아가는 것도 검토한다. 도메인은 가비아 등에서 사서 붙일 수 있다.
- **정답 순서 백업(2026-12-29):** 사용자 PC의 gitignore된 파일에 둔다. 공개 저장소에는 올리지 않는다. 한계: PC가 고장 나면 백업도 사라진다.

## 기술 스택
- 프론트: TypeScript, Vite + React (2026-12-29 결정. 사용자는 TypeScript면 상관없다고 했고, 자료가 많은 React를 Claude가 골랐다. 버린 대안: Svelte).
- 백엔드: TypeScript, Cloudflare Workers + Hono, D1(SQL 직접 또는 Drizzle).
- ml: Python (로컬 오프라인).
- 폴더: `web/` `api/`(npm workspaces) `ml/` `content/`. 배포는 `pages/wrangler.jsonc`, 로컬 실행과 D1 명령은 `api/wrangler.jsonc`.
- **실행:** `npm run build` 뒤 `npm run dev:api` → http://localhost:8787. 화면을 고칠 때는 `npm run dev:web`을 같이 켠다. 검사는 `npm test`, `npm run typecheck`.
- **휴대폰 연습판:** `npm run dev:api`를 켜고 `node tools/practice.js` → 나온 와이파이 주소를 휴대폰에서 연다. http라서 공유 창과 글 복사는 안 된다.
- **로컬 DB 준비:** `npm run migrate:local -w api`, 정답은 `node tools/make_puzzles.js 시작일 private/dev_puzzle.sql` 뒤 api 폴더에서 `npx wrangler d1 execute DB --local --file ../private/dev_puzzle.sql`.
- **시도 저장(2026-12-29):** 번호 매기기와 "끝난 문제인가" 검사를 INSERT 한 문장 안에서 한다. 먼저 읽고 나중에 쓰면 두 번 눌렀을 때 번호가 겹치거나 끝난 문제에 시도가 붙을 수 있다.
- **업적의 편집 메모:** `figures.json` 업적에 섞인 "활동 시기는 …로 잡았다" 문장은 API에서 걸러 화면에 내보내지 않는다. 데이터는 그대로 둔다.

## 작업 순서 (사용자 결정)
1. **ml**: 유사도 설계·점수표 (사용자와 함께, 1·2단계 방법은 같이 설계)
2. **서비스 시퀀스 상세**: 요청·응답 흐름, 정답 판정, 일일 정답 선정 → 완료(2026-12-29), `docs/service_sequence.md`
3. **수집 데이터·화면**: 어떤 데이터를 모을지(로그 등), 어떤 화면을 보일지 → 완료(2026-12-29), `docs/screen_data.md`
4. **프론트·백 구현**
- 프로젝트의 무게는 구현보다 **힌트와 유사도 설계**에 있다. 구현은 비중을 작게 본다.
