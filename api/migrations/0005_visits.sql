-- 놀이 화면을 연 브라우저. 이름을 안 대도 하루 한 줄 적는다(2026-12-31부터).
-- 이때부터 players에도 구경만 한 브라우저가 들어온다.
CREATE TABLE visits (
  date      TEXT NOT NULL,           -- 한국 시간 'YYYY-MM-DD'
  player_id TEXT NOT NULL,           -- 익명 쿠키의 무작위 id
  PRIMARY KEY (date, player_id)
) WITHOUT ROWID;
