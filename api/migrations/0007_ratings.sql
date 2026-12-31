-- 끝난 인물이 어땠는지 한 번 눌러 답한 것. 다시 누르면 바뀐다.
CREATE TABLE ratings (
  player_id  TEXT NOT NULL,          -- 익명 쿠키의 무작위 id
  date       TEXT NOT NULL,
  round      INTEGER NOT NULL,
  level      TEXT NOT NULL CHECK (level IN ('easy', 'fit', 'hard')),  -- 쉬웠소, 알맞소, 어려웠소
  created_at TEXT NOT NULL,          -- UTC
  PRIMARY KEY (player_id, date, round)
) WITHOUT ROWID;
