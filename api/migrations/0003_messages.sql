CREATE TABLE messages (              -- 만든 이에게 한마디
  id         INTEGER PRIMARY KEY AUTOINCREMENT,
  player_id  TEXT NOT NULL,          -- 익명 쿠키의 무작위 id. IP는 저장하지 않는다
  nickname   TEXT NOT NULL,
  body       TEXT NOT NULL,
  is_public  INTEGER NOT NULL CHECK (is_public IN (0, 1)),
  hidden     INTEGER NOT NULL DEFAULT 0 CHECK (hidden IN (0, 1)),  -- 관리자가 가린 글
  date       TEXT NOT NULL,          -- 쓴 날(한국 시간)
  show_from  TEXT NOT NULL,          -- 이날부터 남에게 보인다
  created_at TEXT NOT NULL           -- UTC
);
CREATE INDEX messages_date ON messages (date);
