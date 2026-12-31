-- 이름을 대거나 포기한 브라우저만 들어온다. 구경만 하면 쓰지 않는다.
-- 이 표가 생기기 전에 놀던 사람은 줄이 없거나 via가 비어 있다(모름).
CREATE TABLE players (
  player_id TEXT PRIMARY KEY,        -- 익명 쿠키의 무작위 id
  via       TEXT CHECK (via IN ('kakao', 'browser')),  -- 카카오톡 안의 창인지, 그 밖의 브라우저인지
  excluded  INTEGER NOT NULL DEFAULT 0 CHECK (excluded IN (0, 1))  -- 1이면 관리자 현황에서 뺀다
) WITHOUT ROWID;
