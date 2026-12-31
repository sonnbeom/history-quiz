-- 화면을 열 때 어디서 왔는지(kind가 open인 줄만). 사이트 이름만 적고 전체 주소는 적지 않는다.
ALTER TABLE events ADD COLUMN source TEXT;
