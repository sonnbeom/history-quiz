// 프론트도 이 파일의 타입을 가져다 쓴다.
/** gave_up은 다섯 번 안에 못 맞혔거나 포기한 것 */
export type Status = 'playing' | 'solved' | 'gave_up'

/** 카카오톡 안의 창인지, 그 밖의 브라우저인지 */
export type Via = 'kakao' | 'browser'

export interface Scored {
  figure_id: string
  score: number
  /** 정답을 뺀 나머지 인물 중 순위. 정답이면 null */
  rank: number | null
}

export interface Attempt extends Scored {
  no: number
}

export interface Answer {
  id: string
  name: string
  aliases: string[]
  state: string
  era: string
  active_period: { start: number | null; end: number | null; approx?: boolean }
  achievements: string[]
  sources: { title: string; url: string }[]
}

export interface GameState {
  date: string
  /** 그날 몇째 인물인지. 1이 오늘의 인물 */
  round: number
  /** 그날 이 차례까지 알아본 인물 수 */
  solved: number
  /** 이 차례까지 내리 알아본 수. 못 맞히거나 포기하면 0 */
  streak: number
  status: Status
  attempts: Attempt[]
  /** 열린 힌트의 문장만. 출처 제목에는 정답 이름이 있어서 절대 넣지 않는다 */
  hints: string[]
  /** 끝난 문제에만 있다 */
  answer?: Answer
}

/** 그날 round번째 인물의 현황 */
export interface AdminRound {
  round: number
  name: string
  players: number
  solved: number
  /** 못 맞혔거나 포기한 사람 */
  gave_up: number
  /** 맞힌 사람의 평균 시도. 맞힌 사람이 없으면 null */
  average: number | null
}

export interface AdminDay {
  date: string
  name: string
  /** 놀이 화면을 연 사람(푼 사람 포함). 기록하기 전 날짜는 null */
  visitors: number | null
  players: number
  guesses: number
  /** 들어온 사람 중 카카오톡 안에서 연 사람, 그 밖의 브라우저로 연 사람. 나머지는 모름(기록 전) */
  kakao: number
  browser: number
  /** 첫 인물을 못 맞혔거나 포기한 사람 */
  gave_up: number
  /** 한 사람이 그날 맞힌 인물 수 중 가장 많은 것 */
  best: number
  /** 첫 인물을 몇 번 만에 맞혔는지와 그 사람 수 */
  solved: { tries: number; people: number }[]
  /** 그날 나온 인물 모두. 차례 순서 */
  rounds: AdminRound[]
}

export interface AdminStats {
  today: string
  last_puzzle: string | null
  /** 놀이 화면을 연 사람. 2026-12-31 전은 푼 사람만 들어 있다 */
  visitors: number
  players: number
  kakao: number
  browser: number
  /** 지금 이 브라우저를 현황에서 뺐는지 */
  me_excluded: boolean
  /** 이틀 이상 푼 사람 */
  returned: number
  days: AdminDay[]
  /** 내일부터의 문제 */
  upcoming: { date: string; name: string }[]
}

export interface Message {
  id: number
  nickname: string
  body: string
  date: string
}

export interface MessagePage {
  messages: Message[]
  page: number
  pages: number
}

export interface AdminMessage extends Message {
  is_public: boolean
  /** 관리자가 가려서 남에게 보이지 않는 글 */
  hidden: boolean
}
