// 프론트도 이 파일의 타입을 가져다 쓴다.
/** gave_up은 다섯 번 안에 못 맞힌 것 */
export type Status = 'playing' | 'solved' | 'gave_up'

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
  status: Status
  attempts: Attempt[]
  /** 열린 힌트의 문장만. 출처 제목에는 정답 이름이 있어서 절대 넣지 않는다 */
  hints: string[]
  /** 끝난 문제에만 있다 */
  answer?: Answer
}

export interface AdminDay {
  date: string
  name: string
  players: number
  guesses: number
  /** 첫 인물을 못 맞힌 사람 */
  gave_up: number
  /** 한 사람이 그날 이어서 맞힌 인물 수 중 가장 많은 것 */
  best: number
  /** 첫 인물을 몇 번 만에 맞혔는지와 그 사람 수 */
  solved: { tries: number; people: number }[]
}

export interface AdminStats {
  today: string
  last_puzzle: string | null
  players: number
  /** 이틀 이상 푼 사람 */
  returned: number
  days: AdminDay[]
  /** 내일부터의 문제 */
  upcoming: { date: string; name: string }[]
}
