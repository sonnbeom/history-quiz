// 프론트도 이 파일의 타입을 가져다 쓴다.
/** gave_up은 다섯 번 안에 못 맞혔거나 포기한 것 */
export type Status = 'playing' | 'solved' | 'gave_up'

/** 카카오톡 안의 창인지, 그 밖의 브라우저인지 */
export type Via = 'kakao' | 'browser'

/** 끝난 인물이 어땠는지: 쉬웠소, 알맞소, 어려웠소 */
export type Level = 'easy' | 'fit' | 'hard'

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
  /** 끝난 문제에만 있다. 아직 답하지 않았으면 null */
  rating?: Level | null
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
  /** 그날 처음 온 사람, 그중 다음 날 다시 온 사람, 7일 안에 다시 온 사람. 아직 다음 날이 안 됐으면 null */
  fresh: number
  next_day: number | null
  in_week: number | null
  /** 그날 첫 행동과 마지막 행동 시각(UTC). 없으면 null */
  first_at: string | null
  last_at: string | null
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

/** 화면에서 보내는 행동. save는 그림 저장, source는 출처 링크 */
export type EventKind = 'open' | 'next' | 'share' | 'save' | 'ranking' | 'source' | 'notes' | 'rules'

export interface AdminStep {
  /** UTC */
  at: string
  round: number | null
  /** gave_up은 포기, failed는 다섯 번을 다 쓴 것 */
  kind: EventKind | 'right' | 'wrong' | 'gave_up' | 'failed' | 'rate'
  /** 낸 이름. rate이면 Level, open이면 어디서 왔는지 */
  name?: string
}

export interface AdminPerson {
  /** 처음 온 차례. 날이 바뀌어도 같다 */
  no: number
  via: Via | null
  solved: number
  /** 마지막으로 푼 차례. 구경만 했으면 0 */
  round: number
  state: 'looked' | 'midway' | 'finished'
  steps: AdminStep[]
}

export interface AdminHint {
  round: number
  /** 1~5번째 힌트가 마지막으로 열려 있던 때 */
  hint: number
  seen: number
  right: number
  /** 포기했거나 다섯 번을 다 쓴 사람 */
  gave_up: number
  /** 끝내지 않고 떠난 사람. 아직 푸는 중일 수도 있다 */
  left: number
  /** 이름을 내기까지 걸린 시간의 가운데값(초) */
  seconds: number | null
}

export interface AdminReport {
  date: string
  came: number
  played: number
  first_done: number
  second: number
  /** 푼 사람이 머문 시간의 가운데값(분) */
  minutes: number | null
  /** 한국 시간 0~23시에 무엇이든 한 사람 수 */
  hours: number[]
  actions: Partial<Record<AdminStep['kind'], { people: number; times: number }>>
  /** 차례마다 자주 나온 오답 */
  wrong: { round: number; name: string; names: { name: string; people: number }[] }[]
  /** 어디서 왔나. source가 null이면 기록 전이라 모름. fresh는 그날 처음 온 사람, total은 지금까지 그 길로 처음 온 사람 */
  sources: { source: string | null; people: number; fresh: number; played: number; total: number }[]
  /** 힌트마다: round 0은 모든 인물을 합친 것 */
  hints: AdminHint[]
  ratings: { round: number; easy: number; fit: number; hard: number }[]
  people: AdminPerson[]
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
