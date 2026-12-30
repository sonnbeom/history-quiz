import type { Answer, GameState } from './api'

const year = (n: number | null) => (n == null ? '?' : n < 0 ? `기원전 ${-n}년` : `${n}년`)

export const period = ({ start, end, approx }: Answer['active_period']) =>
  `${year(start)}~${year(end)}${approx ? ' 무렵' : ''}`

/** '2026-12-29' → '12월 29일 (화)' */
export const dayText = (date: string) =>
  new Intl.DateTimeFormat('ko-KR', { month: 'long', day: 'numeric', weekday: 'short', timeZone: 'UTC' }).format(new Date(date))

export const kstToday = () => new Date(Date.now() + 9 * 3_600_000).toISOString().slice(0, 10)

/** 한국 시간 자정까지 '시:분' */
export function untilMidnight() {
  const m = 1440 - Math.floor((Date.now() / 60_000 + 540) % 1440)
  return `${Math.floor(m / 60)}:${String(m % 60).padStart(2, '0')}`
}

export function bestRank(state: GameState) {
  const ranks = state.attempts.flatMap((a) => (a.rank == null ? [] : [a.rank]))
  return ranks.length ? `${Math.min(...ranks)}위` : '없음'
}

/** 그날 이어서 알아본 인물 수 */
export const streak = (state: GameState) => state.round - (state.status === 'solved' ? 0 : 1)

export const about = (a: Answer) => [...a.aliases, a.state, period(a.active_period)].join(' · ')

/** 공유할 글. 정답은 넣지 않는다. */
export const shareText = (state: GameState) =>
  `[뉘시오] ${dayText(state.date)}\n` +
  (state.round > 1 ? `오늘 ${streak(state)}명을 내리 알아보았소. 그대는 몇이나 알아보겠소?`
    : state.status === 'solved' ? `${state.attempts.length}번 만에 알아보았소. 그대는 어떻소?` : '끝내 알아보지 못하였소. 그대는 아시겠소?')

/** 순위 단계. 색과 말풍선에 같이 쓴다. */
export const heat = (rank: number | null) => (rank == null || rank <= 10 ? 'hot' : rank <= 30 ? 'mid' : '')
