import { answerOf } from './content'
import { kstDate } from './date'
import { COUNTED, isExcluded } from './players'
import type { AdminStats } from './types'

const digest = async (s: string) => new Uint8Array(await crypto.subtle.digest('SHA-256', new TextEncoder().encode(s)))

/** 관리자 열쇠가 맞는지. 비교 시간으로 열쇠를 짐작하지 못하게 해시끼리 끝까지 비교한다. */
export async function isAdmin(header: string | undefined, key: string | undefined) {
  if (!key || !header?.startsWith('Bearer ')) return false
  const [a, b] = await Promise.all([digest(header.slice(7)), digest(key)])
  return a.reduce((diff, v, i) => diff | (v ^ b[i]!), 0) === 0
}

/** 접속만 한 사람을 적기 시작한 날 */
const VISITS_FROM = '2026-12-31'

/** 날짜별 이용 현황. 들어온 사람과 푼 사람(이름을 하나라도 내거나 포기)을 따로 세고, '이 기기는 빼기'를 누른 브라우저는 뺀다. 오늘 정답과 다가올 문제도 들어 있으니 열쇠를 확인한 뒤에만 부른다. */
export async function adminStats(db: D1Database, me: string | null): Promise<AdminStats> {
  const today = kstDate()
  const played = `(SELECT player_id, date, 1 AS guess FROM attempts WHERE ${COUNTED} UNION ALL SELECT player_id, date, 0 FROM results WHERE ${COUNTED})`
  // 자정을 넘겨 어제 문제를 풀면 그날 접속 기록이 없을 수 있어 푼 사람을 합친다.
  const came = `(SELECT player_id, date FROM visits WHERE ${COUNTED} UNION SELECT player_id, date FROM ${played})`
  const via = "COUNT(DISTINCT CASE WHEN via = 'kakao' THEN player_id END) AS kakao, COUNT(DISTINCT CASE WHEN via = 'browser' THEN player_id END) AS browser"
  const meExcluded = await isExcluded(db, me)
  const [puzzles, tries, results, people, best, visits, visitors, extras, roundPlayers, roundResults, times, cohorts] = await db.batch<any>([
    db.prepare('SELECT date, figure_id FROM daily_puzzle ORDER BY date'),
    db.prepare(`SELECT date, COUNT(DISTINCT player_id) AS players, SUM(guess) AS guesses FROM ${played} GROUP BY date`),
    db.prepare(`SELECT date, status, attempt_count AS n, COUNT(*) AS people FROM results WHERE round = 1 AND ${COUNTED} GROUP BY date, status, attempt_count`),
    db.prepare(`SELECT COUNT(*) AS players, COALESCE(SUM(days > 1), 0) AS returned FROM (SELECT COUNT(DISTINCT date) AS days FROM ${played} GROUP BY player_id)`),
    db.prepare(`SELECT date, MAX(n) AS n FROM (SELECT date, COUNT(*) AS n FROM results WHERE status = 'solved' AND ${COUNTED} GROUP BY date, player_id) GROUP BY date`),
    db.prepare(`SELECT date, COUNT(DISTINCT player_id) AS visitors, ${via} FROM ${came} LEFT JOIN players USING (player_id) GROUP BY date`),
    db.prepare(`SELECT COUNT(DISTINCT player_id) AS visitors, ${via} FROM ${came} LEFT JOIN players USING (player_id)`),
    db.prepare('SELECT date, round, figure_id FROM extra_puzzle ORDER BY date, round'),
    db.prepare(`SELECT date, round, COUNT(*) AS players FROM (SELECT player_id, date, round FROM attempts WHERE ${COUNTED} UNION SELECT player_id, date, round FROM results WHERE ${COUNTED}) GROUP BY date, round`),
    db.prepare(`SELECT date, round, SUM(status = 'solved') AS solved, SUM(status = 'gave_up') AS gave_up, AVG(CASE WHEN status = 'solved' THEN attempt_count END) AS average FROM results WHERE ${COUNTED} GROUP BY date, round`),
    db.prepare(`SELECT date, MIN(at) AS first_at, MAX(at) AS last_at FROM (SELECT date, created_at AS at FROM attempts WHERE ${COUNTED} UNION ALL SELECT date, finished_at FROM results WHERE ${COUNTED} UNION ALL SELECT date, created_at FROM events WHERE ${COUNTED}) GROUP BY date`),
    db.prepare(
      `SELECT first AS date, COUNT(DISTINCT player_id) AS fresh, COUNT(DISTINCT CASE WHEN gap = 1 THEN player_id END) AS next_day, COUNT(DISTINCT CASE WHEN gap BETWEEN 1 AND 7 THEN player_id END) AS in_week
       FROM (SELECT player_id, first, julianday(date) - julianday(first) AS gap FROM (SELECT player_id, date, MIN(date) OVER (PARTITION BY player_id) AS first FROM ${came})) GROUP BY first`,
    ),
  ])
  const byDate = new Map(tries!.results.map((t) => [t.date, t]))
  const bestOf = new Map(best!.results.map((r) => [r.date, r.n]))
  const cameOn = new Map(visits!.results.map((v) => [v.date, v]))
  const roundKey = (r: { date: string; round: number }) => `${r.date} ${r.round}`
  const playersIn = new Map(roundPlayers!.results.map((r) => [roundKey(r), r.players]))
  const resultIn = new Map(roundResults!.results.map((r) => [roundKey(r), r]))
  const roundsOf = (date: string, first: string) =>
    [{ date, round: 1, figure_id: first }, ...extras!.results.filter((e) => e.date === date)].map((e) => {
      const r = resultIn.get(roundKey(e))
      return { round: e.round, name: answerOf(e.figure_id).name, players: playersIn.get(roundKey(e)) ?? 0, solved: r?.solved ?? 0, gave_up: r?.gave_up ?? 0, average: r?.average ?? null }
    })
  const cohortOf = new Map(cohorts!.results.map((r) => [r.date, r]))
  const timeOn = new Map(times!.results.map((t) => [t.date, t]))
  const all = puzzles!.results as { date: string; figure_id: string }[]
  return {
    today,
    last_puzzle: all.at(-1)?.date ?? null,
    players: people!.results[0].players,
    visitors: visitors!.results[0].visitors,
    kakao: visitors!.results[0].kakao,
    browser: visitors!.results[0].browser,
    me_excluded: meExcluded,
    returned: people!.results[0].returned,
    days: all.filter((p) => p.date <= today).reverse().map(({ date, figure_id }) => {
      const mine = results!.results.filter((r) => r.date === date)
      return {
        date,
        name: answerOf(figure_id).name,
        visitors: date < VISITS_FROM ? null : (cameOn.get(date)?.visitors ?? 0),
        players: byDate.get(date)?.players ?? 0,
        guesses: byDate.get(date)?.guesses ?? 0,
        kakao: cameOn.get(date)?.kakao ?? 0,
        browser: cameOn.get(date)?.browser ?? 0,
        best: bestOf.get(date) ?? 0,
        gave_up: mine.filter((r) => r.status === 'gave_up').reduce((s, r) => s + r.people, 0),
        solved: mine.filter((r) => r.status === 'solved').map((r) => ({ tries: r.n, people: r.people })),
        fresh: cohortOf.get(date)?.fresh ?? 0,
        next_day: date < today ? (cohortOf.get(date)?.next_day ?? 0) : null,
        in_week: date < today ? (cohortOf.get(date)?.in_week ?? 0) : null,
        first_at: timeOn.get(date)?.first_at ?? null,
        last_at: timeOn.get(date)?.last_at ?? null,
        rounds: roundsOf(date, figure_id),
      }
    }),
    upcoming: all.filter((p) => p.date > today).map((p) => ({ date: p.date, name: answerOf(p.figure_id).name })),
  }
}
