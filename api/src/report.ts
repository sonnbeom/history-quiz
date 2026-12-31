import { answerOf } from './content'
import { MAX_HINTS, MAX_TRIES } from './game'
import { COUNTED } from './players'
import type { AdminHint, AdminPerson, AdminReport, AdminStep, EventKind, Level, Via } from './types'

interface Try { player_id: string; round: number; attempt_no: number; figure_id: string; created_at: string }
interface Result { player_id: string; round: number; status: 'solved' | 'gave_up'; attempt_count: number; finished_at: string }
interface Rating { player_id: string; round: number; level: Level; created_at: string }
interface Event { player_id: string; round: number | null; kind: EventKind; created_at: string; source: string | null }

const hourOf = (at: string) => (new Date(at).getUTCHours() + 9) % 24
const median = (list: number[]) => {
  const s = [...list].sort((a, b) => a - b)
  return s.length ? (s[(s.length - 1) >> 1]! + s[s.length >> 1]!) / 2 : null
}

const ENDS = ['right', 'gave_up', 'failed']

/** 한 사람이 한 인물에서 힌트마다 어떻게 했는지 모은다. */
function hintTable(people: AdminPerson[], rounds: number[]): AdminHint[] {
  const cells = new Map<string, AdminHint & { waits: number[] }>()
  const cell = (round: number, hint: number) => {
    const key = `${round} ${hint}`
    if (!cells.has(key)) cells.set(key, { round, hint, seen: 0, right: 0, gave_up: 0, left: 0, seconds: null, waits: [] })
    return cells.get(key)!
  }
  const add = (round: number, hint: number, what: 'seen' | 'right' | 'gave_up' | 'left') => {
    cell(round, hint)[what]++
    cell(0, hint)[what]++
  }
  for (const p of people)
    for (const round of rounds) {
      const steps = p.steps.filter((s) => s.round === round && ['open', 'next', 'wrong', ...ENDS].includes(s.kind))
      if (!steps.length && round > 1) continue
      let hint = 1
      let since: string | null = null
      let ended = false
      add(round, 1, 'seen')
      for (const s of steps) {
        if (ended) break
        if (since && (s.kind === 'wrong' || s.kind === 'right')) {
          const wait = (Date.parse(s.at) - Date.parse(since)) / 1000
          cell(round, hint).waits.push(wait)
          cell(0, hint).waits.push(wait)
        }
        since = s.at
        if (s.kind === 'right') add(round, hint, 'right')
        if (s.kind === 'gave_up' || s.kind === 'failed') add(round, hint, 'gave_up')
        ended = ENDS.includes(s.kind)
        if (s.kind === 'wrong' && hint < MAX_HINTS) {
          // 다섯 번을 다 쓰거나 바로 포기하지 않는 한 틀릴 때마다 다음 힌트가 열린다.
          hint++
          add(round, hint, 'seen')
        }
      }
      if (!ended) add(round, hint, 'left')
    }
  return [...cells.values()].map(({ waits, ...c }) => ({ ...c, seconds: median(waits) })).sort((a, b) => a.round - b.round || a.hint - b.hint)
}

/** 하루 동안 사람들이 무엇을 했는지. 정답 이름이 들어 있으니 열쇠를 확인한 뒤에만 부른다. */
export async function dayReport(db: D1Database, date: string): Promise<AdminReport> {
  const [tries, results, events, visits, puzzles, people, rated, firstSources] = await db.batch<any>([
    db.prepare(`SELECT player_id, round, attempt_no, figure_id, created_at FROM attempts WHERE date = ? AND ${COUNTED} ORDER BY created_at, attempt_no`).bind(date),
    db.prepare(`SELECT player_id, round, status, attempt_count, finished_at FROM results WHERE date = ? AND ${COUNTED} ORDER BY finished_at`).bind(date),
    db.prepare(`SELECT player_id, round, kind, created_at, source FROM events WHERE date = ? AND ${COUNTED} ORDER BY id`).bind(date),
    db.prepare(`SELECT player_id FROM visits WHERE date = ? AND ${COUNTED}`).bind(date),
    db.prepare('SELECT 1 AS round, figure_id FROM daily_puzzle WHERE date = ?1 UNION ALL SELECT round, figure_id FROM extra_puzzle WHERE date = ?1 ORDER BY round').bind(date),
    // 처음 온 차례로 번호를 매긴다. 뺀 기기도 세어야 빼고 넣을 때 남의 번호가 안 바뀐다.
    db.prepare(
      `SELECT player_id, via, MIN(date) AS first, ROW_NUMBER() OVER (ORDER BY MIN(at), player_id) AS no FROM
       (SELECT player_id, date, created_at AS at FROM attempts UNION ALL SELECT player_id, date, finished_at FROM results
        UNION ALL SELECT player_id, date, created_at FROM events UNION ALL SELECT player_id, date, date || 'T23:59:59' FROM visits)
       LEFT JOIN players USING (player_id) GROUP BY player_id`,
    ),
    db.prepare(`SELECT player_id, round, level, created_at FROM ratings WHERE date = ? AND ${COUNTED}`).bind(date),
    db.prepare(`SELECT player_id, date, source, MIN(id) FROM events WHERE source IS NOT NULL AND ${COUNTED} GROUP BY player_id`),
  ])
  const tried = new Set([...(tries!.results as Try[]), ...(results!.results as Result[])].map((t) => t.player_id))
  const answers = new Map((puzzles!.results as { round: number; figure_id: string }[]).map((p) => [p.round, p.figure_id]))
  const who = new Map((people!.results as { player_id: string; via: Via | null; no: number; first: string }[]).map((p) => [p.player_id, p]))
  const steps = new Map<string, AdminStep[]>((visits!.results as { player_id: string }[]).map((v) => [v.player_id, []]))
  const add = (id: string, step: AdminStep) => {
    if (!steps.has(id)) steps.set(id, [])
    steps.get(id)!.push(step)
  }
  for (const t of tries!.results as Try[])
    add(t.player_id, { at: t.created_at, round: t.round, kind: t.figure_id === answers.get(t.round) ? 'right' : 'wrong', name: answerOf(t.figure_id).name })
  for (const r of results!.results as Result[])
    if (r.status === 'gave_up') add(r.player_id, { at: r.finished_at, round: r.round, kind: r.attempt_count < MAX_TRIES ? 'gave_up' : 'failed' })
  for (const e of events!.results as Event[]) add(e.player_id, { at: e.created_at, round: e.round, kind: e.kind, ...(e.source && { name: e.source }) })
  for (const r of rated!.results as Rating[]) add(r.player_id, { at: r.created_at, round: r.round, kind: 'rate', name: r.level })

  const list: AdminPerson[] = [...steps].map(([id, all]) => {
    all.sort((a, b) => (a.at < b.at ? -1 : a.at > b.at ? 1 : 0))
    const played = all.filter((s) => ['right', 'wrong', 'gave_up', 'failed'].includes(s.kind))
    const last = Math.max(0, ...played.map((s) => s.round!))
    const ended = played.some((s) => s.round === last && s.kind !== 'wrong')
    return {
      no: who.get(id)!.no,
      via: who.get(id)!.via,
      solved: played.filter((s) => s.kind === 'right').length,
      round: last,
      state: !last ? 'looked' : ended ? 'finished' : 'midway',
      steps: all,
    }
  })
  // 시각을 모르는 사람은 맨 뒤
  const start = (p: AdminPerson) => (p.steps[0] ? Date.parse(p.steps[0].at) : Number.MAX_SAFE_INTEGER)
  list.sort((a, b) => start(a) - start(b) || a.no - b.no)

  const hours = Array.from({ length: 24 }, () => 0)
  for (const p of list) for (const h of new Set(p.steps.map((s) => hourOf(s.at)))) hours[h]!++
  const actions: AdminReport['actions'] = {}
  for (const p of list)
    for (const kind of new Set(p.steps.map((s) => s.kind))) {
      const a = (actions[kind] ??= { people: 0, times: 0 })
      a.people++
      a.times += p.steps.filter((s) => s.kind === kind).length
    }
  const wrong = [...answers].map(([round, id]) => {
    const count = new Map<string, number>()
    for (const p of list) for (const s of p.steps) if (s.round === round && s.kind === 'wrong') count.set(s.name!, (count.get(s.name!) ?? 0) + 1)
    return { round, name: answerOf(id).name, names: [...count].sort((a, b) => b[1] - a[1]).slice(0, 5).map(([name, people]) => ({ name, people })) }
  })
  const sources = new Map<string | null, AdminReport['sources'][number]>()
  const sourceRow = (source: string | null) => {
    if (!sources.has(source)) sources.set(source, { source, people: 0, fresh: 0, played: 0, total: 0 })
    return sources.get(source)!
  }
  for (const [id, all] of steps) {
    const row = sourceRow(all.find((s) => s.kind === 'open' && s.name)?.name ?? null)
    row.people++
    if (who.get(id)!.first === date) row.fresh++
    if (tried.has(id)) row.played++
  }
  for (const f of firstSources!.results as { player_id: string; date: string; source: string }[]) if (who.get(f.player_id)!.first === f.date) sourceRow(f.source).total++
  const ratings = [...answers.keys()].map((round) => {
    const n = (level: Level) => (rated!.results as Rating[]).filter((r) => r.round === round && r.level === level).length
    return { round, easy: n('easy'), fit: n('fit'), hard: n('hard') }
  })
  const played = list.filter((p) => p.round)
  return {
    date,
    came: list.length,
    played: played.length,
    first_done: played.filter((p) => p.round > 1 || p.state === 'finished').length,
    second: played.filter((p) => p.round > 1).length,
    minutes: median(played.map((p) => (Date.parse(p.steps.at(-1)!.at) - Date.parse(p.steps[0]!.at)) / 60_000)),
    hours,
    actions,
    wrong,
    sources: [...sources.values()].sort((a, b) => b.people - a.people || b.total - a.total),
    hints: hintTable(list, [...answers.keys()]),
    ratings,
    people: list,
  }
}
