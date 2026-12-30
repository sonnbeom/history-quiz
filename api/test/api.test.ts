import { readFileSync } from 'node:fs'
import { afterAll, beforeAll, beforeEach, expect, test, vi } from 'vitest'
import { getPlatformProxy } from 'wrangler'
import figures from '../../content/figures.json'
import hints from '../../content/hints.json'
import { answerOf } from '../src/content'
import app from '../src/index'

const ANSWER = 'sejo'
const WRONG = figures.map((f) => f.id).filter((id) => id !== ANSWER)
const TODAY = '2027-01-02'
let proxy: Awaited<ReturnType<typeof getPlatformProxy<{ DB: any }>>>
let env: { DB: any }
let moved: any[]

beforeAll(async () => {
  proxy = await getPlatformProxy<{ DB: any }>({ configPath: 'wrangler.jsonc', persist: false })
  env = proxy.env
  const run = async (file: string) => {
    const sql = readFileSync('migrations/' + file, 'utf8').replace(/--.*$/gm, '')
    for (const s of sql.split(';').filter((s) => s.trim())) await env.DB.prepare(s).run()
  }
  await run('0001_init.sql')
  // 옛 기록이 새 표로 그대로 옮겨지는지 같이 본다.
  await env.DB.prepare("INSERT INTO attempts VALUES ('old','2026-12-30',1,'sejong','t1'),('old','2026-12-30',2,'gim-gu','t2')").run()
  await env.DB.prepare("INSERT INTO results VALUES ('old','2026-12-30','solved',2,'t2')").run()
  await run('0002_rounds.sql')
  moved = [(await env.DB.prepare('SELECT * FROM attempts').all()).results, (await env.DB.prepare('SELECT * FROM results').all()).results]
  await env.DB.batch([env.DB.prepare('DELETE FROM attempts'), env.DB.prepare('DELETE FROM results')])
  await env.DB.prepare('INSERT INTO daily_puzzle VALUES (?,?),(?,?),(?,?)')
    .bind('2027-01-01', 'sejong', TODAY, ANSWER, '2027-01-03', 'gim-gu').run()
}, 60_000)
afterAll(async () => { vi.useRealTimers(); await proxy.dispose() })
beforeEach(() => {
  vi.useFakeTimers({ toFake: ['Date'] })
  vi.setSystemTime('2027-01-01T15:00:00Z') // 한국 시간 1월 2일 0시
})

function client() {
  let cookie = ''
  const call = async (path: string, body?: unknown) => {
    const res = await app.request('https://localhost/api' + path, {
      headers: { cookie, 'content-type': 'application/json' },
      ...(body !== undefined && { method: 'POST', body: JSON.stringify(body) }),
    }, env)
    cookie = res.headers.get('set-cookie')?.split(';')[0] ?? cookie
    return { status: res.status, text: await res.clone().text(), json: (await res.json()) as any, res }
  }
  const guess = (figure_id: unknown, date = TODAY, round?: unknown) => call('/guess', { date, figure_id, round })
  return { call, guess, }
}

test('시작: 힌트 하나, 정답 정보는 새지 않는다', async () => {
  const { text, json, res } = await client().call('/today')
  expect(json).toEqual({ date: TODAY, round: 1, status: 'playing', attempts: [], hints: [hints[ANSWER][0]!.text] })
  expect(text).not.toContain('세조')
  expect(res.headers.get('cache-control')).toBe('no-store')
  expect(res.headers.get('set-cookie')).toMatch(/HttpOnly; Secure; SameSite=Lax/)
})

test('구경만 하면 DB에 쓰지 않는다', async () => {
  const before = await env.DB.prepare('SELECT COUNT(*) n FROM attempts').first('n')
  await client().call('/today')
  expect(await env.DB.prepare('SELECT COUNT(*) n FROM attempts').first('n')).toBe(before)
})

test('오답마다 힌트가 열리고 다섯 번 틀리면 끝난다', async () => {
  const p = client()
  for (let i = 1; i <= 4; i++) {
    const { json } = await p.guess(WRONG[i])
    expect(json).toMatchObject({ status: 'playing' })
    expect(json.hints.length).toBe(i + 1)
    expect(json.answer).toBeUndefined()
    expect(json.attempts.at(-1).no).toBe(i)
  }
  expect((await p.call('/ranking?date=' + TODAY)).status).toBe(403)
  const { json } = await p.guess(WRONG[5])
  expect(json).toMatchObject({ status: 'gave_up', answer: { id: ANSWER } })
  expect((await p.guess(ANSWER)).status).toBe(409)
  expect((await p.guess(WRONG[1])).status).toBe(200) // 이미 낸 인물은 전에 낸 결과
  expect((await p.call('/today')).json).toMatchObject({ status: 'gave_up', attempts: { length: 5 } })
})

test('다섯 번째에 맞혀도 맞힌 것이다', async () => {
  const p = client()
  for (const id of WRONG.slice(0, 4)) await p.guess(id)
  expect((await p.guess(ANSWER)).json.status).toBe('solved')
})

test('맞히면 끝나고 전체 순위를 볼 수 있다', async () => {
  const p = client()
  await p.guess('sejong')
  const { json } = await p.guess(ANSWER)
  expect(json.status).toBe('solved')
  expect(json.hints.length).toBe(5)
  expect(json.attempts[1]).toEqual({ no: 2, figure_id: ANSWER, score: 100, rank: null })
  expect((await p.guess(WRONG[9])).status).toBe(409)
  const rank = (await p.call('/ranking?date=' + TODAY)).json
  expect(rank.length).toBe(figures.length)
  expect(rank[0].rank).toBeNull()
  expect(rank[1].rank).toBe(1)
  expect(Math.max(...rank.slice(1).map((r: any) => r.score))).toBeLessThan(99)
})

const extra = (round: number, date = TODAY): Promise<string> =>
  env.DB.prepare('SELECT figure_id FROM extra_puzzle WHERE date = ? AND round = ?').bind(date, round).first('figure_id')

test('옛 기록은 첫 인물의 기록으로 옮겨진다', () => {
  expect(moved[0]).toEqual([
    { player_id: 'old', date: '2026-12-30', round: 1, attempt_no: 1, figure_id: 'sejong', created_at: 't1' },
    { player_id: 'old', date: '2026-12-30', round: 1, attempt_no: 2, figure_id: 'gim-gu', created_at: 't2' },
  ])
  expect(moved[1]).toEqual([{ player_id: 'old', date: '2026-12-30', round: 1, status: 'solved', attempt_count: 2, finished_at: 't2' }])
})

test('맞히면 다음 인물에 도전하고, 못 맞히면 그날은 끝난다', async () => {
  const p = client()
  await p.call('/today')
  expect((await p.call('/today?round=2')).status).toBe(409)
  expect((await p.guess(WRONG[0], TODAY, 2)).status).toBe(409)
  await p.guess(ANSWER)
  expect((await p.call('/today?round=3')).status).toBe(409)
  const { json, text } = await p.call('/today?round=2')
  const second = await extra(2)
  expect(json).toEqual({ date: TODAY, round: 2, status: 'playing', attempts: [], hints: [(hints as any)[second][0].text] })
  expect(text).not.toContain(figures.find((f) => f.id === second)!.name)
  expect((await p.call(`/ranking?date=${TODAY}&round=2`)).status).toBe(403)
  expect((await p.guess(ANSWER, TODAY, 2)).json).toMatchObject({ round: 2, status: 'playing', attempts: { length: 1 } }) // 앞 정답도 댈 수 있다
  expect((await p.call('/today')).json).toMatchObject({ round: 2, attempts: { length: 1 } }) // 새로고침하면 하던 차례
  expect((await p.guess(second, TODAY, 2)).json).toMatchObject({ status: 'solved', answer: { id: second } })
  await p.call('/today?round=3')
  const third = await extra(3)
  const wrong = WRONG.filter((id) => id !== third)
  for (const id of wrong.slice(0, 5)) await p.guess(id, TODAY, 3)
  expect((await p.call('/today')).json).toMatchObject({ round: 3, status: 'gave_up', answer: { id: third } })
  expect((await p.call('/today?round=4')).status).toBe(409)
  expect((await p.call(`/ranking?date=${TODAY}&round=3`)).json[0].figure_id).toBe(third)
  expect((await p.call('/today?round=1')).json).toMatchObject({ round: 1, status: 'solved' })
})

test('다음 인물은 모두에게 같고, 겹치지 않으며, 곧 나올 인물은 빠진다', async () => {
  const people = await Promise.all([1, 2, 3].map(async () => {
    const p = client()
    await p.guess('sejong', '2027-01-01')
    for (let r = 2; r <= 12; r++) await p.guess(await reach(p, r), '2027-01-01', r)
    return p
  }))
  expect(people.length).toBe(3)
  const rows = (await env.DB.prepare("SELECT round, figure_id FROM extra_puzzle WHERE date = '2027-01-01' ORDER BY round").all()).results
  expect(rows.map((r: any) => r.round)).toEqual([2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12])
  const ids = rows.map((r: any) => r.figure_id)
  expect(new Set(ids).size).toBe(ids.length)
  for (const id of ['sejong', ANSWER, 'gim-gu']) expect(ids).not.toContain(id)
})

/** 그 차례의 문제를 열고 정답 id를 준다. */
async function reach(p: ReturnType<typeof client>, round: number) {
  await p.guess(ANSWER, '2027-01-01', round)
  return extra(round, '2027-01-01')
}

test('같은 인물은 한 번만 센다', async () => {
  const p = client()
  await p.guess(WRONG[0])
  expect((await p.guess(WRONG[0])).json.attempts.length).toBe(1)
})

test('동시에 내도 번호가 겹치지 않는다', async () => {
  const p = client()
  await p.call('/today')
  const all = await Promise.all([...WRONG.slice(0, 8), WRONG[0]].map((id) => p.guess(id)))
  expect(all.every((r) => r.status === 200 || r.status === 409)).toBe(true)
  const { json } = await p.call('/today')
  expect(json.attempts.map((a: any) => a.no)).toEqual([1, 2, 3, 4, 5]) // 한꺼번에 내도 다섯 번까지만
  expect(json.status).toBe('gave_up')
})

test('잘못된 요청은 400', async () => {
  const p = client()
  for (const id of ['nobody', '__proto__', 3, null]) expect((await p.guess(id)).status).toBe(400)
  expect((await p.guess('sejong', '2027-01-03')).status).toBe(400) // 미래
  expect((await p.guess('sejong', '2026-12-31')).status).toBe(400)
  expect((await p.call('/guess', null)).status).toBe(400)
  for (const r of [0, -1, 1.5, 'x', null, {}]) expect((await p.guess('sejong', TODAY, r)).status).toBe(400)
  expect((await p.call('/today?round=abc')).status).toBe(400)
})

test('어제 문제는 끝낼 수 있고, 문제가 없는 날은 503', async () => {
  expect((await client().guess('sejong', '2027-01-01')).json.status).toBe('solved')
  vi.setSystemTime('2027-01-03T14:59:59Z')
  expect((await client().call('/today')).json.date).toBe('2027-01-03')
  vi.setSystemTime('2027-01-03T15:00:00Z')
  expect((await client().call('/today')).status).toBe(503)
})

test('편집 메모는 화면에 나가지 않고 업적은 남는다', () => {
  for (const f of figures) {
    const a = answerOf(f.id).achievements
    expect(a.length, f.id).toBeGreaterThan(0)
    expect(a.join(' '), f.id).not.toMatch(/활동 (시기|기간)|비워 두고/)
  }
  expect(answerOf('choe-chung-heon').achievements.join()).toContain('권력을 잡았다')
})

test('관리자 현황: 열쇠가 있어야 보인다', async () => {
  const stats = (key?: string, over = {}) =>
    app.request('https://localhost/api/admin/stats', { headers: key ? { authorization: `Bearer ${key}` } : {} }, { ...env, ADMIN_KEY: 'k1', ...over })
  expect((await stats()).status).toBe(401)
  expect((await stats('k2')).status).toBe(401)
  expect((await stats('undefined', { ADMIN_KEY: undefined })).status).toBe(401) // 열쇠를 안 정했으면 아무도 못 본다
  const read = async () => (await (await stats('k1')).json()) as any
  const before = await read()

  const winner = client()
  await winner.guess(WRONG[0])
  await winner.guess(ANSWER)
  await winner.call('/today?round=2')
  await winner.guess(await extra(2), TODAY, 2) // 둘째 인물 기록은 첫 인물 통계에 섞이지 않는다
  const quitter = client()
  for (const id of WRONG.slice(0, 5)) await quitter.guess(id)

  const after = await read()
  const [a, b] = [before.days[0], after.days[0]]
  expect(b).toMatchObject({ date: TODAY, name: '세조' })
  expect(after.upcoming).toEqual([{ date: '2027-01-03', name: '김구' }])
  expect(after.days.map((d: any) => d.date)).toEqual([TODAY, '2027-01-01'])
  expect(after.players - before.players).toBe(2)
  expect([b.players - a.players, b.guesses - a.guesses, b.gave_up - a.gave_up]).toEqual([2, 8, 1])
  expect(b.best).toBeGreaterThanOrEqual(2)
  const two = (d: any) => d.solved.find((s: any) => s.tries === 2)?.people ?? 0
  expect(two(b) - two(a)).toBe(1)
})
