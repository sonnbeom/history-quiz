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
  await run('0003_messages.sql')
  await run('0004_players.sql')
  await run('0005_visits.sql')
  await run('0006_events.sql')
  await run('0007_ratings.sql')
  await run('0008_source.sql')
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

function client(ua = 'Mozilla/5.0 Chrome/140') {
  let cookie = ''
  const call = async (path: string, body?: unknown) => {
    const res = await app.request('https://localhost/api' + path, {
      headers: { cookie, 'content-type': 'application/json', 'user-agent': ua },
      ...(body !== undefined && { method: 'POST', body: JSON.stringify(body) }),
    }, env)
    cookie = res.headers.get('set-cookie')?.split(';')[0] ?? cookie
    return { status: res.status, text: await res.clone().text(), json: (await res.json()) as any, res }
  }
  const guess = (figure_id: unknown, date = TODAY, round?: unknown) => call('/guess', { date, figure_id, round })
  return { call, guess, cookie: () => cookie }
}

test('시작: 힌트 하나, 정답 정보는 새지 않는다', async () => {
  const { text, json, res } = await client().call('/today')
  expect(json).toEqual({ date: TODAY, round: 1, solved: 0, streak: 0, status: 'playing', attempts: [], hints: [hints[ANSWER][0]!.text] })
  expect(text).not.toContain('세조')
  expect(res.headers.get('cache-control')).toBe('no-store')
  expect(res.headers.get('set-cookie')).toMatch(/HttpOnly; Secure; SameSite=Lax/)
})

test('구경만 하면 시도로 남지 않는다', async () => {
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

test('끝난 뒤 다음 인물에 도전하고, 못 맞히면 연속 기록이 끊긴다', async () => {
  const p = client()
  await p.call('/today')
  expect((await p.call('/today?round=2')).status).toBe(409)
  expect((await p.guess(WRONG[0], TODAY, 2)).status).toBe(409)
  await p.guess(ANSWER)
  expect((await p.call('/today?round=3')).status).toBe(409)
  const { json, text } = await p.call('/today?round=2')
  const second = await extra(2)
  expect(json).toEqual({ date: TODAY, round: 2, solved: 1, streak: 1, status: 'playing', attempts: [], hints: [(hints as any)[second][0].text] })
  expect(text).not.toContain(figures.find((f) => f.id === second)!.name)
  expect((await p.call(`/ranking?date=${TODAY}&round=2`)).status).toBe(403)
  expect((await p.guess(ANSWER, TODAY, 2)).json).toMatchObject({ round: 2, status: 'playing', attempts: { length: 1 } }) // 앞 정답도 댈 수 있다
  expect((await p.call('/today')).json).toMatchObject({ round: 2, attempts: { length: 1 } }) // 새로고침하면 하던 차례
  expect((await p.guess(second, TODAY, 2)).json).toMatchObject({ status: 'solved', solved: 2, streak: 2, answer: { id: second } })
  await p.call('/today?round=3')
  const third = await extra(3)
  const wrong = WRONG.filter((id) => id !== third)
  for (const id of wrong.slice(0, 5)) await p.guess(id, TODAY, 3)
  expect((await p.call('/today')).json).toMatchObject({ round: 3, status: 'gave_up', solved: 2, streak: 0, answer: { id: third } })
  expect((await p.call('/today?round=5')).status).toBe(409)
  expect((await p.call('/today?round=4')).json).toMatchObject({ status: 'playing', solved: 2, streak: 0 })
  expect((await p.guess(await extra(4), TODAY, 4)).json).toMatchObject({ status: 'solved', solved: 3, streak: 1 })
  expect((await p.call(`/ranking?date=${TODAY}&round=3`)).json[0].figure_id).toBe(third)
  expect((await p.call('/today?round=1')).json).toMatchObject({ round: 1, status: 'solved' })
})

test('포기하면 정답을 보고 다음 인물로 넘어간다', async () => {
  const p = client()
  const giveUp = (round: unknown, date = TODAY) => p.call('/give-up', { date, round })
  await p.call('/today')
  expect((await giveUp(2)).status).toBe(409) // 앞 인물이 안 끝났다
  const { json } = await giveUp(1) // 한 번도 안 대고 포기
  expect(json).toMatchObject({ status: 'gave_up', solved: 0, streak: 0, attempts: [], answer: { id: ANSWER } })
  expect((await p.guess(ANSWER)).status).toBe(409)
  await p.call('/today?round=2')
  const second = await extra(2)
  await p.guess(second, TODAY, 2)
  expect((await giveUp(2)).json).toMatchObject({ status: 'solved', streak: 1 }) // 맞힌 것은 포기로 안 바뀐다
  await p.call('/today?round=3')
  await giveUp(3)
  expect((await p.call('/today')).json).toMatchObject({ round: 3, status: 'gave_up', solved: 1, streak: 0 }) // 새로고침해도 그대로
  for (const r of [0, 'x', null]) expect((await giveUp(r)).status).toBe(400)
  expect((await giveUp(1, '2027-01-03')).status).toBe(400)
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

  const roundOf = (s: any, n: number) => s.days[0].rounds.find((r: any) => r.round === n) ?? { players: 0, solved: 0, gave_up: 0 }
  const winner = client()
  await winner.guess(WRONG[0])
  await winner.guess(ANSWER)
  await winner.call('/today?round=2')
  const secondId = await extra(2)
  await winner.guess(secondId, TODAY, 2) // 둘째 인물 기록은 첫 인물 통계에 섞이지 않는다
  await client().call('/give-up', { date: TODAY, round: 1 }) // 이름을 안 대고 포기한 사람도 센다
  const quitter = client()
  for (const id of WRONG.slice(0, 5)) await quitter.guess(id)

  const after = await read()
  const [a, b] = [before.days[0], after.days[0]]
  expect(b).toMatchObject({ date: TODAY, name: '세조' })
  expect(after.upcoming).toEqual([{ date: '2027-01-03', name: '김구' }])
  expect(after.days.map((d: any) => d.date)).toEqual([TODAY, '2027-01-01'])
  expect(after.players - before.players).toBe(3)
  expect([b.players - a.players, b.guesses - a.guesses, b.gave_up - a.gave_up]).toEqual([3, 8, 2])
  expect(b.best).toBeGreaterThanOrEqual(2)
  const grew = (n: number) => ['players', 'solved', 'gave_up'].map((k) => roundOf(after, n)[k] - roundOf(before, n)[k])
  expect(grew(1)).toEqual([3, 1, 2])
  expect(grew(2)).toEqual([1, 1, 0])
  expect(b.rounds.map((r: any) => r.round)).toEqual(b.rounds.map((_: any, i: number) => i + 1))
  expect(roundOf(after, 1).name).toBe('세조')
  expect(roundOf(after, 2).name).toBe(figures.find((f) => f.id === secondId)!.name)
  expect(roundOf(after, 1).average).toBeCloseTo(b.solved.reduce((s: number, x: any) => s + x.tries * x.people, 0) / b.solved.reduce((s: number, x: any) => s + x.people, 0))
  const two = (d: any) => d.solved.find((s: any) => s.tries === 2)?.people ?? 0
  expect(two(b) - two(a)).toBe(1)
})

test('관리자 현황: 카톡과 브라우저를 나눠 세고, 뺀 기기는 세지 않는다', async () => {
  const admin = (path: string, cookie = '', body?: unknown, key = 'k1') =>
    app.request('https://localhost/api/admin' + path, {
      headers: { authorization: `Bearer ${key}`, cookie, 'content-type': 'application/json' },
      ...(body !== undefined && { method: 'POST', body: JSON.stringify(body) }),
    }, { ...env, ADMIN_KEY: 'k1' })
  const read = async (cookie = '') => {
    const s = (await (await admin('/stats', cookie)).json()) as any
    const d = s.days[0]
    return { me: s.me_excluded, all: [s.players, s.kakao, s.browser], day: [d.players, d.kakao, d.browser, d.guesses, d.gave_up] }
  }
  const before = await read()
  const kakao = client('Mozilla/5.0 (Linux; Android 15) Chrome/140 Mobile KAKAOTALK 25.1.0')
  const chrome = client()
  const old = client()
  await kakao.guess(WRONG[0])
  await chrome.guess(WRONG[0])
  await chrome.call('/give-up', { date: TODAY, round: 1 })
  await old.guess(WRONG[0])
  await env.DB.prepare('DELETE FROM players WHERE player_id = ?').bind(old.cookie().split('=')[1]).run() // 표가 생기기 전에 온 사람
  const diff = (a: number[], b: number[]) => b.map((n, i) => n - a[i]!)
  const after = await read(chrome.cookie())
  expect(after.me).toBe(false)
  expect(diff(before.all, after.all)).toEqual([3, 1, 1])
  expect(diff(before.day, after.day)).toEqual([3, 1, 1, 3, 1])

  expect((await admin('/me', chrome.cookie(), { excluded: true }, 'k2')).status).toBe(401)
  expect((await admin('/me', chrome.cookie(), { excluded: 1 })).status).toBe(400)
  expect((await admin('/me', chrome.cookie(), { excluded: true })).status).toBe(200)
  const out = await read(chrome.cookie())
  expect(out.me).toBe(true)
  expect(diff(before.all, out.all)).toEqual([2, 1, 0])
  expect(diff(before.day, out.day)).toEqual([2, 1, 0, 2, 0])
  await chrome.call('/today?round=2')
  await chrome.guess(WRONG[1], TODAY, 2) // 뺀 뒤에 더 풀어도 계속 빠진다
  expect((await read()).day).toEqual(out.day)
  await admin('/me', chrome.cookie(), { excluded: false })
  expect(diff(before.all, (await read()).all)).toEqual([3, 1, 1])

  // 아직 놀지 않은 브라우저도 미리 뺄 수 있다
  const res = await admin('/me', '', { excluded: true })
  expect(await read(res.headers.get('set-cookie')!.split(';')[0])).toMatchObject({ me: true })
})

test('관리자 현황: 구경만 한 사람도 하루 한 번 세고, 로봇과 뺀 기기는 세지 않는다', async () => {
  const admin = (path: string, cookie = '', body?: unknown) =>
    app.request('https://localhost/api/admin' + path, {
      headers: { authorization: 'Bearer k1', cookie, 'content-type': 'application/json' },
      ...(body !== undefined && { method: 'POST', body: JSON.stringify(body) }),
    }, { ...env, ADMIN_KEY: 'k1' })
  const read = async () => {
    const s = (await (await admin('/stats')).json()) as any
    const d = s.days[0]
    return [s.visitors, s.players, d.visitors, d.players, d.kakao, d.browser]
  }
  const before = await read()
  const diff = async () => (await read()).map((n, i) => n - before[i]!)
  const kakao = client('Mozilla/5.0 (iPhone) KAKAOTALK 25.1.0')
  await kakao.call('/today')
  await kakao.call('/today') // 새로고침해도 한 명
  expect(await diff()).toEqual([1, 0, 1, 0, 1, 0])
  const chrome = client()
  await chrome.call('/today')
  await chrome.guess(WRONG[0]) // 들어와서 풀면 양쪽에 한 명씩
  expect(await diff()).toEqual([2, 1, 2, 1, 1, 1])
  expect((await client('Mozilla/5.0 (compatible; Googlebot/2.1)').call('/today')).status).toBe(200)
  expect(await diff()).toEqual([2, 1, 2, 1, 1, 1])
  await admin('/me', kakao.cookie(), { excluded: true })
  expect(await diff()).toEqual([1, 1, 1, 1, 0, 1])
})

test('반응: 누른 것과 낸 이름을 시간순으로 보고, 뺀 기기는 빠진다', async () => {
  const admin = (path: string, key = 'k1', cookie = '', body?: unknown) =>
    app.request('https://localhost/api/admin' + path, {
      headers: { authorization: `Bearer ${key}`, cookie, 'content-type': 'application/json' },
      ...(body !== undefined && { method: 'POST', body: JSON.stringify(body) }),
    }, { ...env, ADMIN_KEY: 'k1' })
  const D = '2027-01-03'
  await env.DB.prepare('DELETE FROM visits WHERE date = ?').bind(D).run() // 다른 시험이 화면만 연 날이다
  vi.setSystemTime('2027-01-03T01:00:00Z') // 한국 10시
  const p = client('Mozilla/5.0 KAKAOTALK 25')
  expect((await p.call('/event', { kind: 'open' })).status).toBe(200) // 쿠키가 없으면 안 적는다
  await p.call('/today')
  await p.call('/event', { kind: 'open', date: D, round: 1, from: 'share' })
  vi.setSystemTime('2027-01-03T01:04:00Z')
  await p.guess('sejong', D)
  vi.setSystemTime('2027-01-03T02:10:00Z') // 11시
  await p.guess('gim-gu', D)
  await p.call('/event', { kind: 'share', date: D, round: 1 })
  await p.call('/event', { kind: 'share', date: D, round: 1 })
  await p.call('/rate', { date: D, round: 1, level: 'fit' })
  const looker = client()
  await looker.call('/today')
  const quitter = client()
  await quitter.guess('sejong', D)
  for (const bad of [{ kind: 'x' }, {}, { kind: 'open', round: 0 }]) expect((await p.call('/event', bad)).status).toBe(400)
  const robot = client('Googlebot/2.1')
  await robot.call('/today')
  await robot.call('/event', { kind: 'open' })

  expect((await admin('/report?date=' + D, 'k2')).status).toBe(401)
  for (const bad of ['', 'x', '2027-01-04']) expect((await admin('/report?date=' + bad)).status).toBe(400)
  const r = (await (await admin('/report?date=' + D)).json()) as any
  expect(r).toMatchObject({ came: 3, played: 2, first_done: 1, second: 0 })
  expect(r.minutes).toBe(35) // 70분과 0분의 가운데
  expect([r.hours[10], r.hours[11], r.hours.reduce((a: number, b: number) => a + b)]).toEqual([1, 2, 3])
  expect(r.actions.share).toEqual({ people: 1, times: 2 })
  expect(r.wrong[0]).toEqual({ round: 1, name: '김구', names: [{ name: '세종대왕', people: 2 }] })
  expect(r.people[0]).toMatchObject({ via: 'kakao', solved: 1, round: 1, state: 'finished' })
  expect(r.people[0].steps.map((s: any) => s.kind)).toEqual(['open', 'wrong', 'right', 'share', 'share', 'rate'])
  expect(r.ratings[0]).toEqual({ round: 1, easy: 0, fit: 1, hard: 0 })
  expect(r.people.map((x: any) => x.state).sort()).toEqual(['finished', 'looked', 'midway'])
  // 온 길: 소문내기 링크 1명, 모름 2명
  expect(r.sources.find((s: any) => s.source === 'share')).toEqual({ source: 'share', people: 1, fresh: 1, played: 1, total: 1 })
  expect(r.sources.find((s: any) => s.source === null)).toMatchObject({ people: 2, fresh: 2, played: 1 })
  // 힌트: 셋이 첫 힌트를 보고 둘이 틀려 둘째로 갔다. 하나는 맞히고 하나는 떠났다
  const hint = (round: number, n: number) => r.hints.find((h: any) => h.round === round && h.hint === n)
  expect(hint(1, 1)).toEqual({ round: 1, hint: 1, seen: 3, right: 0, gave_up: 0, left: 1, seconds: 240 })
  expect(hint(1, 2)).toEqual({ round: 1, hint: 2, seen: 2, right: 1, gave_up: 0, left: 1, seconds: 3960 })
  expect(hint(0, 2)).toEqual({ ...hint(1, 2), round: 0 })
  expect(JSON.stringify(r)).not.toContain(p.cookie().split('=')[1])
  const day = ((await (await admin('/stats')).json()) as any).days[0]
  expect([day.first_at, day.last_at]).toEqual(['2027-01-03T01:00:00.000Z', '2027-01-03T02:10:00.000Z'])
  await admin('/me', 'k1', p.cookie(), { excluded: true })
  const less = (await (await admin('/report?date=' + D)).json()) as any
  expect(less).toMatchObject({ came: 2, played: 1, ratings: [{ round: 1, fit: 0 }] })
  expect(less.people.every((x: any) => r.people.some((y: any) => y.no === x.no))).toBe(true) // 번호는 그대로
})

test('온 길은 사이트 이름만 남긴다', async () => {
  const { sourceOf } = await import('../src/events')
  const of = (from: unknown, ua = 'Chrome') => sourceOf(from, ua, 'nwisio.com')
  expect(['share', '', 'nwisio.com', 'www.nwisio.com', 'm.search.naver.com', 'www.google.co.kr', 'google.com', 'search.daum.net', 'com.kakao.talk', 'l.instagram.com'].map((f) => of(f)))
    .toEqual(['share', 'direct', 'direct', 'direct', 'naver', 'google', 'google', 'daum', 'kakao', 'l.instagram.com'])
  expect(of('', 'KAKAOTALK 25')).toBe('kakao')
  expect(of('share', 'KAKAOTALK 25')).toBe('share')
  expect([of('notnaver.com'), of('https://a.com/?q=비밀'), of('a'.repeat(61)), of(3)]).toEqual(['notnaver.com', 'other', 'other', null])
})

test('다시 온 사람: 처음 온 날에 모아 센다', async () => {
  const days = async () => ((await (await app.request('https://localhost/api/admin/stats', { headers: { authorization: 'Bearer k1' } }, { ...env, ADMIN_KEY: 'k1' })).json()) as any).days
  vi.setSystemTime('2027-01-03T01:00:00Z')
  const at = async (d: string) => { const x = (await days()).find((y: any) => y.date === d); return [x.fresh, x.next_day, x.in_week] }
  const [first, last] = [await at('2027-01-01'), await at('2027-01-03')]
  await env.DB.prepare("INSERT INTO visits (date, player_id) VALUES ('2027-01-01','r1'),('2027-01-02','r1'),('2027-01-01','r2'),('2027-01-03','r2'),('2027-01-01','r3'),('2027-01-03','r4')").run()
  expect((await at('2027-01-01')).map((n, i) => n - first[i])).toEqual([3, 1, 2])
  expect(await at('2027-01-03')).toEqual([last[0] + 1, null, null])
  await env.DB.prepare("DELETE FROM visits WHERE player_id IN ('r1','r2','r3','r4')").run()
})

test('난이도 답: 끝난 인물에만, 바꿀 수 있고, 새로고침해도 남는다', async () => {
  const p = client()
  const say = (level: unknown, round: unknown = 1, date = TODAY) => p.call('/rate', { date, round, level })
  expect((await p.call('/today')).json.rating).toBeUndefined()
  expect((await say('fit')).status).toBe(409)
  expect((await p.guess(ANSWER)).json.rating).toBeNull()
  expect((await say('fit')).status).toBe(200)
  expect((await say('hard')).status).toBe(200)
  expect((await p.call('/today')).json.rating).toBe('hard')
  expect((await say('fit', 2)).status).toBe(409) // 둘째 인물은 아직 안 끝났다
  for (const bad of ['x', null, 1]) expect((await say(bad)).status).toBe(400)
  expect((await say('fit', 0)).status).toBe(400)
  expect((await say('fit', 1, '2027-01-03')).status).toBe(400)
})

test('반응은 한 브라우저가 하루 300줄까지만 남긴다', async () => {
  const p = client()
  await p.call('/today')
  const id = p.cookie().split('=')[1]
  await env.DB.prepare("WITH RECURSIVE n(i) AS (SELECT 1 UNION ALL SELECT i + 1 FROM n WHERE i < 299) INSERT INTO events (player_id, date, kind, created_at) SELECT ?, ?, 'open', 't' FROM n").bind(id, TODAY).run()
  for (let i = 0; i < 3; i++) await p.call('/event', { kind: 'open' })
  expect(await env.DB.prepare('SELECT COUNT(*) n FROM events WHERE player_id = ?').bind(id).first('n')).toBe(300)
  await env.DB.prepare('DELETE FROM events WHERE player_id = ?').bind(id).run()
})

test('접속을 못 적어도 놀이는 된다', async () => {
  const { saveVisit } = await import('../src/players')
  const log = vi.spyOn(console, 'error').mockImplementation(() => {})
  await expect(saveVisit({ prepare() { throw new Error('탈') } } as any, 'x', TODAY, 'Chrome')).resolves.toBeUndefined()
  log.mockRestore()
})

test('한마디: 공개 글만 남에게 보이고, 비공개 글은 관리자만 본다', async () => {
  const admin = async (path: string, key = 'k1', body?: unknown) => {
    const res = await app.request('https://localhost/api/admin' + path, {
      headers: { authorization: `Bearer ${key}`, 'content-type': 'application/json' },
      ...(body !== undefined && { method: 'POST', body: JSON.stringify(body) }),
    }, { ...env, ADMIN_KEY: 'k1' })
    return { status: res.status, json: (await res.json()) as any }
  }
  const p = client()
  const send = (body: unknown, is_public: unknown = true, nickname: unknown = '벗') => p.call('/messages', { nickname, body, is_public })
  const seen = async () => (await client().call('/messages')).json.messages.map((m: any) => m.body)

  expect((await send('재미있소')).json).toEqual({ show_from: TODAY })
  expect((await send('비밀이오', false)).status).toBe(200)
  // 정답이든 아니든 인물 이름이 들면 내일부터 보인다
  expect((await send('오늘 답은 세 조')).json).toEqual({ show_from: '2027-01-03' })
  expect((await send('김구 좋아하오', true, '')).json).toEqual({ show_from: '2027-01-03' })
  expect(await seen()).toEqual(['재미있소'])
  expect((await client().call('/messages')).text).not.toContain('player')

  for (const bad of ['', ' \n ', 'ㅋ'.repeat(301), 3, null]) expect((await send(bad)).status).toBe(400)
  expect((await send('글', 'yes')).status).toBe(400)
  expect((await send('글', true, '가'.repeat(13))).status).toBe(400)
  expect((await send('글', true, '만든 이')).status).toBe(400)

  expect((await send('다섯째')).status).toBe(200)
  expect((await send('여섯째')).status).toBe(429)

  expect((await admin('/messages', 'k2')).status).toBe(401)
  const all = (await admin('/messages')).json
  expect(all.map((m: any) => m.body)).toEqual(['다섯째', '김구 좋아하오', '오늘 답은 세 조', '비밀이오', '재미있소'])
  expect(all[1].nickname).toBe('이름 모를 벗')
  expect(all[3].is_public).toBe(false)

  const id = all[4].id
  expect((await admin(`/messages/${id}`, 'k2', { hidden: true })).status).toBe(401)
  expect((await admin(`/messages/${id}`, 'k1', { hidden: true })).status).toBe(200)
  expect((await admin('/messages/9999', 'k1', { hidden: true })).status).toBe(404)
  expect(await seen()).toEqual(['다섯째'])
  await admin(`/messages/${id}`, 'k1', { hidden: false })
  vi.setSystemTime('2027-01-02T15:00:00Z')
  expect(await seen()).toEqual(['다섯째', '김구 좋아하오', '오늘 답은 세 조', '재미있소'])
})

test('한마디는 다섯 개씩 쪽으로 나뉜다', async () => {
  await env.DB.prepare('DELETE FROM messages').run()
  expect((await client().call('/messages')).json).toEqual({ messages: [], page: 1, pages: 1 })
  for (let i = 0; i < 11; i++) expect((await client().call('/messages', { nickname: '', body: `글${i}`, is_public: true })).status).toBe(200)
  const page = async (n: number) => {
    const { json } = await client().call('/messages?page=' + n)
    return [json.page, json.pages, json.messages.map((m: any) => m.body)]
  }
  expect(await page(1)).toEqual([1, 3, ['글10', '글9', '글8', '글7', '글6']])
  expect(await page(2)).toEqual([2, 3, ['글5', '글4', '글3', '글2', '글1']])
  expect(await page(3)).toEqual([3, 3, ['글0']])
  expect((await page(99))[0]).toBe(3)
  for (const bad of ['0', '-1', '1.5', 'abc']) expect((await client().call('/messages?page=' + bad)).status).toBe(400)
})
