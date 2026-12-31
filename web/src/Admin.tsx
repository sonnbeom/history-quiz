import { useCallback, useEffect, useState, type FormEvent } from 'react'
import type { AdminDay, AdminMessage, AdminStats } from '../../api/src/types'
import { dayText } from './format'
import { clock, Report } from './Report'

const KEY = 'nwisio-admin'
const sum = (d: AdminDay) => d.solved.reduce((s, x) => s + x.people, 0)
const average = (d: AdminDay) => (sum(d) ? (d.solved.reduce((s, x) => s + x.tries * x.people, 0) / sum(d)).toFixed(1) : '-')
const percent = (n: number, all: number) => (all ? `${Math.round((n / all) * 100)}%` : '-')

function Detail({ day }: { day: AdminDay }) {
  const count = (from: number, to = from) => day.solved.filter((s) => s.tries >= from && s.tries <= to).reduce((s, x) => s + x.people, 0)
  const rows: [string, number][] = [
    ...Array.from({ length: 5 }, (_, i): [string, number] => [`${i + 1}번`, count(i + 1)]),
    ['못 맞힘', day.gave_up],
    ['푸는 중', day.players - sum(day) - day.gave_up],
  ]
  const max = Math.max(1, ...rows.map(([, n]) => n))
  return (
    <section className="leaf">
      <h2>{dayText(day.date)} 첫 인물을 몇 번 만에 맞혔나</h2>
      <table className="dist">
        <tbody>
          {rows.map(([label, n]) => (
            <tr key={label}><th scope="row">{label}</th><td><i style={{ width: `${(n / max) * 100}%` }} /></td><td>{n}명</td></tr>
          ))}
        </tbody>
      </table>
    </section>
  )
}

function Rounds({ day }: { day: AdminDay }) {
  return (
    <section className="leaf">
      <h2>{dayText(day.date)}에 나온 인물</h2>
      <div className="scroll"><table className="days">
        <thead><tr><th>차례</th><th>인물</th><th>푼 사람</th><th>맞힘</th><th>못 맞힘</th><th>푸는 중</th><th>평균 시도</th></tr></thead>
        <tbody>
          {day.rounds.map((r) => (
            <tr key={r.round}>
              <td>{r.round}</td><td>{r.name}</td><td>{r.players}</td><td>{r.solved} ({percent(r.solved, r.players)})</td><td>{r.gave_up}</td><td>{r.players - r.solved - r.gave_up}</td><td>{r.average?.toFixed(1) ?? '-'}</td>
            </tr>
          ))}
        </tbody>
      </table></div>
      <p className="src">둘째 인물부터는 앞 인물을 마친 사람만 만납니다. 푼 사람이 0명이면 화면만 열어 본 인물입니다.</p>
    </section>
  )
}

function Notes({ adminKey }: { adminKey: string }) {
  const [list, setList] = useState<AdminMessage[] | null>(null)
  const [error, setError] = useState('')
  const headers = { authorization: `Bearer ${encodeURIComponent(adminKey)}`, 'content-type': 'application/json' }

  async function load() {
    try {
      const res = await fetch('/api/admin/messages', { headers })
      if (!res.ok) throw new Error()
      setList((await res.json()) as AdminMessage[])
      setError('')
    } catch {
      setError('한마디를 불러오지 못했습니다.')
    }
  }
  useEffect(() => void load(), [])

  async function toggle(m: AdminMessage) {
    const res = await fetch(`/api/admin/messages/${m.id}`, { method: 'POST', headers, body: JSON.stringify({ hidden: !m.hidden }) }).catch(() => null)
    if (!res?.ok) return setError('바꾸지 못했습니다. 다시 눌러 주세요.')
    await load()
  }

  return (
    <section className="leaf">
      <h2>받은 한마디</h2>
      {error && <p role="alert">{error}</p>}
      {list && !list.length && <p>아직 받은 글이 없습니다.</p>}
      <ul className="notes">
        {list?.map((m) => (
          <li key={m.id} className={m.hidden ? 'off' : undefined}>
            <b>{m.nickname}</b> <small>{dayText(m.date)} · {!m.is_public ? '비공개' : m.hidden ? '가림' : '공개'}</small>
            <p>{m.body}</p>
            {m.is_public && <button onClick={() => void toggle(m)}>{m.hidden ? '다시 보이기' : '가리기'}</button>}
          </li>
        ))}
      </ul>
    </section>
  )
}

export default function Admin() {
  const [key, setKey] = useState(() => localStorage.getItem(KEY) ?? '')
  const [text, setText] = useState('')
  const [stats, setStats] = useState<AdminStats | null>(null)
  const [error, setError] = useState('')
  const [date, setDate] = useState('')

  const load = useCallback(async (k: string) => {
    setError('')
    try {
      const res = await fetch('/api/admin/stats', { headers: { authorization: `Bearer ${encodeURIComponent(k)}` } })
      if (res.status === 401) {
        localStorage.removeItem(KEY)
        setKey('')
        setStats(null)
        return setError('열쇠가 맞지 않습니다.')
      }
      if (!res.ok) throw new Error()
      setStats((await res.json()) as AdminStats)
      localStorage.setItem(KEY, k)
      setKey(k)
    } catch {
      setError('불러오지 못했습니다. 다시 눌러 주세요.')
    }
  }, [])
  useEffect(() => {
    document.title = '뉘시오 관리'
    if (key) void load(key)
  }, []) // 처음 한 번만

  function submit(e: FormEvent) {
    e.preventDefault()
    if (text.trim()) void load(text.trim())
  }
  function leave() {
    localStorage.removeItem(KEY)
    setKey('')
    setText('')
    setStats(null)
  }

  async function toggleMe() {
    if (!stats) return
    const res = await fetch('/api/admin/me', {
      method: 'POST',
      headers: { authorization: `Bearer ${encodeURIComponent(key)}`, 'content-type': 'application/json' },
      body: JSON.stringify({ excluded: !stats.me_excluded }),
    }).catch(() => null)
    if (!res?.ok) return setError('바꾸지 못했습니다. 다시 눌러 주세요.')
    await load(key)
  }

  const now = stats?.days.find((d) => d.date === stats.today)
  const day = stats?.days.find((d) => d.date === date) ?? stats?.days[0]
  return (
    <>
      <header className="pad"><div className="wrap">
        <h1>뉘시오</h1><p>관리</p>
        {stats && <button onClick={() => void load(key)}>새로고침</button>}
        {stats && <button onClick={leave}>나가기</button>}
      </div></header>
      <main className="pad"><div className="adm">
        {error && <p className="leaf" role="alert">{error}</p>}
        {!stats ? (
          <section className="leaf">
            <h2><label htmlFor="key">관리자 열쇠</label></h2>
            <form className="row" onSubmit={submit}>
              <input id="key" type="password" autoComplete="current-password" value={text} onChange={(e) => setText(e.target.value)} />
              <button className="go">들어가기</button>
            </form>
          </section>
        ) : (
          <>
            <section className="leaf">
              <dl>
                <div><dt>오늘 들어온 사람</dt><dd>{now?.visitors ?? 0}명</dd></div>
                <div><dt>오늘 푼 사람</dt><dd>{now?.players ?? 0}명</dd></div>
                <div><dt>이틀 이상 푼 사람</dt><dd>{stats.returned}명</dd></div>
                <div><dt>모두 들어온 사람</dt><dd>{stats.visitors}명</dd></div>
                <div><dt>모두 푼 사람</dt><dd>{stats.players}명</dd></div>
                <div><dt>카톡 / 브라우저</dt><dd>{stats.kakao} / {stats.browser}명</dd></div>
              </dl>
              <p className="src">들어온 사람은 놀이 화면을 연 사람(푼 사람 포함), 푼 사람은 이름을 하나라도 내거나 포기한 사람입니다. 같은 브라우저로 여러 번 와도 한 명이고, 다른 기기나 브라우저로 오면 따로 셉니다. 구경만 한 사람은 2026년 12월 31일부터 세서, 그 전은 푼 사람만 들어 있습니다. 준비된 마지막 문제는 {stats.last_puzzle ? dayText(stats.last_puzzle) : '없음'}입니다.</p>
              <p className="src">카톡은 카카오톡 안에서 바로 연 사람이고, 카톡 링크를 크롬·사파리로 연 사람은 브라우저에 듭니다. 들어온 사람 중 {stats.visitors - stats.kakao - stats.browser}명은 기록하기 전에 와서 어느 쪽인지 모릅니다.</p>
            </section>
            <section className="leaf">
              <h2>내 기기</h2>
              <p>{stats.me_excluded ? '이 기기는 집계에서 빠져 있습니다.' : '이 기기로 들어오거나 푼 것도 집계에 들어갑니다.'}</p>
              <button onClick={() => void toggleMe()}>{stats.me_excluded ? '다시 넣기' : '이 기기는 빼기'}</button>
              <p className="src">지금 연 브라우저만 바뀌고, 전에 푼 기록도 함께 빠집니다. 휴대폰, 카카오톡 안, 다른 브라우저에서도 각각 이 페이지를 열어 눌러 주세요.</p>
            </section>
            <section className="leaf">
              <h2>날짜별</h2>
              <p className="src">인물과 맞힘·못 맞힘·평균 시도는 첫 인물 것입니다. 시간은 그날 첫 행동부터 마지막 행동까지입니다. 날짜를 누르면 그날의 자세한 반응이 아래에 나옵니다.</p>
              <div className="scroll"><table className="days">
                <thead><tr><th>날짜</th><th>시간</th><th>인물</th><th>들어온 사람</th><th>카톡</th><th>브라우저</th><th>푼 사람</th><th>맞힘</th><th>못 맞힘</th><th>평균 시도</th><th>최다 맞힘</th></tr></thead>
                <tbody>
                  {stats.days.map((d) => (
                    <tr key={d.date} className={d === day ? 'new' : undefined}>
                      <td><button aria-pressed={d === day} onClick={() => setDate(d.date)}>{dayText(d.date)}</button></td>
                      <td>{d.first_at && d.last_at ? `${clock(d.first_at, d.date)}~${clock(d.last_at, d.date)}` : '-'}</td><td>{d.name}</td><td>{d.visitors ?? '모름'}</td><td>{d.kakao}</td><td>{d.browser}</td><td>{d.players}</td><td>{sum(d)} ({percent(sum(d), d.players)})</td><td>{d.gave_up}</td><td>{average(d)}</td><td>{d.best}명</td>
                    </tr>
                  ))}
                </tbody>
              </table></div>
            </section>
            {day && <Report date={day.date} adminKey={key} stamp={stats} />}
            {day && <Rounds day={day} />}
            {day && <Detail day={day} />}
            <Notes adminKey={key} />
            <section className="leaf">
              <h2>다가올 인물</h2>
              <details>
                <summary>{stats.upcoming.length}일치 펼쳐 보기</summary>
                <table className="days"><tbody>
                  {stats.upcoming.map((u) => <tr key={u.date}><td>{dayText(u.date)}</td><td>{u.name}</td></tr>)}
                </tbody></table>
              </details>
            </section>
          </>
        )}
      </div></main>
    </>
  )
}
