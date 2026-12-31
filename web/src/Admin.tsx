import { useCallback, useEffect, useState, type FormEvent } from 'react'
import type { AdminMessage, AdminReport, AdminStats } from '../../api/src/types'
import './admin.css'
import { dayText } from './format'
import { Cards, clock, Columns, percent, Tiles } from './Report'

const KEY = 'nwisio-admin'
/** 날짜별 그래프에 보일 날 수 */
const TREND = 14
const short = (date: string) => `${Number(date.slice(5, 7))}/${Number(date.slice(8))}`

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
    <section className="card w4">
      <h2>받은 한마디</h2>
      {error && <p className="err" role="alert">{error}</p>}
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
  const [report, setReport] = useState<AdminReport | null>(null)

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

  const day = stats?.days.find((d) => d.date === date) ?? stats?.days[0]
  const picked = day?.date
  useEffect(() => {
    if (!stats || !picked) return
    let old = false
    fetch(`/api/admin/report?date=${picked}`, { headers: { authorization: `Bearer ${encodeURIComponent(key)}` } })
      .then((res) => (res.ok ? res.json() : Promise.reject()))
      .then((r) => { if (!old) setReport(r as AdminReport) }, () => { if (!old) setError('그날의 반응을 불러오지 못했습니다. 새로고침을 눌러 주세요.') })
    return () => { old = true }
  }, [stats, picked, key])

  if (!stats || !day)
    return (
      <div className="dash">
        <section className="card login">
          <h1>뉘시오 대시보드</h1>
          {error && <p className="err" role="alert">{error}</p>}
          <label htmlFor="key">관리자 열쇠</label>
          <form onSubmit={submit}>
            <input id="key" type="password" autoComplete="current-password" value={text} onChange={(e) => setText(e.target.value)} />
            <button>들어가기</button>
          </form>
        </section>
      </div>
    )

  // 날짜를 바꾸는 동안에는 앞 날짜의 숫자를 흐리게 두고, 짝이 맞는 날짜와 함께 그린다.
  const shown = stats.days.find((d) => d.date === report?.date)
  return (
    <div className="dash">
      <div className="top">
        <h1>뉘시오 대시보드</h1>
        <label>날짜
          <select value={day.date} onChange={(e) => setDate(e.target.value)}>
            {stats.days.map((d) => <option key={d.date} value={d.date}>{dayText(d.date)}{d.date === stats.today ? ' 오늘' : ''}</option>)}
          </select>
        </label>
        <button onClick={() => void load(key)}>새로고침</button>
        <button aria-pressed={stats.me_excluded} title="이 브라우저로 들어오거나 푼 것을, 전 기록까지 집계에서 뺍니다" onClick={() => void toggleMe()}>{stats.me_excluded ? '이 기기 다시 넣기' : '이 기기는 빼기'}</button>
        <button onClick={leave}>나가기</button>
      </div>
      {error && <p className="err" role="alert">{error}</p>}
      <div className={shown === day ? undefined : 'stale'}>
        {report && shown ? <Tiles r={report} day={shown} /> : <p role="status">불러오는 중입니다.</p>}
      </div>
      <div className="totals">
        <span>지금까지 들어온 사람 <b>{stats.visitors}명</b></span>
        <span>푼 사람 <b>{stats.players}명</b></span>
        <span>이틀 이상 푼 사람 <b>{stats.returned}명</b> ({percent(stats.returned, stats.players)})</span>
        <span>카톡 <b>{stats.kakao}명</b>, 브라우저 <b>{stats.browser}명</b>, 모름 <b>{stats.visitors - stats.kakao - stats.browser}명</b></span>
        <span>이 기기는 <b>{stats.me_excluded ? '집계에서 빠짐' : '집계에 들어감'}</b></span>
      </div>
      <div className={`grid ${shown === day ? '' : 'stale'}`}>
        <section className="card w6">
          <h2>날짜별 사람 수 (명)</h2>
          <div className="legend"><span><i />푼 사람</span><span><i className="b" />들어온 사람</span></div>
          <Columns name="날짜별 사람 수" onPick={setDate} columns={stats.days.slice(0, TREND).reverse().map((d, i, list) => ({
            key: d.date, label: (list.length - 1 - i) % 2 ? '' : short(d.date), on: d === day, values: [d.players, d.visitors ?? 0],
            tip: `${dayText(d.date)}\n푼 사람 ${d.players}명\n들어온 사람 ${d.visitors == null ? '모름' : `${d.visitors}명`}`,
          }))} />
        </section>
        {report && shown && <Cards r={report} day={shown} />}
        <Notes adminKey={key} />
        <section className="card w8">
          <h2>날짜별 표</h2>
          <div className="scroll"><table>
            <thead><tr><th className="t">날짜</th><th className="t">첫 행동~마지막 행동</th><th className="t">첫 인물</th><th>들어온 사람</th><th>카톡</th><th>브라우저</th><th>푼 사람</th><th>첫 인물 맞힘</th><th>나온 인물</th><th>최다 맞힘</th></tr></thead>
            <tbody>
              {stats.days.map((d) => (
                <tr key={d.date} className={d === day ? 'on' : undefined}>
                  <td className="t"><button aria-pressed={d === day} onClick={() => setDate(d.date)}>{dayText(d.date)}</button></td>
                  <td className="t">{d.first_at && d.last_at ? `${clock(d.first_at, d.date)}~${clock(d.last_at, d.date)}` : '-'}</td>
                  <td className="t">{d.name}</td><td>{d.visitors ?? '모름'}</td><td>{d.kakao}</td><td>{d.browser}</td><td>{d.players}</td>
                  <td>{d.rounds[0]?.solved ?? 0} ({percent(d.rounds[0]?.solved ?? 0, d.players)})</td><td>{d.rounds.length}명</td><td>{d.best}명</td>
                </tr>
              ))}
            </tbody>
          </table></div>
        </section>
        <section className="card w8">
          <h2>다시 오나</h2>
          <div className="scroll"><table>
            <thead><tr><th className="t">처음 온 날</th><th>처음 온 사람</th><th>다음 날 다시 옴</th><th>7일 안에 다시 옴</th></tr></thead>
            <tbody>
              {stats.days.filter((d) => d.fresh).map((d) => (
                <tr key={d.date} className={d === day ? 'on' : undefined}>
                  <td className="t">{dayText(d.date)}</td><td>{d.fresh}</td>
                  <td>{d.next_day == null ? '아직' : `${d.next_day} (${percent(d.next_day, d.fresh)})`}</td>
                  <td>{d.in_week == null ? '아직' : `${d.in_week} (${percent(d.in_week, d.fresh)})`}{d.in_week != null && Date.parse(stats.today) - Date.parse(d.date) <= 7 * 86_400_000 && ' 세는 중'}</td>
                </tr>
              ))}
            </tbody>
          </table></div>
          <p className="hint">같은 브라우저로 다시 온 사람만 압니다. 다른 기기로 오거나 쿠키를 지우면 처음 온 사람이 됩니다.</p>
        </section>
        <section className="card w4">
          <h2>다가올 인물</h2>
          <p className="hint">{stats.last_puzzle ? `${dayText(stats.last_puzzle)}까지 ${stats.upcoming.length}일치가 있습니다.` : '준비된 문제가 없습니다.'}</p>
          <details>
            <summary>펼쳐 보기</summary>
            <table><tbody>{stats.upcoming.map((u) => <tr key={u.date}><td className="t">{dayText(u.date)}</td><td>{u.name}</td></tr>)}</tbody></table>
          </details>
        </section>
        <section className="card w12">
          <h2>숫자 읽는 법</h2>
          <p className="hint">사람 수는 브라우저 수입니다. 같은 브라우저로 여러 번 와도 한 명이고, 다른 기기나 브라우저로 오면 따로 셉니다. 들어온 사람은 놀이 화면을 연 사람, 푼 사람은 이름을 하나라도 내거나 포기한 사람입니다. 구경만 한 사람과 버튼 누른 것은 2026년 12월 31일부터 셉니다. 카톡 링크를 크롬이나 사파리로 연 사람은 브라우저에 듭니다. "이 기기는 빼기"는 지금 연 브라우저만 바꾸니 휴대폰과 카카오톡 안에서도 각각 눌러 주세요.</p>
        </section>
      </div>
    </div>
  )
}
