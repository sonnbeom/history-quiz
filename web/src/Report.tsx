import { useEffect, useState } from 'react'
import type { AdminPerson, AdminReport, AdminStep } from '../../api/src/types'
import { dayText } from './format'

const ACTIONS: [AdminStep['kind'], string][] = [
  ['open', '화면 열기'], ['next', '다음 인물에 도전하기'], ['share', '소문내기'], ['save', '그림 간직하기'],
  ['ranking', '모든 순위 보기'], ['source', '출처 열기'], ['notes', '한마디 창 열기'], ['rules', '노는 법 보기'], ['gave_up', '포기'],
]
const LABEL = new Map(ACTIONS)
const VIA = { kakao: '카톡', browser: '브라우저' }

const kst = (at: string) => new Date(Date.parse(at) + 9 * 3_600_000).toISOString()
/** 자정을 넘긴 것은 표시한다. */
export const clock = (at: string, date: string) => (kst(at).slice(0, 10) > date ? '다음 날 ' : '') + kst(at).slice(11, 16)

function what(s: AdminStep) {
  if (s.kind === 'right') return `${s.round}번째 인물: ${s.name} (맞힘)`
  if (s.kind === 'wrong') return `${s.round}번째 인물: ${s.name}`
  if (s.kind === 'failed') return `${s.round}번째 인물을 못 맞힘`
  return s.kind === 'gave_up' ? `${s.round}번째 인물 포기` : LABEL.get(s.kind)
}

function ending(p: AdminPerson) {
  if (p.state === 'looked') return '구경만 함'
  return p.state === 'midway' ? `${p.round}번째 인물을 풀다가 멈춤` : `${p.round}번째 인물까지 마침`
}

export function Report({ date, adminKey, stamp }: { date: string; adminKey: string; stamp: unknown }) {
  const [r, setR] = useState<AdminReport | null>(null)
  const [error, setError] = useState(false)
  useEffect(() => {
    let old = false
    setError(false)
    fetch(`/api/admin/report?date=${date}`, { headers: { authorization: `Bearer ${encodeURIComponent(adminKey)}` } })
      .then((res) => (res.ok ? res.json() : Promise.reject()))
      .then((v) => { if (!old) setR(v as AdminReport) }, () => { if (!old) setError(true) })
    return () => { old = true }
  }, [date, adminKey, stamp])

  if (error) return <section className="leaf"><p role="alert">반응을 불러오지 못했습니다. 새로고침을 눌러 주세요.</p></section>
  if (r?.date !== date) return <section className="leaf"><p role="status">반응을 불러오는 중입니다.</p></section>

  const busy = r.hours.flatMap((n, h) => (n ? [h] : []))
  const max = Math.max(1, ...r.hours)
  const funnel: [string, number][] = [['들어옴', r.came], ['이름을 내거나 포기', r.played], ['첫 인물을 마침', r.first_done], ['둘째 인물에 도전', r.second], ['소문내기 누름', r.actions.share?.people ?? 0]]
  return (
    <>
      <section className="leaf">
        <h2>{dayText(date)} 어디까지 했나</h2>
        <table className="dist"><tbody>
          {funnel.map(([label, n]) => (
            <tr key={label}><th scope="row">{label}</th><td><i style={{ width: `${(n / Math.max(1, r.came)) * 100}%` }} /></td><td>{n}명</td></tr>
          ))}
        </tbody></table>
        <p className="src">푼 사람이 머문 시간은 {r.minutes == null ? '아직 모릅니다' : `가운데값으로 ${r.minutes < 1 ? '1분 미만' : `${Math.round(r.minutes)}분`}입니다`}(첫 행동부터 마지막 행동까지). 2026년 12월 31일 전에는 푼 것만 남아 있어 구경한 사람과 버튼 누른 것은 빠져 있습니다.</p>
      </section>
      <section className="leaf">
        <h2>{dayText(date)} 몇 시에 왔나</h2>
        {!busy.length ? <p>아직 기록이 없습니다.</p> : (
          <table className="dist"><tbody>
            {r.hours.map((n, h) => h >= busy[0]! && h <= busy.at(-1)! && (
              <tr key={h}><th scope="row">{h}시</th><td><i style={{ width: `${(n / max) * 100}%` }} /></td><td>{n}명</td></tr>
            ))}
          </tbody></table>
        )}
      </section>
      <section className="leaf">
        <h2>{dayText(date)} 무엇을 눌렀나</h2>
        <table className="days">
          <thead><tr><th>행동</th><th>사람</th><th>횟수</th></tr></thead>
          <tbody>{ACTIONS.map(([kind, label]) => <tr key={kind}><td>{label}</td><td>{r.actions[kind]?.people ?? 0}명</td><td>{r.actions[kind]?.times ?? 0}번</td></tr>)}</tbody>
        </table>
      </section>
      <section className="leaf">
        <h2>{dayText(date)} 누구와 헷갈렸나</h2>
        <ul className="notes">
          {r.wrong.map((w) => <li key={w.round}><b>{w.round}. {w.name}</b><p>{w.names.map((n) => `${n.name} ${n.people}명`).join(', ') || '틀린 이름 없음'}</p></li>)}
        </ul>
      </section>
      <section className="leaf">
        <h2>{dayText(date)} 한 사람씩 보기</h2>
        <p className="src">번호는 처음 온 차례이고, 다른 날 다시 와도 같습니다. 누구인지는 알 수 없습니다.</p>
        {r.people.map((p) => (
          <details key={p.no}>
            <summary>손님 {p.no} · {p.steps.length ? `${clock(p.steps[0]!.at, date)}~${clock(p.steps.at(-1)!.at, date)}` : '시각 모름'} · {p.via ? VIA[p.via] : '경로 모름'} · {p.solved}명 맞힘 · {ending(p)}</summary>
            <ol className="steps">{p.steps.map((s, i) => <li key={i}><time>{clock(s.at, date)}</time> {what(s)}</li>)}</ol>
          </details>
        ))}
      </section>
    </>
  )
}
