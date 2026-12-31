import { useState } from 'react'
import type { AdminDay, AdminPerson, AdminReport, AdminStep, Level } from '../../api/src/types'

const ACTIONS: [AdminStep['kind'], string][] = [
  ['next', '다음 인물 도전'], ['ranking', '모든 순위 보기'], ['share', '소문내기'], ['save', '그림 간직하기'],
  ['source', '출처 열기'], ['notes', '한마디 창 열기'], ['rules', '노는 법 보기'], ['gave_up', '포기'],
]
const LABEL = new Map<AdminStep['kind'], string>([...ACTIONS, ['open', '화면 열기']])
const LEVEL: Record<Level, string> = { easy: '쉬웠소', fit: '알맞소', hard: '어려웠소' }
const SOURCE: Record<string, string> = { share: '소문내기 링크', kakao: '카톡 (그냥 보낸 링크)', direct: '주소로 바로', naver: '네이버', google: '구글', daum: '다음', other: '그 밖' }
const sourceName = (s: string | null | undefined) => (s ? (SOURCE[s] ?? s) : '모름')
const wait = (s: number | null) => (s == null ? '-' : s < 60 ? `${Math.round(s)}초` : `${Math.floor(s / 60)}분 ${Math.round(s % 60)}초`)
const VIA = { kakao: '카톡', browser: '브라우저' }

export const percent = (n: number, all: number) => (all ? `${Math.round((n / all) * 100)}%` : '-')
const kst = (at: string) => new Date(Date.parse(at) + 9 * 3_600_000).toISOString()
/** 자정을 넘긴 것은 표시한다. */
export const clock = (at: string, date: string) => (kst(at).slice(0, 10) > date ? '다음 날 ' : '') + kst(at).slice(11, 16)

/** 눈금은 정수로 네 칸 이하 */
function scale(max: number) {
  let step = 1
  for (const s of [1, 2, 5, 10, 20, 50, 100, 200, 500, 1000, 2000, 5000]) if (max / (step = s) <= 4) break
  const top = Math.max(1, Math.ceil(max / step)) * step
  return { top, ticks: Array.from({ length: top / step + 1 }, (_, i) => i * step) }
}

export interface Column { key: string; label: string; tip: string; values: number[]; on?: boolean }

/** 세로 막대. 한 칸에 값이 둘이면 나란히 세운다. */
export function Columns({ columns, name, className = '', onPick }: { columns: Column[]; name: string; className?: string; onPick?: (key: string) => void }) {
  const { top, ticks } = scale(Math.max(...columns.flatMap((c) => c.values), 0))
  const edge = (i: number) => (i < columns.length / 4 ? 'l' : i >= (columns.length * 3) / 4 ? 'r' : '')
  return (
    <div className={`plot ${className}`} role="group" aria-label={name}>
      {ticks.map((t) => <div key={t} className="line" style={{ bottom: `${(t / top) * 100}%` }}><span>{t}</span></div>)}
      <div className="cols">
        {columns.map((c, i) => {
          const inside = <>{c.values.map((v, j) => <i key={j} className={j ? 'b' : undefined} style={{ height: `${(v / top) * 100}%` }} />)}<small>{c.label}</small></>
          const common = { className: `col ${edge(i)}`, 'data-tip': c.tip, 'aria-label': c.tip }
          return onPick
            ? <button key={c.key} {...common} aria-pressed={!!c.on} onClick={() => onPick(c.key)}>{inside}</button>
            : <div key={c.key} {...common} role="img" tabIndex={0}>{inside}</div>
        })}
      </div>
    </div>
  )
}

function Bars({ rows, max }: { rows: { label: string; n: number; tip: string }[]; max: number }) {
  return (
    <dl className="bars">
      {rows.map((r) => (
        <div key={r.label} style={{ display: 'contents' }}>
          <dt>{r.label}</dt>
          <dd className="l" data-tip={r.tip} tabIndex={0}>{r.n > 0 && <i style={{ width: `calc((100% - 44px) * ${r.n / Math.max(1, max)})` }} />}{r.n}</dd>
        </div>
      ))}
    </dl>
  )
}

function what(s: AdminStep) {
  if (s.kind === 'right') return `${s.round}번째 인물: ${s.name} (맞힘)`
  if (s.kind === 'wrong') return `${s.round}번째 인물: ${s.name}`
  if (s.kind === 'failed') return `${s.round}번째 인물을 못 맞힘`
  if (s.kind === 'rate') return `${s.round}번째 인물 평가: ${LEVEL[s.name as Level]}`
  if (s.kind === 'open' && s.name) return `화면 열기 (${sourceName(s.name)})`
  return s.kind === 'gave_up' ? `${s.round}번째 인물 포기` : LABEL.get(s.kind)
}

function ending(p: AdminPerson) {
  if (p.state === 'looked') return '구경만 함'
  return p.state === 'midway' ? `${p.round}번째 인물을 풀다가 멈춤` : `${p.round}번째 인물까지 마침`
}

/** 고른 날의 숫자 타일 */
export function Tiles({ r, day }: { r: AdminReport; day: AdminDay }) {
  const first = day.rounds[0]
  const rated = r.ratings.reduce((s, x) => ({ easy: s.easy + x.easy, fit: s.fit + x.fit, hard: s.hard + x.hard }), { easy: 0, fit: 0, hard: 0 })
  const all = rated.easy + rated.fit + rated.hard
  const tiles: [string, string, string][] = [
    ['들어온 사람', day.visitors == null ? '모름' : `${day.visitors}명`, day.visitors == null ? '이날은 세지 않음' : `카톡 ${day.kakao}, 브라우저 ${day.browser}`],
    ['푼 사람', `${day.players}명`, day.visitors == null ? `이름 ${day.guesses}번 냄` : `들어온 사람의 ${percent(day.players, day.visitors)}`],
    ['첫 인물 정답률', percent(first?.solved ?? 0, first?.players ?? 0), `평균 ${first?.average?.toFixed(1) ?? '-'}번 만에`],
    ['둘째 인물 도전', `${r.second}명`, `첫 인물을 마친 사람의 ${percent(r.second, r.first_done)}`],
    ['머문 시간', r.minutes == null ? '-' : r.minutes < 1 ? '1분 미만' : `${Math.round(r.minutes)}분`, '푼 사람의 가운데값'],
    ['알맞소', percent(rated.fit, all), all ? `쉬웠소 ${rated.easy}, 어려웠소 ${rated.hard}` : '아직 답이 없음'],
  ]
  return <div className="tiles">{tiles.map(([label, value, sub]) => <div className="tile" key={label}><span>{label}</span><b>{value}</b><span>{sub}</span></div>)}</div>
}

function Hints({ r, day }: { r: AdminReport; day: AdminDay }) {
  const [round, setRound] = useState(0)
  const rounds = day.rounds.filter((x) => r.hints.some((h) => h.round === x.round))
  const now = rounds.some((x) => x.round === round) ? round : 0
  return (
    <section className="card w6">
      <h2>어느 힌트에서 막히나</h2>
      <label>인물 <select value={now} onChange={(e) => setRound(Number(e.target.value))}>
        <option value={0}>모두 합쳐서</option>
        {rounds.map((x) => <option key={x.round} value={x.round}>{x.round}. {x.name}</option>)}
      </select></label>
      <div className="scroll"><table>
        <thead><tr><th className="t">열린 힌트</th><th>본 사람</th><th>맞힘</th><th>포기·못 맞힘</th><th>떠남</th><th>이름 내기까지</th></tr></thead>
        <tbody>
          {[1, 2, 3, 4, 5].map((n) => {
            const h = r.hints.find((x) => x.round === now && x.hint === n)
            return <tr key={n}><td className="t">{n}개</td><td>{h?.seen ?? 0}</td><td>{h?.right ?? 0} ({percent(h?.right ?? 0, h?.seen ?? 0)})</td><td>{h?.gave_up ?? 0}</td><td>{h?.left ?? 0}</td><td>{wait(h?.seconds ?? null)}</td></tr>
          })}
        </tbody>
      </table></div>
      <p className="hint">{now ? '' : '한 사람이 인물 둘을 풀면 두 번 셉니다. '}떠남에는 아직 푸는 중인 사람도 들어갑니다. 시간은 힌트가 열린 뒤 이름을 내기까지의 가운데값입니다.</p>
    </section>
  )
}

/** 고른 날의 카드들 */
export function Cards({ r, day }: { r: AdminReport; day: AdminDay }) {
  const funnel: [string, number][] = [['들어옴', r.came], ['이름을 내거나 포기', r.played], ['첫 인물 마침', r.first_done], ['둘째 인물 도전', r.second]]
  const tries: [string, number][] = [
    ...[1, 2, 3, 4, 5].map((n): [string, number] => [`${n}번 만에`, day.solved.find((s) => s.tries === n)?.people ?? 0]),
    ['못 맞힘', day.gave_up],
    ['푸는 중', day.players - day.solved.reduce((s, x) => s + x.people, 0) - day.gave_up],
  ]
  const acts = ACTIONS.map(([kind, label]) => ({ label, n: r.actions[kind]?.people ?? 0, tip: `${label}: ${r.actions[kind]?.people ?? 0}명이 ${r.actions[kind]?.times ?? 0}번` }))
  return (
    <>
      <section className="card w6">
        <h2>몇 시에 왔나 (명)</h2>
        <Columns name="시간대별 사람 수" className="hours" columns={r.hours.map((n, h) => ({ key: `${h}`, label: h % 3 ? '' : `${h}시`, tip: `${h}시: ${n}명`, values: [n] }))} />
      </section>
      <section className="card w4">
        <h2>어디까지 했나 (명)</h2>
        <Bars max={r.came} rows={funnel.map(([label, n]) => ({ label, n, tip: `${label}: ${n}명 (${percent(n, r.came)})` }))} />
        {day.visitors == null && <p className="hint">이날은 구경만 한 사람을 세지 않아 푼 사람만 들어 있습니다.</p>}
      </section>
      <section className="card w4">
        <h2>무엇을 눌렀나 (명)</h2>
        <Bars max={Math.max(...acts.map((a) => a.n))} rows={acts} />
        {day.visitors == null && <p className="hint">이날은 포기 말고는 버튼을 기록하지 않았습니다.</p>}
      </section>
      <section className="card w4">
        <h2>첫 인물을 몇 번 만에 맞혔나 (명)</h2>
        <Bars max={Math.max(...tries.map(([, n]) => n))} rows={tries.map(([label, n]) => ({ label, n, tip: `${label}: ${n}명 (${percent(n, day.players)})` }))} />
      </section>
      <section className="card w6">
        <h2>어디서 왔나</h2>
        <div className="scroll"><table>
          <thead><tr><th className="t">온 길</th><th>사람</th><th>처음 온 사람</th><th>푼 사람</th><th>지금까지 처음 온 사람</th></tr></thead>
          <tbody>
            {r.sources.map((s) => <tr key={s.source ?? ''}><td className="t">{sourceName(s.source)}</td><td>{s.people}</td><td>{s.fresh}</td><td>{s.played} ({percent(s.played, s.people)})</td><td>{s.source ? s.total : '-'}</td></tr>)}
          </tbody>
        </table></div>
        <p className="hint">그날 처음 들어온 길로 셉니다. 앱에서 연 링크는 온 곳을 알려 주지 않아 "주소로 바로"에 섞일 수 있습니다. 2026년 12월 31일 이 기능을 넣기 전에 온 것은 모름입니다.</p>
      </section>
      <Hints r={r} day={day} />
      <section className="card w12">
        <h2>나온 인물</h2>
        <div className="scroll"><table>
          <thead><tr><th>차례</th><th className="t">인물</th><th>푼 사람</th><th>맞힘</th><th>못 맞힘</th><th>푸는 중</th><th>평균 시도</th><th>쉬웠소</th><th>알맞소</th><th>어려웠소</th><th className="t">자주 나온 오답</th></tr></thead>
          <tbody>
            {day.rounds.map((x) => {
              const rate = r.ratings.find((t) => t.round === x.round)
              const wrong = r.wrong.find((w) => w.round === x.round)?.names ?? []
              return (
                <tr key={x.round}>
                  <td>{x.round}</td><td className="t">{x.name}</td><td>{x.players}</td><td>{x.solved} ({percent(x.solved, x.players)})</td><td>{x.gave_up}</td><td>{x.players - x.solved - x.gave_up}</td><td>{x.average?.toFixed(1) ?? '-'}</td>
                  <td>{rate?.easy ?? 0}</td><td>{rate?.fit ?? 0}</td><td>{rate?.hard ?? 0}</td>
                  <td className="t wrapok">{wrong.map((n) => `${n.name} ${n.people}`).join(', ') || '-'}</td>
                </tr>
              )
            })}
          </tbody>
        </table></div>
      </section>
      <section className="card w8">
        <h2>한 사람씩 보기</h2>
        <p className="hint">번호는 처음 온 차례이고, 다른 날 다시 와도 같습니다. 누르면 한 일이 시간순으로 나옵니다.</p>
        <div className="people">
          {!r.people.length && <p>아직 아무도 오지 않았습니다.</p>}
          {r.people.map((p) => (
            <details key={p.no}>
              <summary><b>손님 {p.no}</b> {p.steps.length ? `${clock(p.steps[0]!.at, day.date)}~${clock(p.steps.at(-1)!.at, day.date)}` : '시각 모름'} · {p.via ? VIA[p.via] : '경로 모름'} · {p.solved}명 맞힘 · {ending(p)}</summary>
              <ol className="steps">{p.steps.map((s, i) => <li key={i}><time>{clock(s.at, day.date)}</time> {what(s)}</li>)}</ol>
            </details>
          ))}
        </div>
      </section>
    </>
  )
}
