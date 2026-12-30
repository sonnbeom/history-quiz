import { useState } from 'react'
import type { GameState, Scored } from './api'
import { byId, portrait } from './figures'
import { heat } from './format'

function Row({ item, no, fresh }: { item: Scored; no?: number; fresh?: boolean }) {
  const { rank } = item
  const width = rank == null ? 100 : Math.max(3, ((119 - rank) / 118) * 100)
  return (
    <tr className={fresh ? 'new' : undefined}>
      <td>{no}</td>
      <td><div className="n"><img className="face" src={portrait(item.figure_id)} alt="" />{byId.get(item.figure_id)?.name}</div></td>
      <td>{item.score.toFixed(1)}</td>
      <td><div className={`bar ${heat(rank)}`}><i style={{ width: `${width}%` }} /><span>{rank == null ? '맞혔소!' : `${rank}위`}</span></div></td>
    </tr>
  )
}

interface Props {
  state: GameState
  /** 전체 순위. 있으면 낸 이름 대신 보여 준다. */
  all: Scored[] | null
  busy: boolean
  onReveal: () => void
}

export function Tries({ state, all, busy, onReveal }: Props) {
  const { attempts } = state
  const [askedAt, setAskedAt] = useState(-1)
  const sure = askedAt === attempts.length // 새 이름을 내면 확인 단계는 처음으로 돌아간다
  const last = attempts.at(-1)
  const rest = attempts.slice(0, -1).sort((a, b) => b.score - a.score)
  const no = new Map(attempts.map((a) => [a.figure_id, a.no]))

  return (
    <section className="leaf" id="tries">
      <h2>{all ? '모든 순위' : '댄 이름'}</h2>
      <table>
        <thead><tr><th>#</th><th>이름</th><th>닮음</th><th>순위</th></tr></thead>
        <tbody>
          {all ? (
            all.map((r) => <Row key={r.figure_id} item={r} no={no.get(r.figure_id)} fresh={no.has(r.figure_id)} />)
          ) : last ? (
            <>
              <Row key={last.figure_id} item={last} no={last.no} fresh />
              {rest.map((a) => <Row key={a.figure_id} item={a} no={a.no} />)}
            </>
          ) : (
            <tr><td colSpan={4} className="empty">아직 댄 이름이 없소. 떠오르는 인물부터 대어 보시오.</td></tr>
          )}
        </tbody>
      </table>
      {state.status === 'playing' && (
        <div className="under">
          {!state.can_reveal ? (
            <p>{5 - attempts.length}번 더 틀리면 정체를 물을 수 있소.</p>
          ) : sure ? (
            <>
              <p>정체를 들으면 오늘 놀이는 끝나오.</p>
              <button className="go" disabled={busy} onClick={onReveal}>정답 보겠소</button>
              <button onClick={() => setAskedAt(-1)}>더 풀겠소</button>
            </>
          ) : (
            <button onClick={() => setAskedAt(attempts.length)}>모르겠소, 알려 주시오</button>
          )}
        </div>
      )}
    </section>
  )
}
