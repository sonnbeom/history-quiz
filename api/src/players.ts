import type { Via } from './types'

/** 관리자가 뺀 브라우저를 거르는 조건 */
export const COUNTED = 'player_id NOT IN (SELECT player_id FROM players WHERE excluded = 1)'

/** 카카오톡 안에서 열린 창은 브라우저 이름에 KAKAOTALK이 들어 있다. */
export const viaOf = (userAgent: string | undefined): Via => (/KAKAOTALK/i.test(userAgent ?? '') ? 'kakao' : 'browser')

/** 어디로 들어왔는지 처음 한 번만 적는다. 쿠키가 브라우저마다 달라서 바뀔 일이 없다. */
export const rememberPlayer = (db: D1Database, player: string, via: Via) =>
  db.prepare('INSERT INTO players (player_id, via) VALUES (?, ?) ON CONFLICT DO UPDATE SET via = excluded.via WHERE players.via IS NULL').bind(player, via)

/** 검색 로봇 등은 접속으로 세지 않는다. Cubot은 휴대폰 이름이다. */
const ROBOT = /(?<!cu)bot|crawl|spider|slurp|yeti|headless/i

export const isRobot = (userAgent: string | undefined) => !userAgent || ROBOT.test(userAgent)

/** 놀이 화면을 연 것을 하루 한 번 적는다. 못 적어도 놀이는 막지 않는다. */
export async function saveVisit(db: D1Database, player: string, date: string, userAgent: string | undefined) {
  if (isRobot(userAgent)) return
  try {
    await db.batch([
      db.prepare('INSERT INTO visits (date, player_id) VALUES (?, ?) ON CONFLICT DO NOTHING').bind(date, player),
      rememberPlayer(db, player, viaOf(userAgent)),
    ])
  } catch (e) {
    console.error(e)
  }
}

export async function isExcluded(db: D1Database, player: string | null) {
  return !!player && !!(await db.prepare('SELECT 1 AS ok FROM players WHERE player_id = ? AND excluded = 1').bind(player).first())
}

/** 관리자 현황에서 빼거나 다시 넣는다. 아직 놀지 않은 브라우저도 미리 뺄 수 있다. */
export async function setExcluded(db: D1Database, player: string, via: Via, on: boolean) {
  await db.batch([
    rememberPlayer(db, player, via),
    db.prepare('UPDATE players SET excluded = ? WHERE player_id = ?').bind(on ? 1 : 0, player),
  ])
}
