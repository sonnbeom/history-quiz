import type { Via } from './types'

/** 카카오톡 안에서 열린 창은 브라우저 이름에 KAKAOTALK이 들어 있다. */
export const viaOf = (userAgent: string | undefined): Via => (/KAKAOTALK/i.test(userAgent ?? '') ? 'kakao' : 'browser')

/** 어디로 들어왔는지 처음 한 번만 적는다. 쿠키가 브라우저마다 달라서 바뀔 일이 없다. */
export const rememberPlayer = (db: D1Database, player: string, via: Via) =>
  db.prepare('INSERT INTO players (player_id, via) VALUES (?, ?) ON CONFLICT DO UPDATE SET via = excluded.via WHERE players.via IS NULL').bind(player, via)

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
