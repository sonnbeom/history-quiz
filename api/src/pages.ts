// Cloudflare Pages용 입구. Pages 프로젝트 nwisio에 올린다(주소 nwisio.com).
// 정적 파일은 _routes.json 때문에 여기까지 오지 않지만, 오더라도 그대로 넘긴다.
import app from './index'

interface Env {
  DB: D1Database
  ADMIN_KEY?: string
  ASSETS: Fetcher
}

export default {
  fetch(request, env, ctx) {
    return new URL(request.url).pathname.startsWith('/api/') ? app.fetch(request, env, ctx) : env.ASSETS.fetch(request)
  },
} satisfies ExportedHandler<Env>
