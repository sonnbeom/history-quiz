import { readFileSync } from 'node:fs'
import react from '@vitejs/plugin-react'
import { defineConfig, type Plugin } from 'vite'

/** 자동완성용 id·이름·별칭만 번들에 넣는다. 나머지 인물 정보와 힌트는 서버에만 둔다. */
function names(): Plugin {
  const id = 'virtual:names'
  const file = new URL('../content/figures.json', import.meta.url)
  return {
    name: 'names',
    resolveId: (s) => (s === id ? '\0' + id : undefined),
    load(s) {
      if (s !== '\0' + id) return
      const all = JSON.parse(readFileSync(file, 'utf8')) as { id: string; name: string; aliases: string[] }[]
      return `export default ${JSON.stringify(all.map(({ id, name, aliases }) => ({ id, name, aliases })))}`
    },
  }
}

export default defineConfig({
  plugins: [react(), names()],
  build: { assetsInlineLimit: 0 },
  server: { proxy: { '/api': 'http://localhost:8787' }, fs: { allow: ['..'] } },
})
