// 같은 와이파이의 휴대폰에서 연습판을 열게 해 준다. 먼저 npm run build 뒤 npm run dev:api를 켜 둔다.
// 사용: node tools/practice.js [포트=8080]
// wrangler를 직접 열면 /cdn-cgi의 개발 도구(로컬 DB 조회)까지 보이므로 화면과 API만 넘겨 준다.
const http = require('http'), os = require('os');
const port = Number(process.argv[2]) || 8080;

http.createServer((req, res) => {
  const { pathname } = new URL(req.url, 'http://x');
  if (!/^\/($|index\.html$|og\.png$|assets\/|api\/)/.test(pathname)) return res.writeHead(404).end();
  const up = http.request({ host: '127.0.0.1', port: 8787, method: req.method, path: req.url, headers: req.headers }, (r) => {
    res.writeHead(r.statusCode, r.headers);
    r.pipe(res);
  });
  up.on('error', () => (res.headersSent ? res.destroy() : res.writeHead(502).end('npm run dev:api를 먼저 켜 주세요')));
  req.pipe(up);
}).listen(port, '0.0.0.0', () => {
  for (const [name, list] of Object.entries(os.networkInterfaces()))
    for (const a of list) if (a.family === 'IPv4' && !a.internal) console.log(`${name}: http://${a.address}:${port}`);
});
