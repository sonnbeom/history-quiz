// 화면(web/dist)과 API를 Pages가 받는 모양으로 pages/dist에 모은다. 먼저 npm run build가 필요하다.
// _worker.js에는 힌트와 점수표가 들어 있다. web/dist에 두면 정적 파일로 공개될 수 있어 폴더를 나눴다.
const fs = require('fs'), path = require('path'), { buildSync } = require('esbuild');
const R = p => path.join(__dirname, '..', p), out = R('pages/dist');
fs.rmSync(out, { recursive: true, force: true });
fs.cpSync(R('web/dist'), out, { recursive: true });
buildSync({ entryPoints: [R('api/src/pages.ts')], outfile: path.join(out, '_worker.js'), bundle: true, format: 'esm', target: 'es2023', charset: 'utf8', legalComments: 'none' });
fs.writeFileSync(path.join(out, '_routes.json'), JSON.stringify({ version: 1, include: ['/api/*'], exclude: [] }));
