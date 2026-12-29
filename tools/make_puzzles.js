// 날짜별 정답 순서를 섞어 SQL로 만든다: node tools/make_puzzles.js 시작일(YYYY-MM-DD) [출력=private/daily_puzzle.sql]
// 정답이 새지 않게 출력은 private/(gitignore)에만 두고, 화면에는 순서를 찍지 않는다. 고정 시드도 쓰지 않는다.
const fs = require('fs'), path = require('path'), { randomInt } = require('crypto');
const R = p => path.join(__dirname, '..', p);
const [start, out = R('private/daily_puzzle.sql')] = process.argv.slice(2);
if (!/^\d{4}-\d\d-\d\d$/.test(start || '') || isNaN(Date.parse(start))) throw Error('시작일을 YYYY-MM-DD로 넣어 주세요');
if (fs.existsSync(out)) throw Error(`${out} 이 이미 있습니다. 정답 순서를 덮어쓰지 않습니다`);
const shuffle = a => { for (let i = a.length - 1; i > 0; i--) { const j = randomInt(i + 1); [a[i], a[j]] = [a[j], a[i]] } return a };
const ids = JSON.parse(fs.readFileSync(R('content/figures.json'), 'utf8')).map(f => f.id);
const drawn = id => fs.existsSync(R(`assets/portraits/${id}.png`));
// 도트 이미지가 있는 인물부터 낸다
const order = [...shuffle(ids.filter(drawn)), ...shuffle(ids.filter(id => !drawn(id)))];
const day = i => new Date(Date.parse(start) + i * 864e5).toISOString().slice(0, 10);
fs.mkdirSync(path.dirname(out), { recursive: true });
fs.writeFileSync(out, 'INSERT INTO daily_puzzle (date, figure_id) VALUES\n' + order.map((id, i) => `('${day(i)}','${id}')`).join(',\n') + ';\n');
console.log(`${order.length}일치(${day(0)}~${day(order.length - 1)}), 앞 ${ids.filter(drawn).length}일은 도트 이미지 있는 인물 → ${out}`);
