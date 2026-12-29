// 512px만 받았을 때 64px 원본을 되살린다(8배 nearest 확대라 손실 없음).
// node tools/shrink_portrait.js 출력폴더 a_512.png [b_512.png ...]   → 출력폴더/a.png
const fs = require('fs'), path = require('path'), zlib = require('zlib');

function decode(fn) {
  const b = fs.readFileSync(fn);
  let o = 8, ihdr, idat = [], plte, trns;
  while (o < b.length) {
    const l = b.readUInt32BE(o), t = b.toString('ascii', o + 4, o + 8), d = b.slice(o + 8, o + 8 + l);
    if (t === 'IHDR') ihdr = d; else if (t === 'IDAT') idat.push(d); else if (t === 'PLTE') plte = d; else if (t === 'tRNS') trns = d;
    o += 12 + l;
  }
  const w = ihdr.readUInt32BE(0), h = ihdr.readUInt32BE(4), ct = ihdr[9], ch = { 0: 1, 2: 3, 3: 1, 4: 2, 6: 4 }[ct];
  const raw = zlib.inflateSync(Buffer.concat(idat)), st = w * ch, px = Buffer.alloc(h * st);
  let p = 0;
  for (let y = 0; y < h; y++) {
    const f = raw[p++];
    for (let x = 0; x < st; x++) {
      const a = x >= ch ? px[y * st + x - ch] : 0, up = y ? px[(y - 1) * st + x] : 0, c = (x >= ch && y) ? px[(y - 1) * st + x - ch] : 0;
      let v = raw[p++];
      if (f === 1) v += a; else if (f === 2) v += up; else if (f === 3) v += (a + up) >> 1;
      else if (f === 4) { const q = a + up - c, pa = Math.abs(q - a), pb = Math.abs(q - up), pc = Math.abs(q - c); v += (pa <= pb && pa <= pc) ? a : (pb <= pc ? up : c); }
      px[y * st + x] = v & 255;
    }
  }
  const rgba = Buffer.alloc(w * h * 4);
  for (let i = 0; i < w * h; i++) {
    let r, g, bl, al = 255;
    if (ct === 6) [r, g, bl, al] = px.slice(i * 4, i * 4 + 4);
    else if (ct === 2) [r, g, bl] = px.slice(i * 3, i * 3 + 3);
    else if (ct === 3) { const k = px[i]; [r, g, bl] = plte.slice(k * 3, k * 3 + 3); al = trns && k < trns.length ? trns[k] : 255; }
    else if (ct === 0) r = g = bl = px[i];
    else { r = g = bl = px[i * 2]; al = px[i * 2 + 1]; }
    rgba.set([r, g, bl, al], i * 4);
  }
  return { w, h, rgba };
}

function encode(rgba, w, h) {
  const raw = Buffer.alloc(h * (w * 4 + 1));
  for (let y = 0; y < h; y++) rgba.copy(raw, y * (w * 4 + 1) + 1, y * w * 4, (y + 1) * w * 4);
  const chunk = (t, d) => {
    const td = Buffer.concat([Buffer.from(t), d]), l = Buffer.alloc(4), c = Buffer.alloc(4);
    l.writeUInt32BE(d.length); c.writeUInt32BE(zlib.crc32(td));
    return Buffer.concat([l, td, c]);
  };
  const ihdr = Buffer.alloc(13);
  ihdr.writeUInt32BE(w, 0); ihdr.writeUInt32BE(h, 4); ihdr[8] = 8; ihdr[9] = 6;
  return Buffer.concat([Buffer.from([137, 80, 78, 71, 13, 10, 26, 10]), chunk('IHDR', ihdr), chunk('IDAT', zlib.deflateSync(raw, { level: 9 })), chunk('IEND', Buffer.alloc(0))]);
}

const [out, ...files] = process.argv.slice(2);
for (const f of files) {
  const { w, h, rgba } = decode(f);
  if (w !== 512 || h !== 512) throw new Error(f + ': 512x512가 아님');
  const small = Buffer.alloc(64 * 64 * 4);
  for (let y = 0; y < 512; y++) for (let x = 0; x < 512; x++) {
    const s = (y * 512 + x) * 4, d = ((y >> 3) * 64 + (x >> 3)) * 4;
    if (y % 8 === 0 && x % 8 === 0) rgba.copy(small, d, s, s + 4);
    else if (rgba.readUInt32BE(s) !== small.readUInt32BE(d)) throw new Error(`${f}: 8배 격자가 아님 (${x},${y})`);
  }
  const o = path.join(out, path.basename(f).replace(/_512\.png$/, '.png'));
  if (fs.existsSync(o)) throw new Error(o + ': 이미 있음');
  fs.writeFileSync(o, encode(small, 64, 64));
  console.log(o);
}
