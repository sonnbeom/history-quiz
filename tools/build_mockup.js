// 화면 시안에 실제 데이터를 넣는다: node tools/build_mockup.js 출력.html [정답 id]
const fs=require('fs'),path=require('path'),R=p=>path.join(__dirname,'..',p),J=p=>JSON.parse(fs.readFileSync(R(p),'utf8'));
const [out,ans='sejo']=process.argv.slice(2);
const raw=J('content/figures.json'),figs=Array.isArray(raw)?raw:(raw.figures||Object.values(raw)),S=J('ml/scores.json');
const row=S.scores[S.ids.indexOf(ans)],a=figs.find(f=>f.id===ans);
const pics={};for(const f of figs){const p=R(`assets/portraits/${f.id}.png`);if(fs.existsSync(p))pics[f.id]='data:image/png;base64,'+fs.readFileSync(p).toString('base64')}
const y=n=>n==null?'?':n<0?`기원전 ${-n}년`:`${n}년`,p=a.active_period;
const D={figures:figs.map(f=>({id:f.id,name:f.name,al:f.aliases||[],s:row[S.ids.indexOf(f.id)]})),pics,sample:['gim-gu','jeongjo'],
 answer:{id:a.id,aliases:a.aliases,state:a.state,period:`${y(p.start)}~${y(p.end)}${p.approx?' 무렵':''}`,achievements:a.achievements,sources:a.sources,hints:J('content/hints.json')[ans].map(h=>h.text)}};
fs.writeFileSync(out,fs.readFileSync(R('design/mockup.template.html'),'utf8').replace('/*DATA*/null',()=>JSON.stringify(D).replace(/</g,'\\u003c')));
console.log(figs.length,'명, 이미지',Object.keys(pics).length,D.figures.filter(f=>D.sample.includes(f.id)).map(f=>f.name+f.s).join(' '));
