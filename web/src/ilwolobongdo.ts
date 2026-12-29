// 도트 일월오봉도. 확정 시안(design/mockup.template.html)의 그림 코드를 그대로 옮겼다.
const P = 3 // 도트 하나의 화면 크기(px)

export function paintBg(cv: HTMLCanvasElement) {
 const W=cv.width=Math.ceil(cv.clientWidth/P),H=cv.height=90,x=cv.getContext('2d')!,c=W>>1,b=(k:string,X:number,Y:number,w=1,h=1)=>{x.fillStyle=k;x.fillRect(Math.round(X),Math.round(Y),w,h)};
 ['#24477c','#2e568e','#3b689f','#4f7cae','#6a93bd'].forEach((k,i)=>b(k,0,i*14,W,30));
 const disc=(X:number,Y:number,r:number,k:string,l:string)=>{for(let j=-r;j<=r;j++)for(let i=-r;i<=r;i++){const d=i*i+j*j;if(d<=r*r+r*.6)b(d>(r-1.5)**2?l:k,X+i,Y+j)}};
 const st=Math.max(25,Math.min(62,W*.15));
 const sy=W>210?15:34,sx=W>210?st*1.45:st*2.05;disc(c+sx,sy,8,'#d43a24','#f2b63a');disc(c-sx,sy,8,'#f6f4ea','#c9d6e6');
 const peak=(X:number,w:number,top:number,g:string)=>{for(let i=-w;i<=w;i++){const t=Math.abs(i)/w,y0=Math.round(top+(80-top)*(t**2.6)+((i*7+99)%5===0?1:0));for(let y=y0;y<80;y++){const d=y-y0,v=(y-top)/(80-top),q=(d+Math.abs(i))%13;
  let k=v<.3?'#2f66ad':v<.5?'#2f7f8a':g;if(i>w*.25)k=v<.3?'#24508c':v<.5?'#256773':'#22624f';if(q===0&&d>3)k=i>w*.25?'#1c4f52':'#54a583';if(d<1)k='#f0d58a';b(k,X+i,y)}}};
 for(let i=-6;i<=6;i++)if(Math.abs(i)>2)peak(c+i*st*.92,st*.62,42+(i&1)*7,'#2c7a62');
 peak(c-st*1.75,st*.72,37,'#2c7a62');peak(c+st*1.75,st*.72,37,'#2c7a62');peak(c-st*.95,st*.74,24,'#318468');peak(c+st*.95,st*.74,24,'#318468');peak(c,st*.86,7,'#358c6e');
 for(const s of[-1,1]){const X=c+s*st*1.36;for(let y=50;y<80;y++){b('#e8f0f5',X-1,y,3);b(y%4?'#a9c8de':'#fff',X+(y%3)-1,y)}}
 for(let r=0;r<4;r++)for(let i=-8;i<W+8;i+=12){const X=i+(r%2)*6,Y=78+r*4;for(let a=-6;a<=6;a++){const h=Math.round(Math.sqrt(36-a*a)*.75);b('#1f4a80',X+a,Y+5-h,1,14);b('#eef4f6',X+a,Y+5-h);if(Math.abs(a)<4)b('#6f9cc6',X+a,Y+8-h)}}
 if(W>210)for(const s of[-1,1]){const X=s<0?Math.max(20,c-st*2.8):Math.min(W-21,c+st*2.8);
  for(let y=20;y<84;y++){const o=Math.round(Math.sin(y/13)*3*s),w=y>60?6:y>40?5:4;b(y%6<2?'#7e2d1e':'#a8432c',X+o,y,w);b('#c9634a',X+o,y)}
  for(let k=0;k<11;k++){b('#a8432c',X+2-s*k,44-k/2,2,2);b('#a8432c',X+2+s*k,34-k/2,2,2)}
  for(const[a,y,r]of[[-5,17,7],[6,15,7],[0,10,8],[-s*13,37,6],[-s*6,34,6],[s*14,27,6],[s*7,24,6]] as [number,number,number][])for(let v=-r;v<=r*.5;v++)for(let u=-r-2;u<=r+2;u++){const d=(u/(r+2))**2+(v/r)**2;if(d<1)b(d>.78&&v<0?'#6fb36f':v<-r*.25?'#3f8f5c':v<r*.2?'#2d7349':'#1d5238',X+2+a+u,y+v)}}
}
