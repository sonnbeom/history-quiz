import names from 'virtual:names'

export interface Name { id: string; name: string; aliases: string[] }
export const FIGURES: Name[] = names
export const byId = new Map(FIGURES.map((f) => [f.id, f]))

const urls = import.meta.glob<string>('../../assets/portraits/*.png', { eager: true, query: '?url', import: 'default' })
const portraits = new Map(Object.entries(urls).map(([path, url]) => [path.split('/').pop()!.replace('.png', ''), url]))

// 도트 이미지가 없는 인물과 아직 안 밝혀진 정답에 쓰는 갓 쓴 그림자
type Box = [number, number, number, number]
function shade(){const c=document.createElement('canvas');c.width=c.height=64;const x=c.getContext('2d')!;
 const r=(k:string,a:number[][])=>{x.fillStyle=k;for(const[X,Y,W,H]of a as Box[])x.fillRect(X,Y,W,H)};
 const body:Box[]=[[24,2,16,2],[22,4,20,9],[11,13,42,2],[7,15,50,3],[11,18,42,1],[16,19,32,17],[13,24,38,7],[18,36,28,2],[14,38,36,15],[11,41,42,11],[13,53,38,4],[20,57,9,4],[35,57,9,4]];
 r('#e9e6da',body.map(([X,Y,W,H])=>[X-1,Y-1,W+2,H+2]));r('#1b1d24',body);r('#343947',[[24,5,3,8],[18,21,3,14],[13,42,3,10]]);
 r('#e9b12f',[[28,23,8,3],[35,25,3,5],[31,29,5,3],[31,31,3,2],[31,34,3,3]]);return c.toDataURL()}

export const SHADOW = shade()
export const portrait = (id: string) => portraits.get(id) ?? SHADOW

const squash = (s: string) => s.replace(/\s/g, '')
const allNames = (f: Name) => [f.name, ...f.aliases].map(squash)

export function search(text: string): Name[] {
  const q = squash(text)
  if (!q) return []
  return FIGURES.filter((f) => allNames(f).some((n) => n.includes(q)))
    .sort((a, b) => Number(b.name.startsWith(q)) - Number(a.name.startsWith(q)))
    .slice(0, 8)
}
