// One tooltip shared by every chart. Text only, never HTML.
const el=document.createElement('div');el.className='tip';el.hidden=true;document.body.append(el);
export function show(x,y,title,lines){el.replaceChildren();const b=document.createElement('b');b.textContent=title;el.append(b);
for(const l of lines){const d=document.createElement('div');d.textContent=l;el.append(d)}el.hidden=false;
const r=el.getBoundingClientRect();el.style.left=Math.max(8,Math.min(x+14,innerWidth-r.width-8))+'px';el.style.top=Math.max(8,y-r.height-12)+'px'}
export const hide=()=>{el.hidden=true};
export function svg(n,a,p,t){const e=document.createElementNS('http://www.w3.org/2000/svg',n);for(const k in a)e.setAttribute(k,a[k]);if(t!=null)e.textContent=t;p&&p.append(e);return e}
