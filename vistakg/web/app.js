'use strict';
const $ = id => document.getElementById(id);
const types = {
  EVT:['事件','#ac8aff'], PER:['人物','#66a5ff'], ORG:['组织机构','#f4ad58'],
  LOC:['地点','#3dd5ba'], TIME:['时间','#ef839e'], THI:['思想理念','#c2d977'], DOC:['文献与文物','#6bd5fa']
};
const relations = {
  隶属:['PER ORG','ORG'], 领导:['PER','ORG EVT'], 参与:['PER ORG','EVT'],
  发生时间:['EVT ORG DOC','TIME'], 发生地点:['EVT','LOC'], 位于:['PER ORG LOC DOC','LOC'],
  出生于:['PER','LOC TIME'], 逝世于:['PER','LOC TIME EVT'], 改编为:['ORG','ORG'],
  交往:['PER','PER'], 子事件:['EVT','EVT'], 提出:['PER ORG EVT','THI'],
  发表:['PER ORG EVT','DOC'], 体现:['PER ORG EVT LOC TIME','THI']
};
const scene = {
  '长征':[496,312], '中央红军':[238,273], '中国工农红军':[296,84], '朱德':[112,41],
  '瑞金':[70,170], '吴起镇':[75,365], '1934年10月':[456,31], '毛泽东':[617,117],
  '《七律·长征》':[771,24], '遵义会议':[757,246], '遵义':[920,128], '1935年1月':[933,306],
  '四渡赤水':[750,442], '赤水河':[918,533], '长征精神':[617,572],
  '1936年10月':[446,584], '红四方面军':[305,490], '刘飞':[154,453], '湖北':[64,590]
};
const esc = s => String(s ?? '').replace(/[&<>"']/g, c => ({
  '&':'&amp;', '<':'&lt;', '>':'&gt;', '"':'&quot;', "'":'&#39;'
})[c]);
const short = (s, n=10) => Array.from(s).length>n ? Array.from(s).slice(0,n-1).join('')+'…' : s;
const bubble = t => `<span class="bubble" style="--c:${types[t][1]}">${ico(t,16)}</span>`;
const color = t => `<span class="tag" style="--c:${types[t][1]}">${ico(t,14)}${types[t][0]}</span>`;
const link = (url,label) => /^https?:\/\//i.test(url) ?
  `<a class="link" href="${esc(url)}" target="_blank" rel="noopener noreferrer">${label} ${ico('open',13)}</a>` : '';
const other = (e,id) => e.source===id ? e.target : e.source;
const narrow = () => window.innerWidth<=820;
let data, config, demo, lookup, incident, selected, activeEdge, view, positions, shown, visible,
    drag, timer, searchIndex, disabled = new Set(), relation='', period='', tab='links';
function toast(message) {
  $('toast').textContent=message;
  $('toast').hidden=false;
  clearTimeout(timer);
  timer=setTimeout(()=>$('toast').hidden=true,3000);
}
function resetFilters() { disabled.clear(); relation=''; period=''; }
function openData(g, isDemo=false) {
  if(!g || !Array.isArray(g.nodes) || !Array.isArray(g.edges)) throw Error('需要包含 nodes 和 edges 的图谱 JSON');
  const index=new Map(), adjacency=new Map(), edgeIDs=new Set();
  for(const n of g.nodes) {
    if(!n.id || typeof n.id!=='string' || index.has(n.id) || !Object.hasOwn(types,n.type)
        || typeof n.type!=='string' || typeof n.name!=='string' || !n.name) throw Error('请检查实体的 id、name 和 type，旧版图谱请先用 convert 转换');
    if(!Array.isArray(n.aliases)) n.aliases=[];
    index.set(n.id,n);
    adjacency.set(n.id,[]);
  }
  for(const [i,e] of g.edges.entries()) {
    e.id ??= 'edge-'+i;
    if(typeof e.id!=='string'||!e.id||edgeIDs.has(e.id)||!index.has(e.source)||!index.has(e.target)||
       typeof e.relation!=='string'||e.source===e.target) throw Error('关系编号或端点无效');
    if(!Array.isArray(e.evidence)) e.evidence=[];
    if(e.evidence.some(p=>!p || typeof p.text!=='string')) throw Error('证据缺少原文');
    adjacency.get(e.source).push(e);
    adjacency.get(e.target).push(e);
    edgeIDs.add(e.id);
  }
  if(!g.edges.length) throw Error('没有可展示的关系，请检查输入或抽取结果');
  data=g; demo=isDemo; lookup=index; incident=adjacency;
  $('mode').textContent=demo?'示例':'本地';
  $('project').textContent=demo?'党史知识图谱':'我的知识图谱';
  selected=demo ? g.nodes.find(n=>n.name==='长征').id : g.nodes.reduce((a,b)=>adjacency.get(a.id).length>=adjacency.get(b.id).length?a:b).id;
  activeEdge=null; tab='links'; resetFilters(); $('info').hidden=false;
  $('modal').close();
  refresh();
}
function filtered() {
  return data.edges.filter(e=>(!relation||e.relation===relation) &&
    !disabled.has(lookup.get(e.source).type) && !disabled.has(lookup.get(e.target).type) &&
    (!period || e.evidence.some(p=>p.period===period)));
}
function proofs(e) { return period ? e.evidence.filter(p=>p.period===period) : e.evidence; }
function refresh(keep=false) {
  if(!data) return;
  visible=filtered();
  const ids=new Set(visible.flatMap(e=>[e.source,e.target]));
  if(!ids.has(selected)) { selected=ids.values().next().value; activeEdge=null; tab='links'; }
  if(activeEdge && !visible.includes(activeEdge)) activeEdge=null;
  const compact=narrow() && $('stage').clientWidth<600;
  const limit=compact ? 7 : 24;
  let scope=ids;
  if(ids.size>limit) {
    scope=new Set([selected]);
    const allowed=new Set(visible);
    for(const id of scope) {
      for(const e of incident.get(id)) {
        if(allowed.has(e)) scope.add(other(e,id));
        if(scope.size>=limit) break;
      }
      if(scope.size>=limit) break;
    }
  }
  shown=visible.filter(e=>scope.has(e.source)&&scope.has(e.target));
  const stats=(a,b)=>a<b ? a+' / '+b.toLocaleString() : a;
  $('count').innerHTML=`<b>${stats(scope.size,data.nodes.length)}</b> 个实体<em>·</em><b>${stats(shown.length,data.edges.length)}</b> 条关系`;
  $('filterCount').textContent=disabled.size+!!relation+!!period || '';
  $('empty').hidden=!!scope.size;
  $('legend').innerHTML=Object.entries(types).map(([t,[label,c]])=>
    `<button data-type="${t}" class="${disabled.has(t)?'off':''}" aria-pressed="${!disabled.has(t)}"><span class="dot" style="--c:${c}"></span>${label}</button>`).join('');
  if(!keep) {
    positions=layout([...scope],compact);
    fit();
  }
  draw(); details();
}
function layout(ids,compact) {
  const w=$('stage').clientWidth, h=$('stage').clientHeight, top=compact?60:76;
  const height=Math.max(80,h-top-(compact?72:100)), out=new Map();
  const graphSize=Math.min(1.18,Math.max(.73,Math.min(w/880,height/530)));
  ids=[selected,...ids.filter(id=>id!==selected)].filter(Boolean);
  let i=0;
  for(const id of ids) {
    const n=lookup.get(id);
    let x,y;
    if(demo&&!compact) {
      const [u,v]=scene[n.name];
      x=u*w/1000; y=top+v*height/620;
    } else {
      const count=ids.length-1;
      const ring=count<=10 ? count : 7;
      const k=i-1, inner=count>10 && k<ring;
      const angle=(k<ring ? k/ring : (k-ring)/(count-ring))*2*Math.PI - Math.PI/2 + (inner?.2:0);
      const d=i===0 ? 0 : inner ? .52 : count===1 ? .84 : 1;
      x=w/2 + d*Math.cos(angle)*(w*.5-(compact?52:64));
      y=top+height/2 + d*Math.sin(angle)*(height*.5-14);
    }
    const focus=id===selected;
    const r=(focus?36:incident.get(id).length>1?25:20)*graphSize;
    out.set(id,{x,y,r,unit:graphSize});
    i++;
  }
  if(!demo && !compact && ids.length>3) arrange(out,ids);
  return out;
}
// Keep the focus fixed. Place connected nodes on nearby spokes and penalize
// lines that would pass through a third node or its caption.
function arrange(out,ids) {
  const pairs=shown.map(e=>[e.source,e.target]);
  function cost() {
    let sum=0;
    for(const [source,target] of pairs) {
      const a=out.get(source), b=out.get(target);
      const x=b.x-a.x,y=b.y-a.y,len=x*x+y*y;
      sum+=Math.sqrt(len);
      for(const p of out.values()) {
        if(p===a||p===b) continue;
        const t=((p.x-a.x)*x+(p.y-a.y+7)*y)/len;
        if(t<=0||t>=1) continue;
        const dx=a.x+t*x-p.x,dy=a.y+t*y-p.y-7;
        sum+=Math.max(0,2200-dx*dx-dy*dy)*.42;
      }
    }
    return sum;
  }
  function swap(i,j) {
    const a=out.get(ids[i]),b=out.get(ids[j]);
    [a.x,b.x]=[b.x,a.x]; [a.y,b.y]=[b.y,a.y];
  }
  let best=cost();
  for(let k=0;k<3;k++) {
    for(let i=1;i<ids.length;i++) for(let j=i+1;j<ids.length;j++) {
      swap(i,j);
      const next=cost();
      if(next<best) best=next;
      else swap(i,j);
    }
  }
}
function draw() {
  const ns=[], es=[];
  const occupied=[];
  for(const [id,p] of positions) {
    const focus=id===selected;
    occupied.push([p.x,p.y,p.r+3,p.r+3],
      [p.x,p.y+p.r+(focus?27:16)*p.unit,Math.min(11,lookup.get(id).name.length)*8,10]);
  }
  for(const e of shown) {
    const a=positions.get(e.source), b=positions.get(e.target);
    const dx=b.x-a.x, dy=b.y-a.y, length=Math.hypot(dx,dy)||1;
    const bend=length*.055;
    const cx=(a.x+b.x)/2-dy*bend/length, cy=(a.y+b.y)/2+dx*bend/length;
    const trim=(p,extra)=>{
      const ratio=(p.r+extra)/Math.max(1,Math.hypot(cx-p.x,cy-p.y));
      return [p.x+(cx-p.x)*ratio,p.y+(cy-p.y)*ratio];
    };
    const path=`M${trim(a,2)}Q${cx},${cy} ${trim(b,5)}`;
    const focus=e===activeEdge || (!activeEdge && (e.target===selected || e.source===selected));
    const label=short(e.relation,7), radius=label.length*6+2;
    let text='';
    for(const t of [.5,.6,.4,.7,.3]) {
      const x=a.x+dx*t-dy*.11*t*(1-t), y=a.y+dy*t+dx*.11*t*(1-t);
      if(occupied.some(([u,v,w,h])=>Math.abs(x-u)<w+radius && Math.abs(y-v)<h+8)) continue;
      occupied.push([x,y,radius,8]);
      text=`<text x="${x}" y="${y+4}">${esc(label)}</text>`;
      break;
    }
    es.push(`<g class="edge ${focus?'focus':''}" data-edge="${esc(e.id)}" role="button" tabindex="0" aria-label="${esc(lookup.get(e.source).name+' '+e.relation+' '+lookup.get(e.target).name)}">
      <path class="wire" d="${path}"/><path d="${path}" stroke="transparent" fill="none" stroke-width="17"/>
      <title>${esc(e.relation)}</title>${text}</g>`);
  }
  for(const [id,p] of positions) {
    const n=lookup.get(id), c=types[n.type][1], r=p.r, focus=selected===id;
    const sz=r*1.03;
    ns.push(`<g class="node ${focus?'selected':''}" data-node="${esc(id)}" transform="translate(${p.x} ${p.y})" style="--c:${c}" role="button" tabindex="0" aria-label="${esc(n.name)}">
      <title>${esc(n.name)} · ${types[n.type][0]}</title>
      <circle class="glow" r="${r*1.24}"/>
      ${focus?`<circle r="${r+9}" fill="${c}" fill-opacity=".13" stroke="${c}" stroke-opacity=".5"/>
        <circle r="${r+15}" fill="none" stroke="${c}" stroke-opacity=".15"/>`:''}
      <circle class="orb" r="${r}" fill="${c}" fill-opacity="${focus?.86:.23}"/>
      <g color="${focus?'#fff':c}" transform="translate(${-sz/2},${-sz/2})">${ico(n.type,sz)}</g>
      <text y="${r+(focus?32:21)*p.unit}" font-size="${Math.max(11,(focus?18:14)*p.unit)}">${esc(short(n.name,narrow()?9:11))}</text></g>`);
  }
  $('edges').innerHTML=es.join('');
  $('nodes').innerHTML=ns.join('');
}
function transform() {
  $('camera').setAttribute('transform',`translate(${view.x},${view.y}) scale(${view.k})`);
  $('scale').textContent=Math.round(view.k*100)+'%';
}
function fit() { view={x:0,y:0,k:1}; transform(); }
function zoom(mult,x=$('stage').clientWidth/2,y=$('stage').clientHeight/2) {
  const k=Math.min(4,Math.max(.35,view.k*mult));
  view={x:x-(x-view.x)*k/view.k,y:y-(y-view.y)*k/view.k,k};
  transform();
}
function locate() {
  const p=positions.get(selected);
  if(!p) return;
  view.x=$('stage').clientWidth/2-p.x*view.k;
  view.y=$('stage').clientHeight/2-p.y*view.k;
  transform();
}
function selectNode(id,reset=false) {
  if(reset) { resetFilters(); $('modal').close(); }
  selected=id; activeEdge=null; tab='links';
  $('info').hidden=false;
  const keep=!reset && demo && positions.has(id) && !narrow();
  if(keep) for(const [key,p] of positions) p.r=(key===id?36:incident.get(key).length>1?25:20)*p.unit;
  refresh(keep);
  if(reset && positions.has(id) && !demo) locate();
}
function selectEdge(id,reset=false) {
  if(reset) { resetFilters(); $('modal').close(); }
  activeEdge=data.edges.find(e=>e.id===id);
  if(reset || ![activeEdge.source,activeEdge.target].includes(selected)) selected=activeEdge.source;
  $('info').hidden=false;
  refresh();
}
function passage(p) {
  let text=Array.from(p.text), pos=0, result='';
  for(const span of [p.head,p.tail].filter(Boolean).sort((a,b)=>a.start-b.start)) {
    if(Number.isInteger(span.start) && Number.isInteger(span.end) &&
       pos<=span.start && span.start<span.end && span.end<=text.length) {
      result+=esc(text.slice(pos,span.start).join(''))+'<mark>'+esc(text.slice(span.start,span.end).join(''))+'</mark>';
      pos=span.end;
    }
  }
  return result+esc(text.slice(pos).join(''));
}
function proof(e,p) {
  return `<div class="proof">
    <button class="link" data-proof="${esc(e.id)}">${esc(lookup.get(e.source).name)} · ${esc(e.relation)} · ${esc(lookup.get(e.target).name)}</button>
    <p>${passage(p)}</p><div class="tiny">${esc(p.title||p.unit_id)} ${link(p.url,'来源')} ${link(p.image,'配图')}</div>
    <div class="tiny">${esc(p.period)} ${p.title?esc(p.unit_id):''}</div>
    ${p.head && p.tail?`<button class="trace" data-trace="${esc(e.id)}" data-index="${e.evidence.indexOf(p)}">${ico('schema',14)} 查看构建过程</button>`:''}</div>`;
}
function trace(edge,index) {
  const p=edge.evidence[index];
  const why={alias:'规范名或别名匹配',llm:'模型裁决',nil:'库外实体',time:'保留时间',provided:'给定编号',unlinked:'未链接'};
  const names=['实例 TT','实例 TV','实例 VT','实例 VV','邻域 TT','邻域 TV','邻域 VT','邻域 VV','词法匹配','均值','最大值','前两项分差','提及有图','实体有图'];
  function decision(m,id) {
    const n=lookup.get(id);
    const choices=Array.isArray(m.candidates)?m.candidates:[];
    return `<h3>${esc(m.name)} → ${esc(n.name)}</h3>
      <div class="muted">${esc(m.type)}　[${esc(m.start)}, ${esc(m.end)})　${esc(Object.hasOwn(why,m.method)?why[m.method]:m.method)}　${esc(n.kb_id||'')}</div>
      ${choices.filter(c=>Array.isArray(c?.evidence)).map(c=>`<details>
        <summary>${esc(c.name)}　${Number(c.score).toFixed(3)} ${c.id===m.kb_id?'　已链接':''}</summary>
        <div class="features">${c.evidence.slice(0,14).map((v,i)=>`<span>${names[i]} <b>${Number(v).toFixed(3)}</b></span>`).join('')}</div>
      </details>`).join('')}`;
  }
  popup('构建过程',`<p>01　实体与关系 · ${esc(p.extractor||'导入记录')}</p>
    <div>${passage(p)}</div><p>${esc(p.head.type)}　→　${esc(edge.relation)}　→　${esc(p.tail.type)}</p>
    <p>02　实体链接</p>${decision(p.head,edge.source)}${decision(p.tail,edge.target)}
    ${p.head.candidates||p.tail.candidates?'<p>展开候选可查看 PEARL 的 14 维证据。T 表示文本，V 表示图片。得分用于排序，未提供的通道记零。离线示例仅使用字词和名称信息。</p>':''}
    <p>03　关系合并</p>
    <h3>${esc(lookup.get(edge.source).name)}　${esc(edge.relation)}　${esc(lookup.get(edge.target).name)}</h3>
    <p>该三元组共收录 ${edge.evidence.length} 条证据，本条来自 ${esc(p.title||p.unit_id)}。</p>`);
}
function nodeRow(id,note='',extra='') {
  const n=lookup.get(id);
  return `<button class="row" data-go="${esc(id)}">${bubble(n.type)}
    <span class="label">${esc(n.name)}</span><span class="tiny">${esc(note)}</span>${extra}${ico('next',15)}</button>`;
}
function details() {
  const panel=$('info');
  panel.scrollTop=0;
  const head=`<div class="panelhead">${ico('info',17)}<span>${activeEdge?'关系详情':'实体详情'}</span>
      <button class="icon" data-action="close" aria-label="关闭详情">${ico('close')}</button></div>`;
  if(!selected) { panel.innerHTML=head+'<div class="rows muted">请调整筛选条件</div>'; return; }
  if(activeEdge) {
    const e=activeEdge;
    panel.innerHTML=head+`<div class="intro">
      ${nodeRow(e.source,'头实体')}${nodeRow(e.target,'尾实体')}
      <div class="rowtitle">${ico('arrow')}<h2>${esc(e.relation)}</h2></div></div>
      <div class="tabs"><div class="tab on">原文证据　${proofs(e).length}</div></div>
      <div class="rows">${proofs(e).map(p=>proof(e,p)).join('')||'暂无证据'}</div>`;
    return;
  }
  const n=lookup.get(selected);
  const es=visible.filter(e=>e.source===selected||e.target===selected);
  const evidence=es.flatMap(e=>proofs(e).map(p=>[e,p]));
  const rows=es.map(e=>{
    const id=other(e,selected), b=lookup.get(id);
    return `<button class="row" data-proof="${esc(e.id)}" title="查看关系和证据">
      ${bubble(b.type)}<span class="label">${esc(b.name)}</span>
      <span class="direction">${ico(e.source===selected?'arrow':'left',15)}${esc(e.relation)}</span>${ico('next',15)}</button>`;
  });
  panel.innerHTML=head+`<div class="intro">
    ${demo&&n.name==='长征'?'<img class="cover" src="march.svg" alt="长征主题插画">':''}
    <div class="rowtitle"><h2>${esc(n.name)}</h2>${color(n.type)}</div>
    ${n.aliases.length?'<div class="alias">别名　'+esc(n.aliases.join('、'))+'</div>':''}
    ${n.description?'<p class="desc">'+esc(n.description)+'</p>':''}
    ${!demo?'<div class="alias">'+esc(n.kb_id|| (n.type==='TIME'?'时间表达':'库外实体'))+'　'+link(n.image,'实体图片')+'</div>':''}
    </div><div class="tabs">
    <button class="tab ${tab==='links'?'on':''}" data-action="links">关联关系<span class="badge">${es.length}</span></button>
    <button class="tab ${tab==='proofs'?'on':''}" data-action="proofs">原文证据<span class="badge">${evidence.length}</span></button></div>
    <div class="rows">${tab==='links'?rows.join(''):evidence.map(pair=>proof(...pair)).join('')}</div>`;
}
function filterMenu() {
  const options=(items,value)=>[...new Set(items.filter(Boolean))].map(x=>
    `<option ${x===value?'selected':''}>${esc(x)}</option>`).join('');
  $('filters').innerHTML=`<div class="rowtitle">筛选关系<button class="link" data-action="reset">重置</button></div>
    <label for="relation">关系类型</label><select id="relation"><option value="">全部关系</option>${options(data.edges.map(e=>e.relation),relation)}</select>
    <label for="period">历史时期</label><select id="period"><option value="">全部时期</option>${options(data.edges.flatMap(e=>e.evidence.map(p=>p.period)),period)}</select>
    <p class="desc">点击画布下方的图例，可隐藏或显示对应类型。</p>`;
  $('relation').onchange=e=>{relation=e.target.value; refresh();};
  $('period').onchange=e=>{period=e.target.value; refresh();};
}
function search(str) {
  const text=str.trim().toLowerCase();
  return [...lookup.values()].filter(n=>[n.name,...n.aliases].some(s=>String(s).toLowerCase().includes(text)))
    .sort((a,b)=>Number(b.name===text)-Number(a.name===text)||incident.get(b.id).length-incident.get(a.id).length);
}
function suggestions() {
  searchIndex=0;
  const matches=search($('query').value).slice(0,8);
  $('results').hidden=false;
  $('results').innerHTML=matches.map(n=>nodeRow(n.id,types[n.type][0])).join('')||'<p class="desc">未找到匹配实体</p>';
  $('results').firstElementChild?.classList.add('highlight');
}
function popup(title,html) {
  $('modal').innerHTML=`<div class="modalhead"><h2>${title}</h2>
    <button data-action="dismiss" class="icon" aria-label="关闭">${ico('close')}</button></div><div class="content">${html}</div>`;
  $('modal').showModal();
  $('modal').scrollTop=0;
}
function directory(kind) {
  const nodes=kind==='entities';
  popup(nodes?'实体索引':'证据检索',`<input class="field" id="term" placeholder="${nodes?'搜索名称、别名':'搜索原文、关系、标题'}" aria-label="检索">
  <p class="tiny" id="amount"></p><div id="matches"></div><div class="actions"><button id="more" class="btn">加载更多</button></div>`);
  const rows=nodes?null:data.edges.flatMap(e=>e.evidence.map(p=>[e,p]));
  let matches, offset;
  function more() {
    const slice=matches.slice(offset,offset+50);
    $('matches').insertAdjacentHTML('beforeend',nodes?slice.map(n=>nodeRow(n.id,types[n.type][0]+'　'+incident.get(n.id).length+' 条关系')).join(''):slice.map(pair=>proof(...pair)).join(''));
    offset+=50;
    $('more').hidden=offset>=matches.length;
  }
  function run() {
    const q=$('term').value.trim();
    matches=nodes?search(q):rows.filter(([e,p])=>[e.relation,p.text,p.title,p.unit_id].join(' ').includes(q));
    offset=0;
    $('amount').textContent='共 '+matches.length+' 项';
    $('matches').replaceChildren(); more();
  }
  $('term').oninput=run; $('term').focus(); $('more').onclick=more; run();
}
function schema() {
  const names=s=>s.split(' ').map(t=>types[t][0]).join('、');
  popup('党史图谱模式',`<p>7 类实体与 14 种有向关系。构图时按头尾类型检查，移除自关系并合并重复三元组。</p>
    <table><thead><tr><th>头实体类型</th><th>关系</th><th>尾实体类型</th></tr></thead><tbody>
    ${Object.entries(relations).map(([r,[a,b]])=>`<tr><td>${names(a)}</td><td style="white-space:nowrap;color:var(--lit)">${r}</td><td>${names(b)}</td></tr>`).join('')}
    </tbody></table>`);
}
function help() {
  popup('使用指南',`<h3>浏览关系</h3><p>点击节点查看资料。点击连线或关联关系列表可核对原文，再点击头尾实体继续探索。拖动节点可调整布局，拖动空白区域可平移，滚轮可缩放。按 / 搜索，按 Esc 退出弹窗或全屏。</p>
  <h3>查看大型图谱</h3><p>桌面端一次展示最多 24 个相邻实体，窄屏展示最多 7 个。实体索引和证据检索覆盖全图。点击图例按类型筛选，导出会保存完整图谱。</p>
  <h3>数据与模型</h3><p>长征专题为手工编写的教学样例，配图为原创插画。示例不代表实验结果，也不能用作史料引用。研究流程支持 HEATS 联合抽取、PEARL 多视角链接与 Neo4j 存储。</p>
  <p>本地模式在启动时指定模型和参考库。在线版只在浏览器中读取导入文件。刷新会丢弃临时构图结果，请先导出。</p>
  <div class="actions">${link('https://github.com/MisakaMikoto12345/VistaKG','项目文档')}<button class="btn" data-action="home">恢复示例</button></div>`);
}
function download() {
  const a=document.createElement('a');
  a.href=URL.createObjectURL(new Blob([JSON.stringify(data,null,2)],{type:'application/json'}));
  a.download=demo?'vistakg-march.json':'vistakg-graph.json';
  a.click(); setTimeout(()=>URL.revokeObjectURL(a.href),1000);
}
function manual() {
  const options=s=>s.split(' ').map(t=>`<option value="${t}">${types[t][0]}</option>`).join('');
  popup('手工构图',`<p>按模式选择头尾实体。每行一条证据，实体名需在原文中出现。生成新图前请先导出需要保留的图谱。</p>
    <label for="rel">关系</label><select id="rel">${Object.keys(relations).map(r=>`<option ${r==='参与'?'selected':''}>${r}</option>`).join('')}</select>
    <div style="display:flex;gap:12px">${['头实体','尾实体'].map((label,i)=>`<div><label for="name${i}">${label}</label>
      <input class="field" id="name${i}" value="${i?'长征':'刘飞'}"><select aria-label="${label}类型" id="type${i}"></select></div>`).join('')}</div>
    <label for="excerpt">原文</label><textarea id="excerpt" rows="3">刘飞参加了长征。</textarea>
    <div class="notice" id="message"></div><div class="actions"><button class="btn" data-action="build">返回</button>
    <button class="btn" id="add">添加关系</button><button class="btn primary" id="finish">查看图谱</button></div>`);
  const nodes=new Map(), edges=new Map();
  const setTypes=()=>relations[$('rel').value].forEach((s,i)=>$('type'+i).innerHTML=options(s));
  setTypes(); $('rel').onchange=setTypes;
  function add() {
    const pair=[0,1].map(i=>{
      const name=$('name'+i).value.trim(), type=$('type'+i).value;
      return {name,type,id:type+'-'+name,aliases:[]};
    });
    const [a,b]=pair, text=$('excerpt').value.trim(), relation=$('rel').value;
    if(!a.name||!b.name||a.id===b.id||!text.includes(a.name)||!text.includes(b.name)) {
      $('message').textContent='请检查实体名称与原文，头尾不能是同一实体。'; return false;
    }
    const id=JSON.stringify([a.id,relation,b.id]);
    const edge=edges.get(id)||{id,source:a.id,target:b.id,relation,evidence:[]};
    if(!edge.evidence.some(p=>p.text===text)) edge.evidence.push({text,title:'手工录入',period:'时期不明',url:'',image:'',unit_id:'manual-'+crypto.randomUUID()});
    pair.forEach(n=>nodes.set(n.id,n)); edges.set(id,edge);
    $('message').textContent='已记录 '+edges.size+' 条关系。可继续录入，或查看图谱。';
    $('excerpt').value=''; return true;
  }
  $('add').onclick=add;
  $('finish').onclick=()=>{
    if((!edges.size||$('excerpt').value.trim())&&!add()) return;
    openData({nodes:[...nodes.values()],edges:[...edges.values()]});
  };
}
function build() {
  popup('构建图谱',`<h3>打开图谱文件</h3><p>导入 VistaKG JSON，在当前页面浏览。新图将替换当前视图，请先导出需要保留的内容。</p>
    <input type="file" id="file" accept=".json,application/json" aria-label="图谱 JSON">
    ${config?`<h3 style="margin-top:23px">本地抽取 · ${esc(config.model)}</h3>
      <p>${config.model==='HEATS'?'已加载 HEATS。':'示例规则只识别参考库名称、时间和部分相邻谓词。'} 本地按名称和别名链接。每行一个文本单元，最多 32 行。</p>
      <textarea id="source" aria-label="文本单元" rows="4">刘飞参加了长征。\n红四方面军参加了长征。\n遵义会议在遵义召开。</textarea>
      <input class="field" id="url" type="url" placeholder="来源网址（可选）" aria-label="来源网址">
      ${config.vision?'<label for="photo">单条图文配图，仅参与推理，最大 4 MB</label><input type="file" accept="image/jpeg,image/png,image/webp" id="photo">':''}`:
      '<h3 style="margin-top:23px">从文本和图片抽取</h3><p>当前为静态版，可导入图谱或手工录入关系。使用 Python 启动本地服务可从文本构图，配置 HEATS 和 SigLIP2 后可上传配图。</p><code>python -m vistakg serve</code>'}
    <div id="message" class="notice"></div>
    <div class="actions"><button class="link" data-action="home">恢复示例</button><div class="grow"></div><button class="btn" data-action="manual">手工构图</button>
    ${config?'<button class="btn primary" id="run">抽取并构图</button>':link('https://github.com/MisakaMikoto12345/VistaKG#readme','本地安装')}</div>`);
  const msg=$('message');
  $('file').onchange=async e=>{
    const file=e.target.files[0];
    if(!file) return;
    try {
      if(file.size>100_000_000) throw Error('文件超过 100 MB，请先截取专题子图');
      const g=JSON.parse((await file.text()).replace(/^\uFEFF/,''));
      if(msg.isConnected && $('modal').open) openData(g);
    } catch(err) {msg.textContent=err.message;}
  };
  if(!config) return;
  $('run').onclick=async e=>{
    const button=e.currentTarget;
    button.disabled=true; button.textContent='处理中…'; msg.textContent='';
    try {
      const body={text:$('source').value,url:$('url').value.trim()};
      const photo=$('photo')?.files[0];
      if(photo) {
        if(photo.size>4_000_000) throw Error('图片过大');
        body.photo=await new Promise((ok,no)=>{
          const reader=new FileReader();
          reader.onload=()=>ok(reader.result.split(',')[1]); reader.onerror=no; reader.readAsDataURL(photo);
        });
      }
      const response=await fetch('/api/analyze',{method:'POST',body:JSON.stringify(body),headers:{'Content-Type':'application/json'}});
      const graph=await response.json();
      if(!response.ok) throw Error(graph.error||'请求失败');
      if(msg.isConnected && $('modal').open) openData(graph);
    } catch(err) { msg.textContent=err.message; }
    finally { button.disabled=false; button.textContent='抽取并构图'; }
  };
}
const actions={
  home:()=>openData(window.SAMPLE,true), map:()=>{resetFilters();refresh();},
  entities:()=>directory('entities'), evidence:()=>directory('evidence'), schema, help, build, manual, export:download,
  close:()=>{$('info').hidden=true;}, dismiss:()=>$('modal').close(),
  links:()=>{tab='links';details();}, proofs:()=>{tab='proofs';details();},
  expand:()=>document.body.classList.toggle('wide'),
  filter:()=>{filterMenu();$('filters').hidden=!$('filters').hidden;},
  reset:()=>{resetFilters();$('filters').hidden=true;refresh();},
  locate, plus:()=>zoom(1.2), minus:()=>zoom(1/1.2), fit:()=>refresh()
};
let moved=false;
document.addEventListener('click',e=>{
  if(!e.target.closest('.search')) $('results').hidden=true;
  if(!e.target.closest('#filters,[data-action="filter"]')) $('filters').hidden=true;
  if(e.target===$('modal') && !e.target.closest('.content')) $('modal').close();
  const el=e.target.closest('[data-action],[data-node],[data-edge],[data-type],[data-go],[data-proof],[data-trace]');
  if(!el || !data || (moved && el.closest('#map'))) return;
  const d=el.dataset;
  if(d.action) actions[d.action]();
  if(d.type) {
    if(disabled.has(d.type)) disabled.delete(d.type); else disabled.add(d.type);
    refresh();
  }
  if(d.node) selectNode(d.node);
  if(d.edge) selectEdge(d.edge);
  if(d.proof) selectEdge(d.proof,!!el.closest('dialog'));
  if(d.trace) trace(data.edges.find(e=>e.id===d.trace),Number(d.index));
  if(d.go) {
    const reset=!!el.closest('dialog,.search');
    $('query').value=''; $('results').hidden=true;
    selectNode(d.go,reset);
  }
});
$('query').oninput=suggestions;
$('query').onfocus=suggestions;
document.addEventListener('keydown',e=>{
  if($('modal').open) return;
  if(e.key==='Escape') {
    $('results').hidden=$('filters').hidden=true;
    $('query').blur(); document.body.classList.remove('wide');
  } else if(e.key==='/'&&e.target!==$('query')) {
    e.preventDefault(); $('query').focus();
  } else if(e.target===$('query')) {
    const rows=$('results').querySelectorAll('button');
    if(!rows.length) return;
    if(e.key==='Enter') { rows[searchIndex].click(); $('query').blur(); }
    if(e.key==='ArrowDown'||e.key==='ArrowUp') {
      e.preventDefault(); rows[searchIndex].classList.remove('highlight');
      searchIndex=(searchIndex+(e.key==='ArrowUp'?-1:1)+rows.length)%rows.length;
      rows[searchIndex].classList.add('highlight');
      rows[searchIndex].scrollIntoView({block:'nearest'});
    }
  } else if(e.key==='Enter'||e.key===' ') {
    if(e.target.dataset.node) selectNode(e.target.dataset.node);
    if(e.target.dataset.edge) selectEdge(e.target.dataset.edge);
  }
});
const map=$('map');
map.onwheel=e=>{
  e.preventDefault();
  const rect=map.getBoundingClientRect();
  zoom(Math.exp(-e.deltaY*.0012),e.clientX-rect.left,e.clientY-rect.top);
};
map.onpointerdown=e=>{
  if(e.button!==0) return;
  moved=false;
  drag={x:e.clientX,y:e.clientY,id:e.target.closest('[data-node]')?.dataset.node,pointer:e.pointerId};
};
map.onpointermove=e=>{
  if(!drag||drag.pointer!==e.pointerId) return;
  const x=e.clientX-drag.x,y=e.clientY-drag.y;
  if(!moved && Math.hypot(x,y)<4) return;
  moved=true;
  map.setPointerCapture(e.pointerId);
  if(drag.id) {
    const p=positions.get(drag.id); p.x+=x/view.k;p.y+=y/view.k;draw();
  } else {view.x+=x;view.y+=y;transform();}
  drag.x=e.clientX;drag.y=e.clientY;
};
window.onpointerup=window.onpointercancel=()=>{drag=null;};
new ResizeObserver(()=>refresh()).observe($('stage'));
async function start() {
  openData(window.SAMPLE,true);
  if(['127.0.0.1','localhost'].includes(location.hostname)) {
    try {
      config=await (await fetch('/api/config')).json();
      if(config.custom) openData(await (await fetch('/api/graph')).json());
    } catch(err) {if(config) toast(err.message);}
  }
}
start();
