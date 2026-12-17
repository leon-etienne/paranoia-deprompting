import {api,button} from './app.js'

// One vocabulary table per model, loaded once per browser session. All
// literal browsing, filtering and ranking happens locally against it, so
// scrolling — even a full-speed scrollbar drag — costs no requests.
const tables=new Map()
const SCRIPTS=['','LATIN','CYRILLIC','ARABIC','CJK','HIRAGANA','KATAKANA','HANGUL','GREEK','DEVANAGARI','HEBREW']
const SCRIPT_TESTS=[/\p{Script=Latin}/u,/\p{Script=Cyrillic}/u,/\p{Script=Arabic}/u,/\p{Script=Han}/u,/\p{Script=Hiragana}/u,/\p{Script=Katakana}/u,/\p{Script=Hangul}/u,/\p{Script=Greek}/u,/\p{Script=Devanagari}/u,/\p{Script=Hebrew}/u]
function vocab(model){
  if(!tables.has(model))tables.set(model,api('/vocab.json?model='+model).then(d=>{
    const special=new Set(d.special),n=d.pieces.length
    const type=new Uint8Array(n)   // 0 word · 1 fragment · 2 symbol · 3 space · 4 special
    const script=new Uint8Array(n),raw=[],words=[]
    const aliases=d.aliases||{}
    for(let i=0;i<n;i++){
      const p=d.pieces[i]
      const word=aliases[i]??wordOf(p)
      raw[i]=p.normalize().toLowerCase()
      words[i]=word.normalize().toLowerCase()
      let t=p.startsWith('▁')||p.endsWith('</w>')?0:1
      if(special.has(i)||word.includes('�')||p.startsWith('<unused')||p.startsWith('<0x'))t=4
      else{
        if(word.trim()===''||/[\u0000-\u001f\u007f]/.test(word))t=3
        else if(!/\p{L}/u.test(word))t=2
      }
      type[i]=t
      for(const c of word){
        if(/\p{L}/u.test(c)){
          script[i]=SCRIPT_TESTS.findIndex(re=>re.test(c))+1
          break
        }
      }
    }
    return {pieces:d.pieces,type,script,raw,words,aliases}
  }).catch(e=>{tables.delete(model);throw e}))
  return tables.get(model)
}
function wordOf(p){return p.replace(/^▁/,'').replace(/<\/w>$/,'')}
function commonWord(p){
  const w=wordOf(p)
  return w.length>=2&&/[\p{L}\p{N}]/u.test(w)
}
function mulberry32(a){
  return function(){
    a|=0;a=a+0x6D2B79F5|0
    let t=Math.imul(a^a>>>15,1|a)
    t=t+Math.imul(t^t>>>7,61|t)^t
    return ((t^t>>>14)>>>0)/4294967296
  }
}

export function dictionary(root,model,select,drag){
  root.replaceChildren(document.querySelector('#dictionary').content.cloneNode(true))
  const $=s=>root.querySelector(s),input=$('input'),method=$('select'),list=$('.found')
  $('h3').textContent=(model==='xl'?'CLIP':'Gemma 2')+' dictionary'
  for(const [key,name] of Object.entries({exact:'Exact',start:'Starts with',end:'Ends with',random:'Random'}))
    method.add(new Option(name,key))
  const roll=button($('.source'),'New set ↻',()=>{seed++;refresh()})
  roll.className='roll'
  roll.title='Show another random page'
  roll.hidden=method.value!=='random'
  const filters=document.createElement('div')
  filters.className='filters'
  function filter(label,choices){
    const s=document.createElement('select')
    s.setAttribute('aria-label',label)
    for(const [key,name] of Object.entries(choices))s.add(new Option(name,key))
    filters.append(s)
    return s
  }
  const group=filter('Token type',{normal:'Browse',all:'All tokens',word:'Word edge',fragment:'Fragments',symbol:'Symbols / digits',space:'Whitespace',special:'Special / byte'})
  const script=filter('Script',{'' :'All scripts',LATIN:'Latin',CYRILLIC:'Cyrillic',ARABIC:'Arabic',CJK:'CJK',HIRAGANA:'Hiragana',KATAKANA:'Katakana',HANGUL:'Hangul',GREEK:'Greek',DEVANAGARI:'Devanagari',HEBREW:'Hebrew'})
  const stats=document.createElement('small'),pins=document.createElement('div')
  $('.source').after(filters);list.before(stats,pins)
  list.title=(drag?'Click to add · drag to place':'Click to explore')+' · Shift-click pins'
  pins.className='pins'
  const pinKey='pins-'+model
  let stored=[]
  try{stored=JSON.parse(localStorage.getItem(pinKey)||'[]')}catch{}
  const saved=new Map(Array.isArray(stored)?stored:[])
  function storePins(){
    try{localStorage.setItem(pinKey,JSON.stringify([...saved]))}catch{}
    window.dispatchEvent(new CustomEvent('pinchange',{detail:model}))
  }
  function renderPins(){
    pins.replaceChildren()
    for(const [k,v] of saved){
      const b=button(pins,v,e=>e.shiftKey?pin(k,v):select([k,v]))
      b.title='#'+k+' · Shift-click to unpin'
      if(drag)drag(b,[k,v])
    }
  }
  function pin(id,p){
    if(saved.has(id))saved.delete(id)
    else{
      if(saved.size>23)saved.delete(saved.keys().next().value)
      saved.set(id,p)
    }
    storePins();renderPins()
  }
  renderPins()
  window.addEventListener('pinchange',onPins)
  function onPins(e){
    if(e.detail!==model)return
    saved.clear()
    for(const [k,v] of JSON.parse(localStorage.getItem(pinKey)||'[]'))saved.set(k,v)
    renderPins()
  }
  // Windowed rendering over the local table: only the rows near the viewport
  // exist in the DOM, repainted on each animation frame. One column, table
  // style, no network during scrolling.
  let version=0,total=0,items=[],seed=0,pendingFocus,raf=0,table=null
  let paintedFrom=-1,paintedTo=-1
  let height=28,cols=1
  const spacer=document.createElement('div'),grid=document.createElement('div')
  grid.className='window'
  list.classList.add('virtual')
  list.replaceChildren(spacer,grid)
  function state(){
    return {q:input.value.trim(),similar:method.value==='similar',
      mode:method.value,group:group.value,script:script.value}
  }
  function result(st,t){
    const qc=st.q.normalize().toLowerCase()
    if(/^#\d+$/.test(qc)){
      const i=+qc.slice(1)
      return i<t.pieces.length?[i]:[]
    }
    const gmap={normal:-1,all:-1,word:0,fragment:1,symbol:2,space:3,special:4}
    const gi=gmap[st.group]??-1
    const si=SCRIPTS.indexOf(st.script)
    const g0=[],g1=[],g2=[]
    for(let i=0;i<t.pieces.length;i++){
      if(st.group==='normal'){const ty=t.type[i];if(ty===3||ty===4)continue}
      else if(gi>=0&&t.type[i]!==gi)continue
      if(si>0&&t.script[i]!==si)continue
      if(qc){
        const raw=t.raw[i],word=t.words[i]
        if(!raw.includes(qc)&&!word.includes(qc))continue
        if(st.mode==='exact'&&qc!==raw&&qc!==word)continue
        if(st.mode==='start'&&!(word.startsWith(qc)||raw.startsWith(qc)))continue
        if(st.mode==='end'&&!(word.endsWith(qc)||raw.endsWith(qc)))continue
        ;(raw===qc||word===qc?g0:raw.startsWith(qc)||word.startsWith(qc)?g1:g2).push(i)
      }else{
        if(st.group==='normal'){if(t.type[i]!==0||!commonWord(t.pieces[i]))continue}
        else if(st.group==='word'&&t.type[i]!==0)continue
        g0.push(i)
      }
    }
    let ids=[...g0,...g1,...g2]
    if(st.mode==='random'){
      const rng=mulberry32(seed)
      for(let i=ids.length-1;i>0;i--){
        const j=Math.floor(rng()*(i+1));[ids[i],ids[j]]=[ids[j],ids[i]]
      }
      ids=ids.slice(0,180)
    }
    return ids
  }
  const vis=p=>p===''?'∅':p.replaceAll(' ','␣').replaceAll('\n','↵').replaceAll('\t','⇥')
  function makeRow(item,i,st){
    const similar=st.similar
    const id=similar?item[0]:item
    const p=similar?item[1]:table.pieces[id]
    const alias=table.aliases[id]
    const label=vis(alias&&!alias.includes('�')&&alias.trim()?alias+(p.endsWith('</w>')?'</w>':''):p)
    const b=document.createElement('button')
    b.className='vrow'
    b.dataset.i=i
    const span=document.createElement('span')
    span.className='vpiece'
    const q=st.q.normalize()
    if(!similar&&q&&!q.startsWith('#')&&label.toLowerCase().includes(q.toLowerCase())){
      const j=label.toLowerCase().indexOf(q.toLowerCase()),mark=document.createElement('mark')
      mark.textContent=label.slice(j,j+q.length)
      span.append(label.slice(0,j),mark,label.slice(j+q.length))
    }else span.textContent=label
    const small=document.createElement('small')
    small.textContent=similar?'#'+id+' · '+item[2].toFixed(3):'#'+id
    b.append(span,small)
    b.title=JSON.stringify(p)+' · #'+id
    b.onclick=e=>e.shiftKey?pin(id,p):select([id,p])
    if(drag)drag(b,[id,p])
    return b
  }
  function paint(){
    if(!total){
      paintedFrom=-1;grid.replaceChildren()
      return
    }
    const st=state()
    const first=Math.max(0,Math.floor(list.scrollTop/height)-30)
    const last=Math.min(total-1,Math.ceil((list.scrollTop+list.clientHeight)/height)+30)
    if(first===paintedFrom&&last===paintedTo&&pendingFocus===undefined)return
    paintedFrom=first;paintedTo=last
    spacer.style.height=total*height+'px'
    grid.style.top=first*height+'px'
    const nodes=[]
    for(let i=first;i<=last;i++)nodes.push(makeRow(items[i],i,st))
    const focus=grid.contains(document.activeElement)?Number(document.activeElement.dataset.i):null
    grid.replaceChildren(...nodes)
    if(focus!==null&&pendingFocus===undefined){
      const target=nodes[focus-first]||list
      target.focus({preventScroll:true})
    }
    if(pendingFocus!==undefined){
      const j=pendingFocus-first
      if(j>=0&&j<nodes.length){nodes[j].focus();pendingFocus=undefined}
    }
  }
  function refresh(){
    const my=++version
    total=0;items=[]
    paintedFrom=-1;paintedTo=-1;pendingFocus=undefined
    grid.replaceChildren();spacer.style.height='0px';list.scrollTop=0
    filters.hidden=method.value==='similar'
    roll.hidden=method.value!=='random'
    const st=state()
    if(st.similar&&!st.q){stats.hidden=false;stats.textContent='Enter a phrase or #ID';return}
    if(!tables.has(model)){stats.hidden=false;stats.textContent='Loading vocabulary…'}
    vocab(model).then(t=>{
      if(my!==version)return
      table=t
      if(st.similar){
        stats.hidden=false;stats.textContent='Searching…'
        api('/semantic?'+new URLSearchParams({model,q:st.q})).then(rows=>{
          if(my!==version)return
          items=rows;total=rows.length
          stats.textContent=total?total+' nearest · cosine':'No results'
          paint()
        }).catch(e=>{if(my===version){stats.hidden=false;stats.textContent=e.message}})
        return
      }
      items=result(st,t);total=items.length
      stats.hidden=!st.q&&st.group==='normal'&&!st.script
      stats.textContent=total?total.toLocaleString()+' matches':'No matches · change filters or try #ID'
      paint()
    }).catch(e=>{if(my===version){console.error(e);stats.hidden=false;stats.textContent=e.message}})
  }
  list.onscroll=()=>{
    if(raf||!total)return
    raf=requestAnimationFrame(()=>{raf=0;paint()})
  }
  input.oninput=method.onchange=group.onchange=script.onchange=refresh
  input.onkeydown=e=>{
    if(e.key==='ArrowDown'||e.key==='Enter'){
      e.preventDefault()
      if(!total)return
      list.scrollTop=0
      pendingFocus=0
      paint()
      if(e.key==='Enter')grid.querySelector('[data-i="0"]')?.click()
    }
  }
  grid.onkeydown=e=>{
    const d={ArrowUp:-1,ArrowDown:1}[e.key]
    if(!d)return
    e.preventDefault()
    const i=+e.target.dataset.i+d
    if(i<0)return input.focus()
    if(i>=total)return
    const b=grid.querySelector('[data-i="'+i+'"]')
    if(b)b.focus()
    else{pendingFocus=i;list.scrollTop=i*height;paint()}
  }
  function sizeGrid(){
    const css=getComputedStyle(grid)
    const nextHeight=parseInt(css.gridAutoRows,10)||28
    const nextCols=parseInt(css.getPropertyValue('--cols'),10)||1
    if(height===nextHeight&&cols===nextCols)return
    const item=Math.floor(list.scrollTop/height)
    height=nextHeight;cols=nextCols
    spacer.style.height=total*height+'px'
    list.scrollTop=item*height
    paintedFrom=-1
    paint()
  }
  sizeGrid()
  const observer=new ResizeObserver(sizeGrid)
  observer.observe(list)
  root.releaseDictionary?.()
  root.releaseDictionary=()=>{observer.disconnect();cancelAnimationFrame(raf);version++;window.removeEventListener('pinchange',onPins)}
  refresh()
}
