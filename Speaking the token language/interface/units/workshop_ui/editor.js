import {historyPanel} from './history.js'
import {dictionary} from './dictionary.js'
import {api,button} from './app.js'

export function chip(root,id,piece,action){
  const node=button(root,piece,action)
  node.className='chip'
  const label=document.createElement('small')
  label.textContent='#'+id
  node.append(label)
  return node
}

export function editor(kind,el,submit){
  const input=el('textarea'),tray=el('.tokens'),notice=el('.notice'),go=el('.go')
  const splits=el('.splits'),rows=el('.rows'),lookup=el('.lookup')
  const limit=kind==='xl'?75:299
  el('.delta').title='Orange underlines mark tokens that differ from the original tokenization'
  notice.title='Click a token to inspect, split, merge or replace it · drag to move · × removes'
  let seq=[],undo=[],redo=[],drag,revision=0,dirty=false,active=0
  const storeKey='draft-'+kind
  const draft=JSON.parse(sessionStorage.getItem(storeKey)||'null')
  const seedInput=el('.seed')
  seedInput.value=draft?.seed??42
  seedInput.oninput=()=>{updateLimits();persist()}
  function persist(){
    sessionStorage.setItem(storeKey,JSON.stringify({seq,original,source,active,text:input.value,dirty,seed:seedInput.value}))
  }
  let original=[],source='',decodeVersion=0
  let mode='spell', merged=false
  function inspectorMode(name){
    mode=name
    for(const key of ['spell','near','detail']){
      el('.'+key+'Mode').setAttribute('aria-pressed',String(key===mode))
    }
    el('.spellPane').hidden=mode!=='spell'
    el('.merge').hidden=!merged||mode!=='spell'
    el('.nearPane').hidden=mode!=='near'
    el('.facts').hidden=mode!=='detail'
  }
  el('.spellMode').onclick=()=>inspectorMode('spell')
  function updateLimits(){
    const excess=seq.length-limit
    const invalidSeed=!seedInput.validity.valid
    go.disabled=dirty||!seq.length||excess>0||invalidSeed
    el('.counter').textContent=seq.length+' / '+limit
    el('.counter').classList.toggle('error',excess>0)
    el('.discard').hidden=!dirty
    el('.build').disabled=!dirty
    el('.editText').disabled=!seq.length||dirty
    notice.className='notice'+(excess>0||invalidSeed?' error':'')
    notice.textContent=invalidSeed?'Enter a whole start seed from 0 to 4,294,967,292.':
      dirty?'Press Enter to replace the sequence, or Esc to discard this draft.':
      excess>0?'Remove '+excess+' highlighted token'+(excess===1?'':'s')+' to generate.':''
  }
  function resetDraft(){
    input.value=''
    dirty=false
  }
  const decodeCache=new Map()
  function decodeOf(ids){
    const key=ids.map(x=>x[0]).join(',')
    if(!key)return Promise.resolve('')
    if(!decodeCache.has(key)){
      if(decodeCache.size>40)decodeCache.clear()
      decodeCache.set(key,api('/decode',{model:kind,ids:ids.map(x=>x[0])}).then(r=>r.text||'',e=>{decodeCache.delete(key);throw e}))
    }
    return decodeCache.get(key)
  }
  function reflect(){
    const n=++decodeVersion
    const a=original,b=seq
    const grid=Array.from({length:a.length+1},()=>new Uint16Array(b.length+1))
    for(let i=1;i<=a.length;i++)for(let j=1;j<=b.length;j++)
      grid[i][j]=a[i-1][0]===b[j-1][0]?grid[i-1][j-1]+1:Math.max(grid[i-1][j],grid[i][j-1])
    let i=a.length,j=b.length
    const same=new Set()
    while(i&&j){
      if(a[i-1][0]===b[j-1][0]){same.add(--j);i--}
      else if(grid[i-1][j]>=grid[i][j-1])i--
      else j--
    }
    Array.from(tray.children).forEach((node,k)=>node.classList.toggle('changed',a.length>0&&!same.has(k)))
    const unchanged=same.size===a.length&&a.length===b.length
    el('.decoded').textContent='…'
    Promise.all([decodeOf(a),decodeOf(b)]).then(([oldText,text])=>{
      if(n!==decodeVersion)return
      el('.decoded').textContent=b.length?(text.trim()?text:JSON.stringify(text)):'Empty sequence'
      el('.delta').textContent=unchanged||!a.length?'':
        '+'+(b.length-same.size)+' −'+(a.length-same.size)+' · '+(oldText===text?'same decoded text':'decoded text changed')
    }).catch(e=>{if(n===decodeVersion)el('.decoded').textContent=e.message})
  }
  function inspectToken(i){
    const n=revision,[id,p]=seq[i],panel=el('.splits')
    panel.hidden=false
    merged=false
    inspectorMode('spell')
    el('.facts').textContent='Loading…'
    el('.facts').title=''
    el('.similar').replaceChildren()
    el('.merge').hidden=true
    el('.contains').onclick=()=>{
      el('.method').value='literal';el('.filters select').value='all';el('.filters select:last-child').value='';lookup.value=p;lookup.dispatchEvent(new Event('input'));lookup.focus()
    }
    el('.locate').onclick=()=>{
      document.querySelectorAll('nav button')[1].click()
      window.dispatchEvent(new CustomEvent('locate',{detail:{kind,id,p}}))
    }
    // Only read embeddings when someone opens Related. Spelling exploration stays cheap.
    let nearLoaded=false
    el('.nearMode').onclick=async()=>{
      inspectorMode('near')
      if(nearLoaded)return
      nearLoaded=true
      const root=el('.similar')
      root.textContent='Searching…'
      try{
        const near=await api('/semantic?model='+kind+'&tid='+id)
        if(n!==revision)return
        root.replaceChildren()
        for(const [k,v,score] of near.slice(0,18)){
          const node=chip(root,k,v,()=>change(seq.toSpliced(i,1,[k,v]),i))
          node.title='Cosine '+score.toFixed(3)
        }
      }catch(e){if(n===revision){root.textContent=e.message;nearLoaded=false}}
    }
    el('.detailMode').onclick=async()=>{
      inspectorMode('detail')
      try{
        const text=await decodeOf([[id,p]])
        if(n!==revision)return
        const codes=[...text].map(c=>'U+'+c.codePointAt(0).toString(16).toUpperCase().padStart(4,'0'))
        const bytes=[...new TextEncoder().encode(text)].map(x=>x.toString(16).padStart(2,'0'))
        el('.facts').textContent='Decoded '+JSON.stringify(text)+'\n'+codes.join(' ')+'\nUTF-8 '+bytes.join(' ')
      }catch(e){if(n===revision)el('.facts').textContent=e.message}
    }
  }
  let anchor=0,clipboard=[]
  const bounds=()=>[Math.min(active,anchor),Math.max(active,anchor)+1]
  function range(i){
    const [a,b]=bounds()
    return i>=a&&i<b?[a,b]:[i,i+1]
  }
  function draggable(node,item,index){
    node.draggable=true
    node.ondragstart=e=>{
      drag={item,index}
      e.dataTransfer.setData('text/plain',item[1])
      e.dataTransfer.effectAllowed=index==null?'copy':'move'
    }
    node.ondragend=()=>{drag=null;mark(null)}
  }
  function mark(node){
    tray.querySelectorAll('.before,.replace').forEach(n=>n.classList.remove('before','replace'))
    node?.classList.add('before')
    tray.classList.toggle('over',!!drag)
  }
  function target(e){
    return [...tray.children].find(n=>{
      const r=n.getBoundingClientRect()
      return e.clientY<r.top||(e.clientY<=r.bottom&&e.clientX<r.left+r.width/2)
    })
  }
  tray.ondragover=e=>{
    if(!drag)return
    e.preventDefault()
    const middle=dropCenter(e)
    mark(middle?null:target(e))
    middle?.classList.add('replace')
  }
  function dropCenter(e){
    if(drag?.index!=null)return
    const node=e.target.closest('.tokens > span')
    if(!node)return
    const r=node.getBoundingClientRect(),x=(e.clientX-r.left)/r.width
    if(x>.25&&x<.75)return node
  }
  tray.ondrop=e=>{
    if(!drag)return
    e.preventDefault()
    const {index,item}=drag
    const middle=dropCenter(e)
    const node=middle||target(e)
    let at=node?[...tray.children].indexOf(node):seq.length
    const next=seq.slice()
    if(index!=null){
      const [a,b]=range(index)
      const block=next.splice(a,b-a)
      at-=Math.max(0,Math.min(at,b)-a)
      next.splice(at,0,...block)
    }else next.splice(at,middle?1:0,item)
    drag=null
    mark(null)
    change(next,at)
  }
  function select(i,focus=true,extend=false){
    active=Math.min(seq.length-1,Math.max(0,i))
    if(!extend)anchor=active
    splits.hidden=true
    revision++
    tray.querySelectorAll('.chip').forEach((b,j)=>b.setAttribute('aria-pressed',j>=Math.min(active,anchor)&&j<=Math.max(active,anchor)))
    if(focus)(tray.children[active]?.querySelector('.chip')||tray).focus()
  }
  function paint(index,focus=true){
    revision++
    tray.replaceChildren()
    seq.forEach(([id,p],i)=>{
      const box=document.createElement('span')
      box.classList.toggle('overflow',i>=limit)
      const b=chip(box,id,p,e=>e.shiftKey?select(i,true,true):split(i))
      b.title='Drag to move · click to split'
      draggable(b,seq[i],i)
      const remove=button(box,'×',()=>change(seq.toSpliced(i,1),i))
      remove.className='remove'
      remove.setAttribute('aria-label','Remove '+p)
      tray.append(box)
    })
    el('.undo').disabled=!undo.length
    el('.redo').disabled=!redo.length
    updateLimits()
    select(index,focus)
    reflect()
    persist()
  }
  function change(next,index=next.length-1,focus=true,clear=false){
    if(next.length>1024){notice.textContent='Edit limit reached. Remove some tokens.';return}
    undo.push([seq,active,original,source])
    if(undo.length>80)undo.shift()
    redo=[]
    if(clear){original=[];source='';resetDraft()}
    seq=next
    paint(index,focus)
  }
  function restore(from,to){
    if(!from.length)return
    to.push([seq,active,original,source])
    const [old,i,base,text]=from.pop()
    original=base;source=text
    seq=old
    paint(i)
  }
  el('.undo').onclick=()=>restore(undo,redo)
  el('.redo').onclick=()=>restore(redo,undo)
  el('.clear').onclick=()=>change([],0,true,true)
  el('.discard').onclick=()=>{select(active,false);resetDraft();updateLimits();persist()}
  el('.editText').onclick=async()=>{
    const n=revision
    try{
      const text=await decodeOf(seq)
      if(n!==revision)return
      input.value=text
      input.oninput()
      input.focus()
      input.select()
    }catch(e){notice.textContent=e.message}
  }
  el('.close').onclick=()=>select(active)
  input.oninput=()=>{
    dirty=input.value.length>0;revision++;splits.hidden=true
    updateLimits();persist()
  }
  input.onkeydown=e=>{
    if(e.isComposing)return
    if(e.key==='Escape'){e.stopPropagation();el('.discard').click()}
    if(e.key==='Enter'&&!e.shiftKey&&dirty){e.preventDefault();tokenize()}
  }
  async function tokenize(){
    splits.hidden=true
    const n=++revision
    try{
      if([...input.value].length>1800)throw Error('Shorten the draft to 1,800 characters. Your tokens are unchanged.')
      const data=await api('/sequence',{model:kind,text:input.value})
      if(n!==revision)return
      const next=data.ids.map((id,i)=>[id,data.pieces[i]])
      if(seq.length||dirty){undo.push([seq,active,original,source]);if(undo.length>80)undo.shift();redo=[]}
      source=input.value;original=seq=next;resetDraft();paint(0,false)
    }catch(e){if(n===revision){dirty=true;updateLimits();notice.className='notice error';notice.textContent=e.message}}
  }
  let rowObserver
  function split(i){
    select(i)
    inspectToken(i)
    const n=revision,[piece,label]=seq[i]
    const sentinel=el('.sentinel')
    let offset=0n,loading=false,more=true
    splits.hidden=false
    el('.splits b').textContent=label+' · #'+piece
    rows.textContent='Looking up alternatives…'
    async function load(){
      if(loading||!more||revision!==n)return
      loading=true
      try{
        const data=await api('/spellings',{model:kind,ids:seq.map(x=>x[0]),index:i,offset:String(offset)})
        if(n!==revision)return
        if(!offset){
          rows.replaceChildren()
          const row=el('.merge')
          row.replaceChildren()
          for(const [start,id,p] of data.merges||[]){
            const b=button(row,'Merge '+(start<i?'← ':'→ ')+p,()=>change(seq.toSpliced(start,2,[id,p]),start))
            b.title='Merge adjacent pieces into '+p+' #'+id
          }
          merged=row.children.length>0
          row.hidden=!merged||mode!=='spell'
        }
        for(const [ids,labels] of data.rows){
          if(ids.length===1)continue
          const b=button(rows,'',()=>{
            if(revision===n)change(seq.toSpliced(i,1,...ids.map((id,k)=>[id,labels[k]])),i)
          })
          labels.forEach((p,k)=>{
            const span=document.createElement('span'),small=document.createElement('small')
            small.textContent='#'+ids[k]
            span.append(p,small);b.append(span)
          })
        }
        offset=BigInt(data.next)
        more=offset<BigInt(data.total)
        if(!more&&!rows.children.length)rows.textContent='No smaller spelling preserves the text.'
        sentinel.hidden=!more
        if(more){rowObserver.unobserve(sentinel);rowObserver.observe(sentinel)}
      }catch(e){if(n===revision){rows.textContent=e.message;button(rows,'Try again',load)}}
      finally{loading=false}
    }
    rowObserver?.disconnect()
    rowObserver=new IntersectionObserver(entries=>{if(entries.some(e=>e.isIntersecting))load()})
    rowObserver.observe(sentinel)
    sentinel.hidden=true
    load()
  }
  el('.build').onclick=tokenize
  const section=tray.closest('section')
  document.addEventListener('keydown',e=>{
    if(section.hidden||e.isComposing)return
    const key=e.key,mod=e.ctrlKey||e.metaKey
    if(key==='Escape'&&(section.contains(e.target)||!splits.hidden)){select(active);return}
    if(e.target.matches('input,textarea,select')||e.target.isContentEditable)return
    if(key==='/'){e.preventDefault();el('.lookup').focus();return}
    if(mod&&['z','y'].includes(key.toLowerCase())){
      e.preventDefault();el(e.shiftKey||key.toLowerCase()==='y'?'.redo':'.undo').click();return
    }
    if(!splits.hidden&&mode==='spell'&&(tray.contains(e.target)||rows.contains(e.target))&&['ArrowDown','ArrowUp'].includes(key)){
      e.preventDefault()
      const buttons=[...rows.querySelectorAll('button')]
      const j=buttons.indexOf(e.target)+(key==='ArrowDown'?1:-1)
      if(j<0)tray.children[active]?.querySelector('.chip').focus()
      else buttons[Math.min(j,buttons.length-1)]?.focus()
      return
    }
    if(!tray.contains(e.target))return
    if(!seq.length){
      if(mod&&key.toLowerCase()==='v'&&clipboard.length){e.preventDefault();change(clipboard.slice())}
      return
    }
    const index=[...tray.children].indexOf(e.target.closest('.tokens > span'))
    const i=index<0?Math.max(0,active):index
    const [a,b]=range(i),block=seq.slice(a,b)
    if(mod&&['a','c','x','v','d'].includes(key.toLowerCase())){
      e.preventDefault()
      const op=key.toLowerCase()
      if(op==='a'){anchor=0;select(seq.length-1,true,true);return}
      if(op==='c'||op==='x')clipboard=block
      if(op==='x')change(seq.toSpliced(a,b-a),a)
      if(op==='d'||op==='v'){
        const items=op==='d'?block:clipboard
        if(items.length&&items.length+seq.length<=1024)change(seq.toSpliced(b,0,...items),b+items.length-1)
      }
      return
    }
    if(key==='ArrowLeft'||key==='ArrowRight'){
      e.preventDefault()
      const j=Math.max(0,Math.min(seq.length-1,i+(key==='ArrowLeft'?-1:1)))
      const d=key==='ArrowLeft'?-1:1
      if(e.shiftKey&&mod)select(j,true,true)
      else if(e.shiftKey){
        if(a+d>=0&&b+d<=seq.length){
          change(seq.toSpliced(a,b-a).toSpliced(a+d,0,...block),b+d-1)
          anchor=a+d;select(b+d-1,true,true)
        }
      }else select(j)
    }else if(key==='Home'||key==='End'){e.preventDefault();select(key==='Home'?0:seq.length-1)}
    else if(key==='Delete'||key==='Backspace'){e.preventDefault();change(seq.toSpliced(a,b-a),key==='Backspace'?a-1:a)}
    else if(mod&&key.toLowerCase()==='d'){e.preventDefault();change(seq.toSpliced(i,0,seq[i]),i+1)}
    else if(key==='Enter'&&e.target===tray){e.preventDefault();split(i)}
  })
  function restoreRun(run){
    undo.push([seq,active,original,source]);redo=[]
    seedInput.value=run.seed??42
    resetDraft();source=run.source;original=run.original;seq=run.seq;paint(0)
  }
  const record=historyPanel(kind,el,restoreRun)
  window.addEventListener('recovered',({detail:{body,result,context}})=>{
    if(body.kind===kind)record({...context,seed:result.seed??body.seed??42,decoded:result.decoded,images:result.images})
  })
  go.onclick=()=>{
    if(go.disabled||!seedInput.reportValidity())return
    const seed=seedInput.valueAsNumber
    const snapshot={seq,original,source,kind,seed,time:new Date().toISOString()}
    submit({kind,ids:seq.map(x=>x[0]),seed},r=>record({...snapshot,decoded:r.decoded,images:r.images}),snapshot)
  }
  return ()=>{if(!revision){
    if(draft){
      source=draft.source;original=draft.original;seq=draft.seq
      dirty=!!draft.dirty;input.value=dirty?draft.text:'';paint(draft.active,false)
    }else tokenize()
    dictionary(el('aside'),kind,item=>change([...seq,item],seq.length,false),draggable)
  }}
}
