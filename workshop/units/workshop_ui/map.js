import {api,button} from './app.js'
import {chip} from './editor.js'
import {dictionary} from './dictionary.js'
let initialized=false
export function initMap(){
  if(initialized)return
  initialized=true
  const $=s=>document.querySelector(s)
  const canvas=$('canvas'),ctx=canvas.getContext('2d')
  const info=$('#info'),query=$('#idea'),space=$('#space'),box=$('#related')
  let points=[],zoom=1,dx=0,dy=0,focus,hover,drag,related=[],selection=0,timer
  const history=[],pinned={sana:[],xl:[]}
  let cursor=-1,metricsVersion=0
  function saveView(){
    if(history[cursor])Object.assign(history[cursor],{dx,dy,zoom})
  }
  function remember(id,piece,back){
    if(back)({dx,dy,zoom}=back)
    else{
      history.splice(cursor+1)
      history.push({id,piece,model:space.value,dx,dy,zoom})
      if(history.length>60)history.shift()
      cursor=history.length-1
    }
    $('#prev').disabled=cursor<=0
    $('#fwd').disabled=cursor>=history.length-1
    showPins()
  }
  function travel(step){
    saveView()
    const state=history[cursor+=step]
    if(space.value!==state.model){
      space.value=state.model
      dictionary($('#map aside'),space.value,([i,p])=>select(i,p))
    }
    query.value=state.piece
    if(state.piece)select(state.id,state.piece,state)
    else overview(state)
  }
  $('#prev').onclick=()=>travel(-1)
  $('#fwd').onclick=()=>travel(1)
  $('#fit').onclick=()=>{zoom=1;dx=dy=0;draw()}
  function toggle(id,p){
    if(id===null)return
    const pins=pinned[space.value],i=pins.findIndex(x=>x[0]===id)
    if(i>=0)pins.splice(i,1)
    else if(pins.length<6)pins.push([id,p])
    else {info.textContent='Remove a pin to compare another token.';return}
    showPins();draw()
    try{
      const key='pins-'+space.value,rest=new Map(JSON.parse(localStorage.getItem(key)||'[]'))
      if(i>=0)rest.delete(id)
      else{
        if(rest.size>23)rest.delete(rest.keys().next().value)
        rest.set(id,p)
      }
      localStorage.setItem(key,JSON.stringify([...rest]))
      window.dispatchEvent(new CustomEvent('pinchange',{detail:space.value}))
    }catch{}
  }
  $('#pin').onclick=()=>{if(focus)toggle(...focus)}
  async function showPins(){
    const n=++metricsVersion,pins=pinned[space.value],root=$('#pins'),out=$('#metrics div')
    root.replaceChildren();out.replaceChildren()
    $('#pin').disabled=focus?.[0]==null
    $('#pin').textContent=pins.some(x=>x[0]===focus?.[0])?'Unpin':'Pin'
    for(const [id,p] of pins){
      button(root,p+' #'+id,()=>select(id,p))
      button(root,'×',()=>toggle(id,p)).ariaLabel='Unpin '+p
    }
    $('#metrics').hidden=pins.length<2
    if(pins.length<2)return
    try{
      const data=await api('/distances?model='+space.value+'&ids='+pins.map(x=>x[0]).join(','))
      if(n!==metricsVersion)return
      for(const {a,b,cos,shared} of data){
        const row=document.createElement('div')
        row.textContent=pins[a][1]+' ↔ '+pins[b][1]+' · '+cos.toFixed(3)+' · '+(shared.length?'Shared ':'No shared top-80 neighbors')
        for(const [i,p] of shared)button(row,p,()=>select(i,p))
        out.append(row)
      }
    }catch(e){out.textContent=e.message}
  }
  const maps=new Map()
  let base, matches=[],lastSearch
  function loadMap(model){
    if(!maps.has(model))maps.set(model,api('/map.json?model='+model).then(({tokens})=>{
      const ranges=[3,4].map(k=>{
        const values=tokens.map(p=>p[k]),lo=Math.min(...values),hi=Math.max(...values)
        return value=>.92*((value-lo)/(hi-lo)-.5)
      })
      const byId=new Map()
      for(const p of tokens){
        p.u=ranges[0](p[3]);p.v=ranges[1](p[4])
        byId.set(p[0],p)
      }
      return {model,tokens,byId,ranges,extra:new Map()}
    }).catch(e=>{maps.delete(model);throw e}))
    return maps.get(model)
  }
  function position([id,piece],positions){
    if(base.byId.has(id))return base.byId.get(id)
    if(!base.extra.has(id)){
      const [x,y]=positions[id]
      base.extra.set(id,Object.assign([id,piece,'estimated'],{u:base.ranges[0](x),v:base.ranges[1](y),estimated:true}))
    }
    return base.extra.get(id)
  }
  function world(){
    const extras=new Set([...matches,...related].filter(p=>p.estimated))
    for(const [id] of pinned[base.model])if(base.extra.has(id))extras.add(base.extra.get(id))
    return [...points,...extras]
  }
  $('#links').onchange=draw
  function draw(){
    const w=canvas.clientWidth,h=canvas.clientHeight
    if(!w)return
    canvas.width=w*devicePixelRatio
    canvas.height=h*devicePixelRatio
    ctx.scale(devicePixelRatio,devicePixelRatio)
    ctx.font='13px monospace'
    if(!base)return
    const visible=world()
    for(const p of visible){
      p.x=w/2+dx+p.u*w*zoom
      p.y=h/2+dy+p.v*h*zoom
      if(p.x<0||p.y<0||p.x>w||p.y>h)continue
      if(p.estimated)continue
      ctx.fillStyle=focus===p||hover===p?'#da4020':(space.value==='xl'?p[1].endsWith('</w>'):p[1].startsWith('▁'))?'#317452aa':'#585aa588'
      ctx.beginPath()
      ctx.arc(p.x,p.y,p===focus||p===hover?6:Math.min(3,1.7*zoom),0,Math.PI*2)
      ctx.fill()

    }
    if(matches.length&&$('#links').checked){
      ctx.save()
      ctx.strokeStyle='#ad4a2680'
      for(const p of related){
        const source=matches.reduce((a,b)=>Math.hypot(a.x-p.x,a.y-p.y)<Math.hypot(b.x-p.x,b.y-p.y)?a:b)
        ctx.beginPath();ctx.moveTo(source.x,source.y);ctx.lineTo(p.x,p.y);ctx.stroke()
      }
      ctx.restore()
    }
    function marker(p,r,color){
      ctx.beginPath();ctx.arc(p.x,p.y,r,0,Math.PI*2)
      ctx.fillStyle=p.estimated?'#fff':color;ctx.fill()
      ctx.lineWidth=p.estimated?2:1;ctx.strokeStyle=p.estimated?color:'#fff';ctx.stroke()
    }
    for(const p of related)marker(p,5,'#da7116')
    for(const p of matches)marker(p,7,'#c32227')
    const pinPoints=visible.filter(p=>pinned[base.model].some(x=>x[0]===p[0]))
    ctx.save();ctx.strokeStyle='#ad7004';ctx.lineWidth=2
    for(const p of pinPoints){
      ctx.beginPath();ctx.arc(p.x,p.y,8,0,Math.PI*2);ctx.stroke()

    }
    ctx.restore()
    const occupied=[],labeled=new Set()
    function label(node,accent){
      if(!node||labeled.has(node)||node.x<0||node.y<0||node.x>w||node.y>h)return
      const text=node[1].slice(0,22)
      const width=ctx.measureText(text).width+8
      const x=Math.max(0,Math.min(w-width,node.x+6))
      for(const y of [node.y-19,node.y+4]){
        if(y<0||y+18>h||occupied.some(r=>x<r.end&&x+width>r.x&&Math.abs(y-r.y)<19))continue
        labeled.add(node)
        occupied.push({x,y,end:x+width})
        ctx.fillStyle=accent?'#fff5e9':'#ffffffdc'
        ctx.fillRect(x,y,width,18)
        ctx.fillStyle=accent?'#963913':'#637164'
        ctx.fillText(text,x+4,y+13)
        break
      }
    }
    label(hover,true)
    pinPoints.forEach(p=>label(p,true))
    matches.forEach(p=>label(p,true))
    related.forEach(p=>label(p,true))
    const wordEdge=base.model==='xl'?p=>p[1].endsWith('</w>'):p=>p[1].startsWith('▁')
    if(zoom>2)points.forEach(p=>{if(wordEdge(p))label(p,false)})
    if(zoom>4)points.forEach(p=>label(p,false))
    const p=hover||focus
    $('#point').textContent=p?(p[0]===null?'Query':'#'+p[0])+'  '+p[1]+' · '+p[2]:''
  }
  function setBase(data){
    base=data;points=data.tokens
    hover=focus=null;matches=[];related=[];lastSearch=null
    box.replaceChildren()
  }
  async function overview(back){
    if(!back)saveView()
    clearTimeout(timer)
    const n=++selection
    query.value=''
    try{
      const data=await loadMap(space.value)
      if(n!==selection)return
      setBase(data)
      $('#nearTitle').textContent='Nearest tokens'
      box.textContent='Search a word or phrase, or click a point on the map.'
      remember(null,'',back)
      info.textContent=''
      draw()
    }catch(e){if(n===selection)info.textContent=e.message}
  }
  function populate(){
    if(!lastSearch)return
    box.replaceChildren()
    const rows=lastSearch.results.filter(([id])=>!matches.some(p=>p[0]===id)).slice(0,8)
    related=rows.map(row=>position(row,lastSearch.positions))
    $('#nearTitle').textContent='Nearest tokens · cosine'
    for(const [id,p,score] of rows){
      const b=chip(box,id,p,e=>e.shiftKey?toggle(id,p):select(id,p))
      b.title='Shift-click to pin'
      b.append(score.toFixed(3))
    }
    draw()
  }
  async function select(id,piece,back){
    if(!back)saveView()
    clearTimeout(timer)
    const n=++selection
    if(id!==null)query.value=piece
    const params=new URLSearchParams({model:space.value,map_view:true})
    if(id===null)params.set('q',piece)
    else params.set('tid',id)
    info.textContent='Searching all embeddings…'
    try{
      const [data,result]=await Promise.all([loadMap(space.value),api('/semantic?'+params)])
      if(n!==selection)return
      setBase(data)
      lastSearch=result
      matches=result.matches.map(row=>position(row,result.positions))
      focus=matches.length===1?matches[0]:null
      remember(id,piece,back)
      info.textContent='8 closest to '+piece+(id!==null?'  #'+id:'')
      populate()
    }catch(e){if(n===selection)info.textContent=e.message}
  }
  function search(){
    const q=query.value.trim()
    if(!q)return overview()
    select(null,q)
  }
  query.oninput=()=>{clearTimeout(timer);selection++;timer=setTimeout(search,350)}
  $('#semantic').onsubmit=e=>{e.preventDefault();clearTimeout(timer);search()}
  $('#reset').onclick=()=>overview()
  function switchModel(){
    clearTimeout(timer)
    const q=query.value.trim()
    dictionary($('#map aside'),space.value,([i,p])=>select(i,p))
    if(q&&!q.startsWith('#'))search()
    else overview()
  }
  space.onchange=switchModel
  window.addEventListener('locate',({detail:{kind,id,p}})=>{
    space.value=kind
    dictionary($('#map aside'),kind,([i,v])=>select(i,v))
    select(id,p)
  })
  canvas.onwheel=e=>{
    e.preventDefault()
    // Below 1 the whole overview shrinks into the middle — useful on very
    // large screens and to see how islands relate at a glance.
    const z=Math.max(.15,Math.min(80,zoom*Math.exp(-e.deltaY*.002)))
    dx+=(e.offsetX-canvas.clientWidth/2-dx)*(1-z/zoom)
    dy+=(e.offsetY-canvas.clientHeight/2-dy)*(1-z/zoom)
    zoom=z
    draw()
  }
  canvas.onpointerdown=e=>{canvas.setPointerCapture(e.pointerId);drag=[e.offsetX-dx,e.offsetY-dy,e.offsetX,e.offsetY]}
  function nearest(e){
    let best=100,pick
    if(!base)return
    for(const p of [...matches,...related,...world()]){
      const d=(p.x-e.offsetX)**2+(p.y-e.offsetY)**2
      if(d<best){best=d;pick=p}
    }
    return pick
  }
  canvas.onpointermove=e=>{
    if(drag){dx=e.offsetX-drag[0];dy=e.offsetY-drag[1];hover=null}
    else{const next=nearest(e);if(hover===next)return;hover=next}
    draw()
  }
  canvas.onpointercancel=()=>drag=null
  canvas.onpointerup=e=>{
    const p=nearest(e)
    if(drag&&Math.hypot(e.offsetX-drag[2],e.offsetY-drag[3])<5&&p)e.shiftKey?toggle(...p):select(p[0],p[1])
    drag=null
  }
  new ResizeObserver(draw).observe(canvas)
  switchModel()
}
