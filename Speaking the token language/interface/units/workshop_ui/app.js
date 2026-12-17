import {compare,exportText} from './experiments.js'
import {textLab} from './text.js'
import {editor,chip} from './editor.js'
import {initMap} from './map.js'
const $ = s=>document.querySelector(s)
const status = $('#status')
const student = sessionStorage.student ||= Array.from(crypto.getRandomValues(new Uint32Array(4))).join('-')
function report(message,error=false){
  status.textContent=message
  status.hidden=message==='Ready'
  status.classList.toggle('error',error)
}
export async function api(url,body){
  const options=body?{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(body)}:{}
  const res=await fetch(url,{...options,signal:AbortSignal.timeout(30000),cache:'no-store'})
  const transient=res.status===408||res.status>=500
  let data
  try{data=await res.json()}
  catch{
    throw Object.assign(Error('The workshop did not return a valid response.'),{retry:transient||res.ok})
  }
  if(!res.ok)throw Object.assign(Error(typeof data.detail==='string'?data.detail:data.detail?.[0]?.msg||'Request failed'),{retry:transient})
  return data
}

async function connected(url,body){
  let delay=750
  for(;;){
    try{return await api(url,body)}
    catch(e){
      if(!e.retry&&!(e instanceof TypeError)&&e.name!=='TimeoutError'&&e.name!=='AbortError')throw e
      report('Disconnected · reconnecting…')
      await new Promise(resolve=>setTimeout(resolve,delay+Math.random()*250))
      delay=Math.min(8000,delay*2)
    }
  }
}

function requestId(){
  return Array.from(crypto.getRandomValues(new Uint8Array(16)),b=>b.toString(16).padStart(2,'0')).join('')
}
export function button(root,label,click){
  const b=document.createElement('button')
  b.textContent=label
  b.onclick=click
  root.append(b)
  return b
}
const badge=$('#queueCount')
async function pollQueue(){
  try{
    const data=await api('/classroom')
    const n=(data.running?1:0)+data.waiting
    badge.hidden=!n
    badge.textContent=n
  }catch{}
}
$('#classroom').onclick=pollQueue
setInterval(pollQueue,4000)
pollQueue()
$('#helpBtn').onclick=()=>{
  const d=document.createElement('dialog')
  d.className='keysDialog'
  const h=document.createElement('h3')
  h.textContent='Keyboard'
  d.append(h)
  for(const [key,action] of [
    ['Shift-click / Ctrl + Shift + ←→','select a range of tokens'],
    ['Ctrl + A / C / X / V','select all · copy · cut · paste'],
    ['Enter','split token · apply choice'],
    ['↑ ↓','browse split choices'],
    ['Delete / Backspace','remove selection'],
    ['Ctrl + D','duplicate'],
    ['Ctrl + Z / Ctrl + Shift + Z','undo · redo'],
    ['Esc','close the token panel'],
    ['/','search the dictionary'],
  ]){
    const k=document.createElement('b'),v=document.createElement('span')
    k.textContent=key;v.textContent=action
    d.append(k,v)
  }
  button(d,'Close ×',()=>d.close())
  d.onclose=()=>d.remove()
  document.body.append(d)
  d.showModal()
}
const cancel=$('#cancel')
let busy=false
async function submit(body,done,context,recover){
  if(busy)return report('One request at a time. Your job is still running.')
  busy=true;document.body.dataset.busy='1'
  const controls=[...document.querySelectorAll('.studio .go,#next,#more,#compare')]
  controls.forEach(b=>b.setAttribute('aria-busy','true'))
  try{
    report('Submitting…')
    const request_id=recover?.request_id||requestId()
    let key=recover?.key
    if(!key){
      sessionStorage.pendingJob=JSON.stringify({request_id,body,context})
      key=(await connected('/jobs',{student,...body,request_id})).key
    }
    sessionStorage.pendingJob=JSON.stringify({key,request_id,body,context})
    cancel.onclick=async()=>{
      try{await api('/jobs/'+key+'/cancel',{});cancel.hidden=true}
      catch(e){report(e.message,true)}
    }
    const start=Date.now()
    for(;;){
      const result=await connected('/jobs/'+key)
      if(result.error)throw Error(result.error)
      if(result.ahead===undefined){
        if(recover)window.dispatchEvent(new CustomEvent('recovered',{detail:{body,result,context}}))
        else done(result)
        report('Ready');break
      }
      cancel.hidden=!result.waiting
      report(result.waiting?result.ahead+' ahead · about '+Math.max(1,result.eta)+'s':'Running · '+body.kind+' · '+Math.floor((Date.now()-start)/1000)+'s')
      await new Promise(resolve=>setTimeout(resolve,750))
    }
  }catch(e){report(e.message,e.message!=='Canceled')}
  finally{
    delete sessionStorage.pendingJob;busy=false;delete document.body.dataset.busy
    cancel.hidden=true;controls.forEach(b=>b.removeAttribute('aria-busy'))
  }
}
textLab(submit,body=>api('/check',{student,...body}))
$('#compareText').onclick=()=>compare($('#sentence').value,submit)
$('#saveText').onclick=exportText
function promptTab(kind,title){
  const section=document.createElement('section')
  section.hidden=true
  section.append($('#prompt').content.cloneNode(true))
  $('main').append(section)
  const el=s=>section.querySelector(s)
  el('h2').textContent=title
  section.className='studio'
  return editor(kind,el,submit)
}
const loads=[()=>{},initMap,promptTab('xl','Prompt SDXL · CLIP tokenizer'),promptTab('sana','Prompt SANA · Gemma 2 tokenizer')]
const tabs=[...document.querySelectorAll('nav button')]
tabs.forEach((tab,i)=>tab.onclick=()=>{
  tabs.forEach((b,j)=>b.classList.toggle('active',i===j))
  document.querySelectorAll('section').forEach((s,j)=>s.hidden=i!==j)
  sessionStorage.openTab=i
  loads[i]()
})
tabs[Number(sessionStorage.openTab)||0].click()
if(sessionStorage.pendingJob){
  const job=JSON.parse(sessionStorage.pendingJob)
  submit(job.body,null,job.context,job)
}
new ResizeObserver(([entry])=>document.documentElement.style.setProperty('--header-height',entry.target.offsetHeight+'px')).observe($('header'))
