import {attachExport} from './experiments.js'
import {button} from './app.js'
export const archives={}
const tokensOf=run=>run.seq.map(([,piece])=>piece).join(' · ')
const labelOf=run=>run.decoded?.trim()?run.decoded:tokensOf(run)
function showTokens(root,run){
  const spelling=tokensOf(run)
  if(spelling===labelOf(run))return
  const line=document.createElement('small')
  line.className='historyTokens'
  line.textContent=spelling
  root.append(line)
}
export function historyPanel(kind,el,restore){
  const gallery=el('.gallery'),panel=gallery.parentElement
  const entries=archives[kind]=JSON.parse(localStorage.getItem('runs-'+kind)||'[]')
  let current=entries[0]
  const toolbar=document.createElement('div'),timeline=document.createElement('div')
  toolbar.className='historyTools'
  timeline.className='timeline'
  gallery.before(toolbar);gallery.after(timeline)
  function save(){
    try{localStorage.setItem('runs-'+kind,JSON.stringify(entries))}
    catch{timeline.prepend('History storage full. Export your run.')}
  }
  function ago(iso){
    const s=(Date.now()-new Date(iso).getTime())/1000
    return s<90?'just now':s<3600?Math.max(1,Math.floor(s/60))+' min ago':s<86400?Math.floor(s/3600)+' h ago':new Date(iso).toLocaleDateString()
  }
  function view(){
    gallery.replaceChildren();toolbar.replaceChildren();timeline.replaceChildren()
    if(!current)return
    const caption=document.createElement('p')
    caption.textContent=labelOf(current)
    caption.className='caption'
    caption.title=tokensOf(current)
    toolbar.append(caption)
    showTokens(toolbar,current)
    button(toolbar,'Restore sequence',()=>restore(current))
    attachExport(toolbar,[current])
    for(let i=0;i<4;i++){
      const [dir,file]=current.images[i],url='/images/'+dir+'/'+encodeURIComponent(file)
      const card=document.createElement('div'),img=new Image(),link=document.createElement('a')
      img.alt=file;img.src=url
      link.download=file;link.href=url;link.textContent='↓ Seed '+((current.seed??42)+i)
      const open=button(card,'',()=>{
        const d=document.createElement('dialog'),large=img.cloneNode()
        button(d,'Close ×',()=>d.close())
        d.append(large,link.cloneNode(true));document.body.append(d)
        d.onclose=()=>d.remove();d.showModal()
      })
      open.title='Enlarge ⤢'
      open.append(img);card.append(link);gallery.append(card)
    }
    const heading=document.createElement('h3')
    heading.textContent='History · '+entries.length
    timeline.append(heading)
    if(entries.length>1)button(timeline,'Clear history',()=>{entries.length=0;current=null;save();view()}).className='clearRuns'
    for(const run of entries){
      const row=document.createElement('div')
      row.className='entry'
      const b=button(row,'',()=>{current=run;view()})
      const thumb=new Image(),[dir,file]=run.images[0]
      thumb.src='/images/'+dir+'/'+encodeURIComponent(file)
      thumb.loading='lazy';thumb.alt=''
      const text=document.createElement('span')
      text.textContent=labelOf(run)+' · Seed '+(run.seed??42)+' · '+ago(run.time)
      text.title=tokensOf(run)
      showTokens(text,run)
      b.append(thumb,text)
      b.classList.toggle('active',run===current)
      const rm=button(row,'×',e=>{
        e.stopPropagation()
        entries.splice(entries.indexOf(run),1)
        if(current===run)current=entries[0]||null
        save();view()
      })
      rm.className='entryRemove'
      rm.setAttribute('aria-label','Remove this run from history')
      timeline.append(row)
    }
  }
  view()
  return run=>{
    const previous=entries.findIndex(r=>r.images[0][0]===run.images[0][0])
    if(previous>=0)entries.splice(previous,1)
    entries.unshift(run);entries.splice(30);current=run
    view()
    save()
  }
}
