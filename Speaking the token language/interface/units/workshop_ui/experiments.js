import {api,button} from './app.js'
import {archives} from './history.js'
import {textExperiments} from './text.js'

export function download(blob,name){
  const link=document.createElement('a')
  link.download=name;link.href=URL.createObjectURL(blob);link.click()
  setTimeout(()=>URL.revokeObjectURL(link.href),30000)
}
export async function bundle(runs){
  const response=await fetch('/bundle',{method:'POST',headers:{'Content-Type':'application/json'},
    body:JSON.stringify({runs:runs.map(r=>r.images[0][0])})})
  if(!response.ok)throw Error('Image files unavailable on this host.')
  download(await response.blob(),'UNITS-'+runs.map(r=>r.kind).join('-')+'.zip')
}
export function attachExport(root,runs){
  const b=button(root,runs.length===1?'Download set':'Export comparison',async()=>{
    b.disabled=true
    try{await bundle(runs)}catch(e){b.textContent=e.message}
    finally{b.disabled=false}
  })
}
export function exportSession(){
  const data={created:new Date().toISOString(),runs:archives,text:textExperiments}
  download(new Blob([JSON.stringify(data,null,2)],{type:'application/json'}),'UNITS-session.json')
}
export function exportText(){
  download(new Blob([JSON.stringify(textExperiments,null,2)],{type:'application/json'}),'UNITS-text.json')
}
export async function compare(text,submit){
  const d=document.createElement('dialog')
  d.className='experiment'
  button(d,'Close ×',()=>d.close())
  d.onclose=()=>d.remove()
  const msg=document.createElement('p')
  msg.textContent='Tokenizing…';d.append(msg);document.body.append(d);d.showModal()
  try{
    const tokens=await api('/tokenizations?'+new URLSearchParams({text}))
    const names={text:'Gemma 4',xl:'SDXL · CLIP',sana:'SANA · Gemma 2'}
    msg.textContent='Same decoded text · '+text
    for(const [kind,{ids,pieces}] of Object.entries(tokens)){
      const row=document.createElement('div'),h=document.createElement('h3')
      h.textContent=names[kind]+' · '+ids.length+' tokens'
      row.append(h)
      pieces.forEach((v,i)=>{
        const span=document.createElement('span'),small=document.createElement('small')
        small.textContent='#'+ids[i];span.append(v,small);row.append(span)
      })
      d.append(row)
    }
    button(d,'Export tokens',()=>download(new Blob([JSON.stringify({text,tokens},null,2)],{type:'application/json'}),'tokenizations.json'))
    const status=document.createElement('p'),grid=document.createElement('div')
    grid.className='paired'
    const control=document.querySelector('#prompt').content.querySelector('.seedControl').cloneNode(true)
    const seedInput=control.querySelector('.seed')
    d.append(control)
    const run=button(d,'Generate both · 8 images',async()=>{
      if(document.body.dataset.busy||!seedInput.reportValidity())return
      const seed=seedInput.valueAsNumber
      run.disabled=seedInput.disabled=true
      const runs=[]
      for(const kind of ['xl','sana']){
        if(!d.open)return
        const {ids,pieces}=tokens[kind],seq=ids.map((id,i)=>[id,pieces[i]])
        const context={kind,source:text,seq,original:seq,seed,time:new Date().toISOString()}
        status.textContent='Generating '+names[kind]+'…'
        await submit({kind,ids,seed},result=>{
          const item={...context,images:result.images}
          runs.push(item)
          window.dispatchEvent(new CustomEvent('recovered',{detail:{body:{kind},context,result}}))
        },context)
        if(runs.length===0||runs.at(-1).kind!==kind){
          status.textContent=document.querySelector('#status').textContent
          run.disabled=seedInput.disabled=false;return
        }
      }
      status.textContent='SDXL on the left · SANA on the right · equal seed numbers use different model pipelines.'
      attachExport(status,runs)
      for(let i=0;i<4;i++)for(const r of runs){
        const [dir,file]=r.images[i],img=new Image(),card=document.createElement('figure')
        img.src='/images/'+dir+'/'+encodeURIComponent(file);img.alt=file
        card.append(img,names[r.kind]+' · '+(seed+i));grid.append(card)
      }
    })
    d.append(status,grid)
    status.textContent='Uses each model’s default tokenization of this text. Edited splits remain in the editor.'
    if(tokens.xl.ids.length>75||tokens.sana.ids.length>299){
      run.disabled=true;status.textContent='Shorten the input to fit both models.'
    }
  }catch(e){msg.textContent=e.message}
}

export async function importRun(file,kind){
  if(file.size>20*1024*1024)throw Error('Choose a smaller UNITS file.')
  let ids
  if(file.name.toLowerCase().endsWith('.json')){
    const data=JSON.parse(await file.text())
    ids=Array.isArray(data)?data.find(r=>r.model===kind)?.ids:data.tokens?.[kind]?.ids||data.runs?.[kind]?.[0]?.seq.map(x=>x[0])
  }else{
    const data=new Uint8Array(await file.arrayBuffer()),view=new DataView(data.buffer)
    const decode=new TextDecoder(),fields=new Map()
    for(let i=8;i+12<=data.length;){
      const size=view.getUint32(i)
      if(i+12+size>data.length)break
      if(decode.decode(data.slice(i+4,i+8))==='tEXt'){
        const [key,value]=decode.decode(data.slice(i+8,i+8+size)).split('\0')
        fields.set(key,value)
      }
      i+=12+size
    }
    if(fields.get('model')!==kind)throw Error('Use the matching prompt tab and an original UNITS PNG.')
    ids=JSON.parse(fields.get('ids'))
  }
  if(!Array.isArray(ids)||!ids.length||ids.length>1024||!ids.every(Number.isInteger))throw Error('No matching sequence.')
  const {text,pieces}=await api('/decode',{model:kind,ids})
  const seq=ids.map((id,i)=>[id,pieces[i]])
  return {source:text,seq,original:seq}
}
