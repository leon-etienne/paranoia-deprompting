import {button} from './app.js'
import {chip} from './editor.js'
export const textExperiments=[]
const vis=p=>p===''?'∅':p.replaceAll(' ','␣').replaceAll('\n','↵').replaceAll('\t','⇥')
const bar=p=>Math.max(2,Math.log10(1+p*99)/2*100)
export function textLab(submit,check){
  const $=s=>document.querySelector(s),sentence=$('#sentence'),options=$('#options')
  let base=sentence.value,path=[],history=[],version=0,chat=false
  const paths={raw:[],chat:[]}
  const variable=()=>({kind:'variable',text:$('#template').value,
    values:$('#values').value.split(',').map(x=>x.trim()).filter(Boolean),count:+$('#amount').value})
  const prediction=kind=>({kind,text:base,chat,path:path.map(x=>x[1]),count:+$('#length').value})
  function limits(controls,body){
    const status=document.createElement('small')
    status.className='textLimit'
    status.setAttribute('role','status')
    controls[0].before(status)
    let timer,revision=0
    return ()=>{
      const n=++revision
      clearTimeout(timer)
      status.textContent=''
      const draft=body()
      controls.forEach(b=>b.disabled=false)
      timer=setTimeout(async()=>{
        try{
          if(draft.values?.length>12)throw Error('Use up to 12 values.')
          const {count}=await check(draft)
          if(n!==revision)return
          status.classList.remove('error')
          status.textContent=count>=400?count+' / 512 input tokens · ':''
        }catch(e){
          if(n!==revision)return
          status.textContent=e.message+' '
          status.classList.add('error')
          if(!e.retry&&!(e instanceof TypeError)&&e.name!=='TimeoutError')controls.forEach(b=>b.disabled=true)
        }
      },300)
    }
  }
  const checkPrompt=limits([$('#next'),$('#more')],()=>prediction('next'))
  const checkVariable=limits([$('#compare')],variable)
  for(const key of ['#template','#values','#amount'])$(key).addEventListener('input',checkVariable)
  $('#length').addEventListener('input',checkPrompt)
  function pane(v){
    $('#subNext').classList.toggle('active',v==='next')
    $('#subVar').classList.toggle('active',v==='var')
    $('#subNext').setAttribute('aria-selected',v==='next')
    $('#subVar').setAttribute('aria-selected',v==='var')
    $('#paneNext').hidden=v!=='next'
    $('#paneVar').hidden=v!=='var'
    sessionStorage.textPane=v
  }
  $('#subNext').onclick=()=>pane('next')
  $('#subVar').onclick=()=>pane('var')
  pane(sessionStorage.textPane==='var'?'var':'next')
  function syncMode(){
    $('#modeRaw').classList.toggle('active',!chat)
    $('#modeChat').classList.toggle('active',chat)
    $('#modeHint').textContent=chat
      ?'Assistant wraps your words in the chat template. The reply appears below, separate from your text.'
      :'Raw continues your words exactly as typed. Choosing a prediction extends the text itself.'
    $('#continuation').dataset.mode=chat?'chat':'raw'
  }
  function state(){return {base,path,chat}}
  function clear(){
    version++
    for(const id of ['#trail','#continuation','#options','#inputPieces'])$(id).replaceChildren()
  }
  function show(snapshot){
    clear()
    base=snapshot.base;path=snapshot.path;chat=!!snapshot.chat
    syncMode();checkPrompt()
    const reply=path.map(x=>x[0]).join('')
    sentence.value=base+(chat?'':reply)
    if(chat)$('#continuation').textContent=reply
    if(path.length){
      button($('#trail'),'← Back',()=>{show({...state(),path:path.slice(0,-1)});predict('next')})
      path.forEach(([piece,id],j)=>button($('#trail'),vis(piece),()=>{
        show({...state(),path:path.slice(0,j+1)});predict('next')
      }).title='#'+id)
      if(history.length>1)$('#branchList').open=true
    }
  }
  function switchMode(v){
    if(chat===v)return
    paths[chat?'chat':'raw']=path
    chat=v
    path=paths[v?'chat':'raw']
    show({...state()})
  }
  function predictions(r,at){
    show(at)
    const input=$('#inputPieces')
    r.pieces.forEach((v,i)=>{const span=document.createElement('span');span.textContent=v+' #'+r.input_ids[i];input.append(span)})
    let remaining=1
    for(const [piece,id,p] of r.options){
      remaining-=p
      const b=chip(options,id,vis(piece)+'  '+(100*p).toFixed(2)+'%',()=>{
        if(document.body.dataset.busy)return
        show({...at,path:[...at.path,[piece,id]]})
        predict('next')
      })
      b.style.setProperty('--chance',bar(p)+'%')
    }
    const note=document.createElement('p')
    note.textContent='Other tokens · '+(Math.max(0,remaining)*100).toFixed(2)+'%'
    options.append(note)
  }
  function predict(kind){
    const at=state(),n=version
    if(kind==='continue')$('#continuation').textContent=at.chat?path.map(x=>x[0]).join(''):''
    submit(prediction(kind),r=>{
      const record={kind,...at,result:r}
      textExperiments.push(record)
      if(r.options){
        const head=at.base.length>30?'…'+at.base.slice(-30):at.base
        const b=button($('#branches'),(at.chat?'Assistant':'Raw')+' · '+head+at.path.map(x=>vis(x[0])).join(''),()=>predictions(r,at))
        history.push(b)
        if(history.length>40)history.shift().remove()
        if($('#branches').children.length>1)$('#branchList').open=true
      }
      if(version!==n)return
      if(r.options)return predictions(r,at)
      const out=$('#continuation'),content=r.results[0]
      options.replaceChildren()
      const generated=document.createElement('mark')
      out.append(generated)
      const words=content.match(/\s*\S+|\s+$/gu)||[]
      let index=0
      function reveal(){
        if(n!==version||!generated.isConnected)return
        generated.textContent+=words[index++]||''
        if(index<words.length)setTimeout(reveal,32)
      }
      reveal()
      button(out,'Use continuation',()=>{sentence.value+=content;base=sentence.value;path=[];clear();checkPrompt()})
    },at)
  }
  const saved=JSON.parse(sessionStorage.textDraft||'null')
  function persist(){
    sessionStorage.textDraft=JSON.stringify({...state(),template:$('#template').value,values:$('#values').value})
  }
  if(saved){show(saved);$('#template').value=saved.template;$('#values').value=saved.values;checkVariable()}
  window.addEventListener('pagehide',persist)
  window.addEventListener('recovered',({detail:{body,result,context}})=>{
    if(body.kind==='variable')display({...body,result})
    if(body.kind==='next')predictions(result,context)
    if(body.kind==='continue')$('#continuation').textContent=result.results[0]
  })
  sentence.oninput=()=>{base=sentence.value;paths.raw=[];paths.chat=[];path=[];clear();checkPrompt()}
  $('#modeRaw').onclick=()=>switchMode(false)
  $('#modeChat').onclick=()=>switchMode(true)
  $('#next').onclick=()=>predict('next')
  $('#more').onclick=()=>predict('continue')
  function display(record){
    const {text,values,result:r}=record
    $('#results').replaceChildren()
    const starts=r.results.map(s=>Array.from(s))
    let diff=0
    while(starts[0][diff]!==undefined&&starts.every(s=>s[diff]===starts[0][diff]))diff++
    r.results.forEach((s,i)=>{
      const row=document.createElement('div'),label=document.createElement('b'),scores=document.createElement('small')
      label.textContent=values[i]+' · '+r.variables[i].join(' · ')
      const prompt=document.createElement('p')
      text.split('[Variable]').forEach((part,j)=>{
        if(j){const mark=document.createElement('mark');mark.textContent=values[i];prompt.append(mark)}
        prompt.append(part)
      })
      const u=document.createElement('u')
      if(starts.length>1)u.textContent=starts[i][diff]||''
      prompt.append(starts[i].slice(0,diff).join(''),u,starts[i].slice(diff+(u.textContent?1:0)).join(''))
      scores.textContent=r.first[i].map(([p,v])=>vis(p)+' '+(v*100).toFixed(1)+'%').join('  ·  ')
      row.append(label,prompt,scores);$('#results').append(row)
    })
  }
  $('#compare').onclick=()=>{
    const body=variable(),{text,values}=body
    submit(body,result=>{
      const record={kind:'variable',text,values,result}
      textExperiments.push(record);display(record)
      button($('#variableHistory'),'Run '+($('#variableHistory').children.length+1),()=>{
        $('#template').value=text;$('#values').value=values.join(', ');checkVariable();display(record)
      })
    })
  }
}
