// Set WORKSHOP_URL for the existing tunnel. Uses 15 isolated Chrome sessions and real GPU jobs.
const {chromium}=require('playwright')
const assert=require('node:assert/strict')
const url=process.env.WORKSHOP_URL||'http://127.0.0.1:8761'
// A fresh suffix avoids accidentally timing the server's exact result cache on repeat runs.
const suffix=' '+Date.now().toString().slice(-5).split('').join(' ')
const scenes=['amber stairs','glass hills','silver leaves','velvet islands','green snow','pearl forest','copper sky','violet salt'].map(s=>s+suffix)
const start=Date.now()
const seconds=since=>((Date.now()-since)/1000).toFixed(1)
;(async()=>{
 const b=await chromium.launch({channel:'chrome'})
 try{
  const errors=[]
  const participants=await Promise.all(Array.from({length:15},async(_,i)=>{
   const p=await b.newPage({viewport:{width:1920,height:1080}})
   p.setDefaultTimeout(120000)
   p.on('pageerror',e=>errors.push([i,e.message]))
   await p.goto(url,{waitUntil:'domcontentloaded'})
   const tab=i<8?2+i%2:i<12?0:1
   const kind=['text','map','xl','sana'][tab]
   const q=s=>p.locator('section:visible').locator(s)
   await p.locator('nav button').nth(tab).click()
   if(tab>=2){
    await q('.decoded').filter({hasText:'moon'}).waitFor()
    await q('.lookup').fill('sea')
    await q('.vrow mark').first().waitFor()
    await q('textarea').fill(scenes[i])
    await q('.build').click()
    await q('.decoded').filter({hasText:scenes[i].split(' ')[0]}).waitFor()
    await q('.tokens .chip').nth(1).click()
    await q('.rows button').first().click()
    await q('.delta').filter({hasText:'same decoded text'}).waitFor()
   }else if(tab===0){
    if(i===11){
     await p.click('#subVar')
     await p.fill('#values','Pearl, Copper, Opal'+suffix)
     await p.fill('#amount','10')
    }else await p.fill('#sentence','The light in room '+i+suffix+' was')
   }else{
    if(i===13)await p.selectOption('#space','xl')
    await p.locator('canvas').waitFor()
   }
   return {i,p,tab,kind,q}
  }))
  const ids=await Promise.all(participants.map(({p})=>p.evaluate(()=>sessionStorage.student)))
  assert.equal(new Set(ids).size,15)
  console.log('15 separate sessions ready in',seconds(start),'s')
  const go=Date.now()
  const states=await Promise.allSettled(participants.map(async({i,p,tab,kind,q})=>{
   if(tab>=2){
    if(i===0){
     await p.route('**/jobs/*',async r=>{
      await r.fulfill({status:502,contentType:'text/html',body:'Temporary tunnel failure'})
     },{times:1})
    }
    await q('.go').click()
    if(i===5){
     await p.waitForFunction(()=>sessionStorage.pendingJob&&JSON.parse(sessionStorage.pendingJob).key)
     await p.reload()
    }
    await q('.gallery img').nth(3).waitFor()
    await p.waitForFunction(size=>{
      const imgs=[...document.querySelectorAll('section:not([hidden]) .gallery img')]
      return imgs.length===4&&imgs.every(im=>im.naturalWidth===size&&im.naturalHeight===size)
    },tab===2?512:1024)
    assert.equal(await q('.caption').textContent(),await q('.decoded').textContent())
    const live=await q('.tokens small').allTextContents()
    assert.deepEqual(await p.evaluate(k=>JSON.parse(localStorage['runs-'+k])[0].seq.map(x=>'#'+x[0]),kind),live)
   }else if(tab===0){
    await p.click(i===11?'#compare':'#next')
    await p.locator(i===11?'#results small':'#options .chip').nth(i===11?2:11).waitFor()
   }else{
    await p.fill('#idea',['theater','liquid copper','electric garden'][i-12])
    await p.press('#idea','Enter')
    await p.locator('#related .chip').nth(7).waitFor()
    assert.equal(await p.locator('#related .chip').count(),8)
   }
   console.log(i,kind,seconds(go),'s')
  }))
  for(const [i,res] of states.entries())if(res.status==='rejected'){
   const p=participants[i].p
   console.error(i,res.reason.message.slice(0,200),await p.locator('#status').textContent())
  }
  assert.equal(states.filter(s=>s.status==='fulfilled').length,15)
  assert.deepEqual(errors,[])
  console.log('All 15 passed in',seconds(go),'s from simultaneous start. Includes a 502 and a reload.')
 }finally{await b.close()}
})().catch(e=>{console.error(e.message.replaceAll(url,'[workshop]').slice(0,550));process.exitCode=1})
