const base=(process.env.WORKSHOP_URL||'http://127.0.0.1:8761').replace(/\/$/,'')
require('node:fs').mkdirSync('outputs',{recursive:true})
const {chromium}=require('playwright')
const assert=require('node:assert/strict')
;(async()=>{
 const b=await chromium.launch({channel:'chrome'})
 try{
  const p=await b.newPage({viewport:{width:1920,height:1080}})
  await p.addInitScript(()=>{
    const proto=CanvasRenderingContext2D.prototype,arc=proto.arc,scale=proto.scale
    proto.scale=function(...args){window.arcs=[];return scale.apply(this,args)}
    proto.arc=function(x,y,r,...args){window.arcs.push([x,y,r]);return arc.call(this,x,y,r,...args)}
  })
  await p.goto(base+'/')
  await p.locator('nav button').nth(1).click()
  assert.equal(await p.locator('#sideBySide').count(),0)
  const wait=async s=>p.locator('#info').filter({hasText:s}).waitFor()
  const coords=()=>p.evaluate(()=>window.arcs.filter(a=>a[2]<3).map(([x,y])=>[x,y]))
  for(const [model,count] of [['sana',5594],['xl',6425]]){
    await p.selectOption('#space',model)
    await p.click('#fit')
    await p.mouse.move(10,10)
    await p.waitForFunction(c=>window.arcs&&window.arcs.filter(a=>a[2]<3).length===c,count,{timeout:60000})
    assert.equal((await coords()).length,count)
    const canvas=p.locator('canvas')
    await canvas.hover()
    await p.mouse.wheel(0,-130)
    await p.waitForTimeout(200)
    await p.mouse.down();await p.mouse.move(670,510,{steps:5});await p.mouse.up()
    await p.mouse.move(10,10)
    const before=await coords()
    assert.ok(before.length<count&&before.length>100)
    for(const word of ['warm sunlight','ocean']){
      await p.fill('#idea',word);await p.press('#idea','Enter')
      await wait('closest to '+word)
      assert.deepEqual(await coords(),before)
      assert.ok(await p.evaluate(()=>window.arcs.some(a=>a[2]===7)))
    }
    await p.locator('#related button').first().click()
    await wait('#')
    assert.deepEqual(await coords(),before)
    await p.click('#links')
    assert.deepEqual(await coords(),before)
    await p.click('#reset')
    assert.deepEqual(await coords(),before)
    console.log(model,count,'overview points;',before.length,'on-screen points kept their coordinates')
  }
 }finally{await b.close()}
})().catch(e=>{console.error(e.message.slice(0,400));process.exitCode=1})
