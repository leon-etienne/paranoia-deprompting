const base=(process.env.WORKSHOP_URL||'http://127.0.0.1:8761').replace(/\/$/,'')
require('node:fs').mkdirSync('outputs',{recursive:true})
const {chromium}=require('playwright')
const assert=require('node:assert/strict')
;(async()=>{
 const b=await chromium.launch({channel:'chrome'})
 try{
  const p=await b.newPage({viewport:{width:1920,height:1080},deviceScaleFactor:1})
  p.setDefaultTimeout(12000)
  p.on('pageerror',e=>{console.error(e);process.exitCode=1})
  await p.goto(base+'/')
  const root=p.locator('section:visible'),q=s=>root.locator(s)
  for(const [width,height] of [[1920,1080],[1536,864],[1366,768],[2560,1440],[3840,2160],[390,844]]){
   await p.setViewportSize({width,height})
   for(let i=0;i<4;i++){
    await p.locator('nav button').nth(i).click()
    if(i===1){
     await p.fill('#idea','warm sunlight')
     await p.press('#idea','Enter')
     await p.locator('#related .chip').nth(7).waitFor()
    }
    if(i>=2){
     await q('.found .vrow').first().waitFor()
     await q('.tokens .chip').nth(1).click()
     await q('.nearMode').click()
     await q('.similar .chip').first().waitFor()
     if(width===1920&&process.env.IMAGES){
      await q('.go').click()
      await q('.gallery img').nth(3).waitFor({timeout:90000})
      await p.waitForFunction(()=>[...document.querySelectorAll('section:not([hidden]) .gallery img')].every(im=>im.naturalWidth))
     }
    }
    await p.evaluate(()=>new Promise(r=>requestAnimationFrame(()=>requestAnimationFrame(r))))
    const data=await root.evaluate(s=>{
     const h=x=>Math.round(s.querySelector(x)?.getBoundingClientRect().height||0)
     return [document.documentElement.scrollWidth-innerWidth,document.querySelector('header').offsetHeight,h('h2'),h('.tokens .chip'),h('.found .vrow'),h('.gallery'),s.querySelector('article').scrollHeight-s.querySelector('article').clientHeight]
    })
    if(width===1920||i===3)console.log(width,i,data.join(' '))
    assert.ok(data[0]<=1)
    if(width===1920)await p.screenshot({path:'outputs/layout-'+i+'.png'})
   }
  }
 }finally{await b.close()}
})().catch(e=>{console.error(e);process.exitCode=1})
