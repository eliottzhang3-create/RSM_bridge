const fs=require('fs'),path=require('path');
const {chromium}=require('C:/Program Files/WindowsApps/OpenAI.CodexPrimaryRuntime.v26-1112-737-0_26.1112.737.0_x64__3k8sg7r9htsxt/dependencies/node/node_modules/playwright');
(async()=>{
 const out=__dirname,errors=[],remote=[];
 const browser=await chromium.launch({executablePath:'C:/Program Files (x86)/Microsoft/Edge/Application/msedge.exe',headless:true});
 const page=await browser.newPage({viewport:{width:1440,height:1050},deviceScaleFactor:1});
 page.on('pageerror',e=>errors.push(String(e)));
 page.on('request',r=>{if(/^https?:/.test(r.url()))remote.push(r.url())});
 await page.goto('file:///'+path.join(out,'mizar-native-slots-analysis.html').replaceAll('\\','/'));
 await page.screenshot({path:path.join(out,'preview-overview.png')});
 const audit=[];
 for(const cohort of ['all','mmau','mmar'])for(const condition of ['clean','silence']){
  await page.selectOption('#cohort',cohort);await page.selectOption('#condition',condition);
  const state=await page.evaluate(()=>{
   const sections=[...document.querySelectorAll('section[id^="fig"]')];
   const invalid=[],bounds=[];
   sections.forEach(section=>{
    const visible=[...section.querySelectorAll('.variant')].filter(v=>!v.hidden);
    if(visible.length!==1)invalid.push(section.id+':'+visible.length);
    const svg=visible[0]?.querySelector('svg');
    if(svg)for(const text of svg.querySelectorAll('text')){
      const box=text.getBBox(),view=svg.viewBox.baseVal;
      if(box.x<-.5||box.y<-.5||box.x+box.width>view.width+.5||box.y+box.height>view.height+.5)
       bounds.push({figure:section.id,text:text.textContent,x:box.x,y:box.y,width:box.width});
    }
   });return {visible:sections.length,invalid,bounds};
  });audit.push({cohort,condition,...state});
 }
 await page.selectOption('#cohort','all');await page.selectOption('#condition','clean');
 for(const id of ['fig5','fig7','fig10'])await page.locator('#'+id).screenshot({path:path.join(out,'preview-'+id+'.png')});
 const download=page.waitForEvent('download');await page.locator('#fig7 .save-svg').click();
 const d=await download;await d.saveAs(path.join(out,'verified-download.svg'));
 await page.setViewportSize({width:390,height:844});await page.evaluate(()=>scrollTo(0,0));
 await page.screenshot({path:path.join(out,'preview-mobile.png')});
 const overflow=await page.evaluate(()=>({viewport:innerWidth,body:document.body.scrollWidth,
  chartScrollers:[...document.querySelectorAll('.variant:not([hidden]) .chart')].length}));
 const result={errors,remote,audit,mobile:overflow,download:d.suggestedFilename()};
 fs.writeFileSync(path.join(out,'browser-validation.json'),JSON.stringify(result,null,2));
 await browser.close();
 console.log(JSON.stringify({errors,remote,mobile:overflow,bounds:audit.flatMap(x=>x.bounds),states:audit.length}));
 if(errors.length||remote.length||audit.some(a=>a.invalid.length||a.bounds.length)||overflow.body>overflow.viewport+1)process.exitCode=1;
})().catch(e=>{console.error(e);process.exitCode=1});
