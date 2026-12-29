// Offline smoke test for local selection, empty states and dynamic figure links.
const fs=require('fs'),vm=require('vm'),path=require('path'),assert=require('assert')
const base=process.argv[2]
const html=fs.readFileSync(path.join(base,'final_report.html'),'utf8')
const ids={}
for (let m of html.matchAll(/id="([^"]+)"/g)) ids[m[1]]={}
ids.mode.value='F'
ids.step.value='50'
ids.cohort.value='test'
ids.paths.appendChild=x=>{ids[x.id]=x}
Object.assign(ids.view,{length:28,selectedIndex:0,selectedOptions:[{textContent:'test'}],
 get value(){return String(this.selectedIndex+1).padStart(2,'0')}})
vm.runInNewContext(html.split('<script>')[1].split('</script>')[0],{document:{getElementById:k=>ids[k],createElement:()=>({lastElementChild:{}})}})
for(const mode of ['F','R','F_AC0'])for(const cohort of ['test','confirm']){
 ids.mode.value=mode
 ids.cohort.value=cohort
 for(const step of [0,15,16,20,30,40,44,50]){
  ids.slider.value=step
  ids.slider.oninput()
  let links=[...ids.overview.innerHTML.matchAll(/href="([^"]+)"/g)]
  assert.equal(links.length,({15:1,16:0,40:3,44:0})[step]??6)
  for(let m of links)assert(fs.existsSync(path.join(base,m[1])))
  assert.equal((ids.path4.lastElementChild.innerHTML.match(/<tr>/g)||[]).length,52)
  if(mode=='R'&&step==15&&cohort=='test')assert(ids.overview.innerHTML.includes('0.28269'))
 }
}
for(let i=0;i<28;i++){
 ids.next.onclick()
 for(let p of [ids.datafile.href,ids.original.href])assert(fs.existsSync(path.join(base,p)),p)
}
assert.equal(ids.view.selectedIndex,0)
console.log('OK: 48 views, 6 expandable paths, 28 figure and data links')

