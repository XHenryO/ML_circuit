const fs=require('fs'),vm=require('vm'),path=require('path'),assert=require('assert')
const base=process.argv[2],html=fs.readFileSync(path.join(base,'final_report.html'),'utf8')
const ids={mode:{value:'C_TG'},step:{value:50},cohort:{value:'test'},compare:{}}
vm.runInNewContext(html.split('<script>')[1].split('</script>')[0],{document:{getElementById:k=>ids[k]}})
for(const m of ['F','R','F_AC0','C_TG','C_TRANSFER'])for(const c of ['test','confirm','fresh'])for(const t of [0,1,5,10,15,20,30,40,50]){
 ids.mode.value=m
 ids.cohort.value=c
 ids.step.value=t
 ids.step.onchange()
 const links=[...ids.compare.innerHTML.matchAll(/href="([^"]+)"/g)]
 assert.equal(links.length,2*({15:1,40:3}[t]||6))
 for(const x of links)assert(fs.existsSync(path.join(base,x[1])))
}
const imgs=[...html.matchAll(/<img [^>]*src="([^"]+)"/g)]
assert.equal(imgs.length,34)
for(const m of imgs)assert(fs.existsSync(path.join(base,m[1])))
console.log('135 cross evaluations, receipt links and 34 offline figures OK')
