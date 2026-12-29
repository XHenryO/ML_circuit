const path=require('node:path'),fs=require('node:fs'),assert=require('node:assert/strict'),vm=require('node:vm')
const v=process.argv[2],html=fs.readFileSync(path.join(v,'final_report.html'),'utf8')
assert.equal((html.match(/<img /g)||[]).length,25)
for (const [,k] of html.matchAll(/(?:href|src)="([^"]+)"/g)){
 if(k.startsWith('#'))assert(html.includes('id="'+k.slice(1)+'"'),k)
 else if(!k.startsWith('https://'))assert(fs.statSync(path.join(v,k)).isFile(),k)
}
assert(!html.includes('src="http'))
const nodes={}
for(const k of ['snr','cohort','arm','slot','rows']) nodes[k]={value:({snr:'20',cohort:'test',arm:'05',slot:'3'})[k],addEventListener(_,f){this.render=f}}
vm.runInNewContext(html.split('<script>')[1].split('</script>')[0],{document:{getElementById:k=>nodes[k]}})
let n=0
for(const snr of ['clean','25','20','15'])for(const arm of ['05','04C'])for(const cohort of ['test','confirm'])for(let slot=1;slot<=6;slot++){
 for(const [k,x] of Object.entries({snr,arm,cohort,slot}))nodes[k].value=String(x)
 nodes.slot.render()
 const text=nodes.rows.innerHTML
 assert(!/undefined|NaN|Infinity/.test(text))
 assert.equal((text.match(/<tr>/g)||[]).length,4*[0,1,1,7,7,9,7][slot]);n++
}
console.log(n,'filters verified')

