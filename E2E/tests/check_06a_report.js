// Exercise the actual embedded report script with the offline DOM subset it uses.
const fs=require('node:fs'), path=require('node:path'), vm=require('node:vm'), assert=require('node:assert/strict')
const v=process.argv[2],html=fs.readFileSync(path.join(v,'final_report.html'),'utf8')
assert(!html.includes('@@')&&!/https?:\/\//.test(html))
const images=[...html.matchAll(/<img [^>]*src="([^"]+)"/g)]
assert.equal(new Set(images.map(m=>m[1])).size,34)
for(const [,k] of html.matchAll(/(?:href|src)="([^"]+)"/g)){
  if(k.startsWith('#'))assert(html.includes('id="'+k.slice(1)+'"'),k)
  else assert(fs.statSync(path.join(v,k)).isFile())
}
const nodes={}
for(const key of ['snr','slot','rx','cohort','status','rows']){
  assert(html.includes('id="'+key+'"'))
  nodes[key]={addEventListener(type,fn){assert.equal(type,'change');this.dispatch=fn}}
  const select=html.split('<select id="'+key+'">')[1]
  if(select){
    const opts=select.split('</select>')[0].match(/<option[^>]*>[^<]+/g)
    const op=opts.find(x=>x.includes('selected'))||opts[0]
    nodes[key].value=(op.match(/value="([^"]+)"/)||op.match(/>([^<]+)/))[1]
  }
}
const context={document:{getElementById:id=>nodes[id]}}
const run=code=>vm.runInNewContext(code,context)
run(html.split('<script>')[1].split('</script>')[0])
assert(nodes.status.textContent.includes('升高 3.993%'))
assert.equal(run('entries.length'),3864)
let n=0,seen=0
for(const snr of ['clean','35','30','25','20','15','10'])for(let i=1;i<=6;i++)
for(const rx of ['RX0','RX1'])for(const cohort of ['test','fresh','confirm']){
  for(const [k,val] of Object.entries({snr,slot:String(i),rx,cohort}))nodes[k].value=val
  nodes.snr.dispatch()
  const text=nodes.rows.innerHTML,count=(text.match(/<tr>/g)||[]).length
  assert.equal(count,2*([0,8,8,7,7,9,7][i]))
  assert.equal((text.match(/class="best"/g)||[]).length,2)
  assert(!/undefined|NaN|Infinity/.test(text+nodes.status.textContent))
  assert(text.includes('04C')&&text.includes('05'))
  n++
  seen+=count
}
assert.equal(seen,3864)
console.log(n,'filters tested,',seen,'rows,',images.length,'images and local links verified')
