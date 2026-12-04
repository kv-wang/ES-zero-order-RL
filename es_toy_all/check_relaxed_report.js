const fs=require('fs'),path=require('path'),vm=require('vm'),assert=require('assert');
const page=fs.readFileSync(path.join(__dirname,'batch_ellipsoid_results/relaxed_optimizer/report.html'),'utf8');
const ids={};function element(){return {value:'',children:[],textContent:'',addEventListener(){},appendChild(x){this.children.push(x)},replaceChildren(){this.children=[]}}}
for(const id of ['regime','phase','case','search','count','results'])ids[id]=element();
ids.regime.value='b64';ids.phase.value='primary';ids.case.value='greedy_quad';
const context=vm.createContext({document:{getElementById:id=>ids[id],createElement:element}});
const scripts=[...page.matchAll(/<script>([\s\S]*?)<\/script>/g)];assert.equal(scripts.length,1);vm.runInContext(scripts[0][1],context);
const rows=vm.runInContext('DATA.rows',context);assert.equal(rows.length,336);const cases=[...new Set(rows.map(r=>r.case))];assert.equal(cases.length,8);
for(const regime of ['b64','b256','b256_long'])for(const phase of ['primary','matched'])for(const task of cases){
 ids.regime.value=regime;ids.phase.value=phase;ids.case.value=task;ids.search.value='';vm.runInContext('build()',context);
 assert.equal(ids.results.children.length,phase==='primary'?8:6);for(const row of ids.results.children){assert.equal(row.children.length,11);assert(row.children[1].textContent)}
}
ids.search.value='guard_no_veto';vm.runInContext('build()',context);assert.equal(ids.results.children.length,1);
assert.equal((page.match(/data:image\/png;base64,/g)||[]).length,6);
console.log(JSON.stringify({status:'PASS',rows:336,filter_combinations:48,embedded_figures:6}));
