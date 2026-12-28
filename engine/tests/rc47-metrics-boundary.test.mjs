import test from 'node:test';
import assert from 'node:assert/strict';
import {summarize} from '../scripts/benchmark.mjs';
import {updateHistory,saveNew} from '../scripts/history.mjs';
import {mkdtemp,readdir,rm} from 'node:fs/promises';
import {tmpdir} from 'node:os';
import {join} from 'node:path';
const env={OPENAI_API_KEY:'synthetic-secret-key'};
const row=()=>({provider:'ollama',model:'fixture',status:'ok',finish:'stop',latencyMs:12,verification:{kind:'number',passed:true}});
const targets=[{provider:'ollama',model:'fixture'}];
const report=r=>({results:[r]});
for(const [name,run,code] of [['benchmark',r=>summarize([report(r)],env),'invalid_benchmark_report'],['history',r=>updateHistory({report:report(r),targets},env),'invalid_history']]){
  test(name+' rejects dynamic model without reading getter',()=>{let reads=0;const r=row();Object.defineProperty(r,'model',{enumerable:true,get(){reads++;return reads>4?env.OPENAI_API_KEY:'fixture';}});assert.throws(()=>run(r),new RegExp(code));assert.equal(reads,0);});
  test(name+' rejects inherited identity',()=>{const r=row();delete r.model;Object.setPrototypeOf(r,{model:'fixture'});assert.throws(()=>run(r),new RegExp(code));});
  test(name+' rejects dynamic latency without reading getter',()=>{let reads=0;const r=row();Object.defineProperty(r,'latencyMs',{enumerable:true,get(){reads++;return 12;}});assert.throws(()=>run(r),new RegExp(code));assert.equal(reads,0);});
  test(name+' rejects dynamic verification without reading getter',()=>{let reads=0;const r=row();Object.defineProperty(r.verification,'passed',{enumerable:true,get(){reads++;return true;}});assert.throws(()=>run(r),new RegExp(code));assert.equal(reads,0);});
  test(name+' ignores unrelated text accessors',()=>{const r=row();Object.defineProperty(r,'text',{enumerable:true,get(){throw Error('must not read');}});const result=run(r);assert.ok(!JSON.stringify(result).includes('must not read'));});
}
test('benchmark rejects accessor array entries without executing them',()=>{let reads=0;const rows=[row()];Object.defineProperty(rows,'0',{enumerable:true,get(){reads++;return row();}});assert.throws(()=>summarize([{results:rows}],env),/invalid_benchmark_report/);assert.equal(reads,0);});
test('history rejects accessor array entries without executing them',()=>{let reads=0;const rows=[row()];Object.defineProperty(rows,'0',{enumerable:true,get(){reads++;return row();}});assert.throws(()=>updateHistory({report:{results:rows},targets},env),/invalid_history/);assert.equal(reads,0);});
test('history rejects dynamic target without executing getter',()=>{let reads=0;const t={...targets[0]};Object.defineProperty(t,'model',{enumerable:true,get(){reads++;return 'fixture';}});assert.throws(()=>updateHistory({report:report(row()),targets:[t]},env),/invalid_history/);assert.equal(reads,0);});
test('history does not create file from dynamic previous metric',async()=>{const dir=await mkdtemp(join(tmpdir(),'sumai-metrics-'));try{let reads=0;const r=row();Object.defineProperty(r,'latencyMs',{enumerable:true,get(){reads++;return 12;}});await assert.rejects(saveNew(join(dir,'state.json'),{schemaVersion:1,runs:[report(r)]},env),/invalid_history/);assert.equal(reads,0);assert.deepEqual(await readdir(dir),[]);}finally{await rm(dir,{recursive:true,force:true});}});
test('ordinary JSON metrics preserve completion and latency',()=>{const runs=[report(row()),report({...row(),latencyMs:50,status:'error'})];const s=summarize(runs,env).models[0];assert.equal(s.complete,1);assert.equal(s.errors,1);assert.equal(s.p95LatencyMs,50);const h=updateHistory({report:runs[0],targets},env);assert.equal(h.history[0].complete,1);assert.equal(h.history[0].p95LatencyMs,12);});
test('maximum supported canonical history remains usable',()=>{const results=Array.from({length:6},(_,i)=>({...row(),model:`fixture-${i}`}));const runs=Array.from({length:1000},()=>({results}));const r=updateHistory({previous:{schemaVersion:1,runs},targets:[{provider:'ollama',model:'fixture-0'}]},env);assert.equal(r.snapshot.runs.length,1000);assert.equal(r.history[0].attempted,1000);assert.equal(r.history[0].complete,1000);});
