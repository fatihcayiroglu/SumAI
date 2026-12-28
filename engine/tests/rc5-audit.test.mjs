import test from 'node:test';
import assert from 'node:assert/strict';
import {spawnSync} from 'node:child_process';
import {fileURLToPath} from 'node:url';
import {verify,validateCheck} from '../scripts/verify.mjs';
import {summarize} from '../scripts/benchmark.mjs';
import {race} from '../scripts/race.mjs';
import {customFetch} from '../scripts/network.mjs';
import {Readable} from 'node:stream';
import {EventEmitter} from 'node:events';
const check=(text,expected,tolerance=0)=>verify(text,validateCheck({kind:'number',expected,absoluteTolerance:tolerance})).passed;
for(const [label,text,ref,tol,pass] of [
 ['underflow is not zero','1e-400',0,0,false],['rounded integer is not exact','9007199254740993',9007199254740992,0,false],['exact decimal tolerance boundary','0.3',0.2,0.1,true],['outside decimal tolerance','0.3000000000000000001',0.2,0.1,false],['scientific notation','-4.2e1',-42,0,true],['huge exponent rejected','1e99999999999',0,0,false],['long mantissa rejected','0.'+'0'.repeat(300),0,0,false]])test(label,()=>assert.equal(check(text,ref,tol),pass));
for(const name of ['history','benchmark'])test(name+' rejects malformed UTF-8',()=>{const r=spawnSync(process.execPath,[fileURLToPath(new URL('../scripts/'+name+'.mjs',import.meta.url))],{input:Buffer.concat([Buffer.from(name==='history'?'{"targets":[{"provider":"ollama","model":"fixture"}],"report":{"results":[{"provider":"ollama","model":"fixture","status":"ok","latencyMs":1,"text":"':'[{"results":[{"provider":"ollama","model":"fixture","status":"ok","latencyMs":1,"text":"'),Buffer.from([255]),Buffer.from(name==='history'?'"}]}}':'"}]}]')]),encoding:'utf8',env:{},timeout:5000});assert.equal(r.status,1);});
test('benchmark rejects model ID containing a known credential',()=>assert.throws(()=>summarize([{results:[{provider:'ollama',model:'my-secret',status:'ok',latencyMs:1}]}],{OPENAI_API_KEY:'my-secret'}),/invalid_benchmark_report/));
test('benchmark rejects path traversal-like model identity',()=>assert.throws(()=>summarize([{results:[{provider:'ollama',model:'a/../b',status:'ok',latencyMs:1}]}],{}),/invalid_benchmark_report/));
test('benchmark CLI rejects unsupported flags',()=>{const r=spawnSync(process.execPath,[fileURLToPath(new URL('../scripts/benchmark.mjs',import.meta.url)),'--unexpected'],{input:'[{"results":[{"provider":"ollama","model":"fixture","status":"ok","latencyMs":1}]}]',encoding:'utf8',env:{},timeout:5000});assert.equal(r.status,1);});
test('observed costs use original validated rates despite caller mutation',async()=>{const rates={a:{inputUsdPerMillion:1,outputUsdPerMillion:2}};const r=await race({prompt:'test',targets:[{id:'a',provider:'openai',model:'fixture'}],allowCloud:true,rates},{env:{OPENAI_API_KEY:'fixture-secret'},fetcher:async()=>{rates.a.inputUsdPerMillion=1000;return Response.json({choices:[{message:{content:'ok'},finish_reason:'stop'}],usage:{prompt_tokens:10,completion_tokens:5}});}});assert.equal(r.budget.observedEstimatedUsd,20/1e6);});
test('invalid custom response header fails closed',async()=>{const send=(_u,_o,cb)=>{const req=new EventEmitter();req.end=()=>queueMicrotask(()=>{const incoming=Readable.from(['{}']);incoming.statusCode=200;incoming.headers={'bad header':'value'};cb(incoming);});return req;};await assert.rejects(customFetch('https://fixture.example.com/v1/chat/completions',{headers:{},body:'{}'},{resolve:async()=>[{address:'93.184.216.34',family:4}],send}),/unsafe_custom_address/);});
