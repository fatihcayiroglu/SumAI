import {metricArray,metricRun} from './metrics-data.mjs';
import {snapshotEnv} from './request-data.mjs';
import {readInputBytes} from './input-body.mjs';
import {isComplete} from './completion.mjs';
import {EXECUTABLE_PROVIDER_IDS,PROVIDER_KEY_ENVS} from './providers.mjs';
const evidenceProviders=EXECUTABLE_PROVIDER_IDS.filter(p=>p!=='custom');
import {parseStrictJson} from './strict-json.mjs';
// Offline summary of explicitly supplied race reports; no network or persistence.
import {pathToFileURL} from 'node:url';
import {isMainModule} from './main-module.mjs';
const invalid=()=>Object.assign(new Error('invalid_benchmark_report'),{code:'invalid_benchmark_report'});
const checks=['number','json','javascript-script-syntax','exact-text'];
const safeCount=n=>Number.isSafeInteger(n)&&n>=0;
export function summarize(runs,env=process.env){
  env=snapshotEnv(env);
  const secrets=PROVIDER_KEY_ENVS.map(k=>env[k]).filter(k=>typeof k==='string'&&k.length);
  runs=metricArray(runs,1,1000,invalid);
  const models=new Map();
  for(const raw of runs){
    const run=metricRun(raw,invalid);
    const seen=new Set();
    for(const r of run.results){
      if(!r||!evidenceProviders.includes(r.provider)||typeof r.model!=='string'||! /^[a-zA-Z0-9][a-zA-Z0-9_.:/-]{0,127}$/.test(r.model)||r.model.includes('..')||secrets.some(k=>r.model.includes(k)||r.provider.includes(k))||!['ok','error','not_called'].includes(r.status))throw invalid();
      const key=JSON.stringify([r.provider,r.model]);if(seen.has(key))throw invalid();seen.add(key);
      if(r.status!=='not_called'&&(!safeCount(r.latencyMs)||r.latencyMs>3_600_000))throw invalid();
      let m=models.get(key);if(!m){m={provider:r.provider,model:r.model,attempted:0,skipped:0,complete:0,errors:0,incomplete:0,latencies:[],checks:Object.fromEntries(checks.map(k=>[k,{attempted:0,passed:0}]))};models.set(key,m);}
      if(r.status==='not_called'){m.skipped++;continue;}
      m.attempted++;m.latencies.push(r.latencyMs);
      if(r.status==='error'){m.errors++;continue;}
      const complete=isComplete(r);if(complete)m.complete++;else m.incomplete++;
      const v=r.verification;if(v&&checks.includes(v.kind)){
        if(typeof v.passed!=='boolean')throw invalid();
        const c=m.checks[v.kind];c.attempted++;if(v.passed&&complete)c.passed++;
      }
    }
  }
  const percentile=(a,p)=>a.length?a[Math.ceil(a.length*p)-1]:null;
  return {status:'summarized',runs:runs.length,models:[...models.values()].map(({latencies,...m})=>{latencies.sort((a,b)=>a-b);return {...m,completionRate:m.attempted?m.complete/m.attempted:null,p50LatencyMs:percentile(latencies,.5),p95LatencyMs:percentile(latencies,.95)};}),disclaimer:'Descriptive statistics of supplied runs, including failed call latency. Unauthenticated samples; no causal, factual-quality, or general model ranking claims. Check passes require recognized completion; syntax checks do not establish correctness.'};
}
if(isMainModule(import.meta.url)){
  try{if(process.argv.length!==2)throw invalid();const inputBytes=await readInputBytes(process.stdin,16_000_000,()=>invalid());console.log(JSON.stringify(summarize(parseStrictJson(new TextDecoder('utf-8',{fatal:true}).decode(inputBytes),{exactNumbers:true})),null,2));}catch{console.log(JSON.stringify({status:'error',error:'invalid_benchmark_report'}));process.exitCode=1;}
}
