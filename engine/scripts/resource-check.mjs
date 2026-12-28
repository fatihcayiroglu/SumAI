// Fixed, offline synthetic workload. This measures the local JS engine, not model inference.
import {race} from './race.mjs';
import {performance} from 'node:perf_hooks';
import {pathToFileURL} from 'node:url';
import {isMainModule} from './main-module.mjs';
export async function resourceCheck(){
  const rounds=20,targets=Array.from({length:6},(_,i)=>({id:'m'+i,provider:'ollama',model:'fixture-'+i}));
  const input={prompt:'Synthetic resource fixture',targets,allowCloud:false,maxConcurrency:2,maxTokens:512};
  const text='synthetic sample '.repeat(5000);let calls=0,active=0,peak=0;const durations=[];
  const rssBefore=process.memoryUsage().rss;
  for(let i=0;i<rounds;i++){
    const start=performance.now();const result=await race(input,{env:{},fetcher:async()=>{
      calls++;active++;peak=Math.max(active,peak);await new Promise(r=>setImmediate(r));active--;
      return Response.json({message:{content:text},done:true,done_reason:'stop'});
    }});
    if(result.results.length!==6||result.results.some(r=>r.status!=='ok')||!result.provisionalTargetId)throw new Error('fixture_failed');
    durations.push(performance.now()-start);
  }
  if(calls!==120||peak!==2||active!==0)throw new Error('fixture_failed');
  durations.sort((a,b)=>a-b);const p=q=>Number(durations[Math.ceil(durations.length*q)-1].toFixed(2));
  return {status:'fixture_passed',runtime:process.version,platform:process.platform,rounds,calls,peakConcurrent:peak,responseCharacters:text.length,p50Ms:p(.5),p95Ms:p(.95),rssBeforeBytes:rssBefore,rssAfterBytes:process.memoryUsage().rss,processPeakRssKiB:process.resourceUsage().maxRSS,disclaimer:'Synthetic in-process fetch responses, no network or real inference. Timing and RSS are environment-specific; not a memory ceiling or leak proof.'};
}
if(isMainModule(import.meta.url)){try{if(process.argv.length!==2)throw new Error();console.log(JSON.stringify(await resourceCheck(),null,2));}catch{console.log(JSON.stringify({status:'error',error:'resource_fixture_failed'}));process.exitCode=1;}}
