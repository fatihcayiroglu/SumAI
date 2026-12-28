// Bounded loopback-only retention gate. Not a proof of leak absence.
import {snapshotRequest} from './request-data.mjs';
import {createServer,request} from 'node:http';
import {localFetch,OLLAMA_URL} from './local-network.mjs';
import {performance} from 'node:perf_hooks';
import {release} from './release-info.mjs';
import {verifyPackage} from './integrity.mjs';
import {fileURLToPath,pathToFileURL} from 'node:url';
import {race} from './race.mjs';
import {isMainModule} from './main-module.mjs';
const MiB=1024*1024;
export const policy=Object.freeze({rounds:1000,interval:100,warmup:200,heapGrowthBytes:8*MiB,arrayBufferGrowthBytes:8*MiB,externalGrowthBytes:16*MiB});
// Longer opt-in diagnostic; the existing 1000-round matrix policy is unchanged.
export const extendedPolicy=Object.freeze({...policy,rounds:2000,interval:200,warmup:400});
const fields=['heapUsed','arrayBuffers','external','rss'];
function assessSamples(samples,selected,{extended=false}={}){
  samples=snapshotRequest(samples,"invalid_sample");
  if(!Array.isArray(samples)||samples.length!==11)throw Error('invalid_sample_count');
  for(let i=0;i<samples.length;i++){
    const s=samples[i];
    if(s?.round!==i*selected.interval||fields.some(k=>!Number.isSafeInteger(s[k])||s[k]<0))throw Error('invalid_sample');
  }
  const median=(rows,k)=>rows.map(s=>s[k]).sort((a,b)=>a-b)[1];
  const early=samples.slice(2,5),late=samples.slice(8,11);
  const metrics={};
  for(const [k,limit] of [['heapUsed',selected.heapGrowthBytes],['arrayBuffers',selected.arrayBufferGrowthBytes],['external',selected.externalGrowthBytes]]){
    const baseline=median(early,k),final=median(late,k),growth=final-baseline;
    metrics[k]={baseline,final,growth,limit,pass:growth<=limit};
  }
  const rssInformational={earlyMedian:median(early,'rss'),lateMedian:median(late,'rss'),maxSample:Math.max(...samples.map(s=>s.rss))};
  if(extended){
    const middle=samples.slice(5,8),tail=late.map(s=>s.rss);
    Object.assign(rssInformational,{middleMedian:median(middle,'rss'),earlyToLateDelta:rssInformational.lateMedian-rssInformational.earlyMedian,middleToLateDelta:rssInformational.lateMedian-median(middle,'rss'),lastSamples:tail,lastSpan:Math.max(...tail)-Math.min(...tail)});
  }
  return {status:Object.values(metrics).every(m=>m.pass)?'retention_gate_pass':'retention_gate_fail',metrics,rssInformational};
}
export function assessRetention(samples){return assessSamples(samples,policy);}
export function assessExtendedRetention(samples){return assessSamples(samples,extendedPolicy,{extended:true});}
export async function runRetentionFixture(mode,options={}){return runFixture(mode,options,policy);}
async function runFixture(mode,{rounds,interval},selected){
  rounds=rounds===undefined?selected.rounds:rounds;interval=interval===undefined?selected.interval:interval;
  if(!['fetch','native'].includes(mode)||!Number.isSafeInteger(rounds)||rounds<1||rounds>selected.rounds||!Number.isSafeInteger(interval)||interval<1||interval>rounds||rounds%interval!==0)throw Error('invalid_fixture_options');
  if(typeof global.gc!=='function')throw Error('gc_required');
  const targets=Array.from({length:6},(_,i)=>({id:'m'+i,provider:'ollama',model:'fixture-'+i}));
  const text='synthetic sample '.repeat(5000),body=JSON.stringify({message:{content:text},done:true,done_reason:'stop'});
  let calls=0,active=0,peak=0;const samples=[],times=[];
  const server=createServer(async(req,res)=>{try{if(req.method!=='POST'||req.url!=='/api/chat'||req.headers.authorization!==undefined){res.writeHead(400);res.end();return;}for await(const _ of req){}calls++;active++;peak=Math.max(peak,active);await new Promise(r=>setTimeout(r,2));active--;res.writeHead(200,{'content-type':'application/json'});res.end(body);}catch{res.destroy();}});
  await new Promise((resolve,reject)=>{server.once('error',reject);server.listen(0,'127.0.0.1',resolve);});
  const endpoint=new URL(`http://127.0.0.1:${server.address().port}/api/chat`);
  const send=(_url,options,callback)=>request(endpoint,options,callback);
  const fetcher=(url,options)=>{
    if(url!==OLLAMA_URL)throw Error('fixture_failed');
    return mode==='native'?localFetch(url,options,{send}):fetch(endpoint,{...options,redirect:'error'});
  };
  const sample=async round=>{await new Promise(r=>setImmediate(r));global.gc();await new Promise(r=>setImmediate(r));global.gc();const m=process.memoryUsage();samples.push({round,...Object.fromEntries(fields.map(k=>[k,m[k]]))});};
  try{
    await sample(0);
    for(let i=1;i<=rounds;i++){
      const start=performance.now();
      const r=await race({prompt:'Synthetic loopback workload',targets,allowCloud:false,maxConcurrency:2,timeoutMs:10000},{env:{},fetcher});
      if(r.results.length!==6||r.results.some(x=>x.status!=='ok'||x.text!==text)||!r.provisionalTargetId||r.budget.attemptedCloudCalls!==0)throw Error('fixture_failed');
      times.push(performance.now()-start);
      if(i%interval===0)await sample(i);
    }
    if(calls!==rounds*6||peak!==2||active!==0)throw Error('fixture_failed');
  }finally{server.closeAllConnections();await new Promise(r=>server.close(r));}
  times.sort((a,b)=>a-b);const pct=p=>Number(times[Math.ceil(times.length*p)-1].toFixed(2));
  return {rounds,calls,peakConcurrent:peak,responseCharacters:text.length,samples,p50Ms:pct(.5),p95Ms:pct(.95),peakRssKiB:process.resourceUsage().maxRSS};
}
export async function memoryGate({nativeDiagnostic=false,extendedDiagnostic=false}={}){
  if(typeof nativeDiagnostic!=='boolean'||typeof extendedDiagnostic!=='boolean')throw Error('invalid_option');
  if(typeof global.gc!=='function')throw Error('gc_required');
  const integrity=await verifyPackage(fileURLToPath(new URL('../',import.meta.url)));
  const selected=extendedDiagnostic?extendedPolicy:policy,mode=nativeDiagnostic?'native':'fetch';
  const fixture=await runFixture(mode,{},selected);
  const assessment=extendedDiagnostic?assessExtendedRetention(fixture.samples):assessRetention(fixture.samples);
  const diagnostic=extendedDiagnostic||nativeDiagnostic,pass=assessment.status==='retention_gate_pass';
  const status=extendedDiagnostic?`extended_${mode}_retention_diagnostic_${pass?'pass':'fail'}`:nativeDiagnostic?`native_retention_diagnostic_${pass?'pass':'fail'}`:assessment.status;
  return {...assessment,version:release.version,integrity,runtime:process.version,platform:process.platform,arch:process.arch,...fixture,policy:selected,status,
    ...(diagnostic?{transport:mode,cloudCalls:0}:{}),
    disclaimer:diagnostic?'Separate local HTTP diagnostic using the same provisional retention thresholds, not a substitute for required fetch-based matrix evidence. Synthetic loopback only, forced GC; RSS window metrics informational; no proof of leak absence, memory plateau or production capacity.':'Synthetic loopback only, forced GC, provisional engineering thresholds. RSS is informational; passing is not proof of leak absence or production capacity.'};
}
// Explicit modes only; extended diagnostic results cannot be accepted as the standard evidence gate.
export function memoryGateOptions(args){
  if(args.length===0)return {nativeDiagnostic:false,extendedDiagnostic:false};
  if(args.length===1){
    if(args[0]==='--native-diagnostic')return {nativeDiagnostic:true,extendedDiagnostic:false};
    if(args[0]==='--extended-native-diagnostic')return {nativeDiagnostic:true,extendedDiagnostic:true};
    if(args[0]==='--extended-fetch-diagnostic')return {nativeDiagnostic:false,extendedDiagnostic:true};
  }
  throw Error('invalid_option');
}
if(isMainModule(import.meta.url)){
  try{
    const options=memoryGateOptions(process.argv.slice(2)),r=await memoryGate(options);
    console.log(JSON.stringify(r,null,2));
    if(!r.status.endsWith('_pass'))process.exitCode=1;
  }catch{console.log(JSON.stringify({status:'error',error:'memory_gate_failed'}));process.exitCode=1;}
}
