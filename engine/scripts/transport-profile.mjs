// Diagnostic only: compare generic fetch and actual local HTTP adapter using a
// fixed synthetic listener. No credentials, real model, or external endpoint.
import {createServer,request} from 'node:http';
import {performance} from 'node:perf_hooks';
import {fileURLToPath,pathToFileURL} from 'node:url';
import {race} from './race.mjs';
import {localFetch,OLLAMA_URL} from './local-network.mjs';
import {verifyPackage} from './integrity.mjs';
import {release} from './release-info.mjs';
import {isMainModule} from './main-module.mjs';
const fail=()=>new Error('transport_profile_failed');
const text='synthetic sample '.repeat(5000);
const body=JSON.stringify({message:{content:text},done:true,done_reason:'stop'});
const targets=Array.from({length:6},(_,i)=>({id:'m'+i,provider:'ollama',model:'fixture-'+i}));
export async function profileTransport(mode,{rounds=100}={}){
  if(!['fetch','native'].includes(mode)||!Number.isSafeInteger(rounds)||rounds<1||rounds>200)throw fail();
  let calls=0,active=0,peak=0;const times=[];
  const server=createServer(async(req,res)=>{
    let counted=false;
    try{
      if(req.method!=='POST'||req.url!=='/api/chat'||req.headers.authorization!==undefined){res.writeHead(400);res.end();return;}
      for await(const _ of req){}
      calls++;active++;counted=true;peak=Math.max(peak,active);
      await new Promise(r=>setTimeout(r,2));
      res.writeHead(200,{'content-type':'application/json'});res.end(body);
    }catch{res.destroy();}finally{if(counted)active--;}
  });
  await new Promise((resolve,reject)=>{server.once('error',reject);server.listen(0,'127.0.0.1',resolve);});
  const endpoint=new URL(`http://127.0.0.1:${server.address().port}/api/chat`);
  // Only the socket destination changes for this fixture; native adapter still
  // checks its canonical URL and uses its real HTTP/stream/abort handling.
  const send=(_url,options,callback)=>request(endpoint,options,callback);
  const fetcher=(url,options)=>{
    if(url!==OLLAMA_URL)throw fail();
    return mode==='native'?localFetch(url,options,{send}):fetch(endpoint,{...options,redirect:'error'});
  };
  try{
    const start=performance.now();
    for(let i=0;i<rounds;i++){
      const t=performance.now();
      const result=await race({prompt:'Synthetic loopback workload',targets,allowCloud:false,maxConcurrency:2,timeoutMs:10000},{env:{},fetcher});
      if(result.results.length!==6||result.results.some(x=>x.status!=='ok'||x.text!==text)||!result.provisionalTargetId||result.budget.attemptedCloudCalls!==0)throw fail();
      times.push(performance.now()-t);
    }
    const elapsed=performance.now()-start;
    if(calls!==rounds*6||peak!==2||active!==0)throw fail();
    times.sort((a,b)=>a-b);
    const pct=p=>Number(times[Math.ceil(times.length*p)-1].toFixed(2));
    return {mode,rounds,calls,peakConcurrent:peak,responseCharacters:text.length,elapsedMs:Number(elapsed.toFixed(2)),callsPerSecond:Number((calls*1000/elapsed).toFixed(2)),p50Ms:pct(.5),p95Ms:pct(.95),cloudCalls:0};
  }finally{server.closeAllConnections();await new Promise(r=>server.close(r));}
}
if(isMainModule(import.meta.url)){
  try{
    if(process.argv.length!==2)throw fail();
    const integrity=await verifyPackage(fileURLToPath(new URL('../',import.meta.url)));
    const measurements=[];
    // Alternating order reduces, but does not eliminate, warm-up/order effects.
    for(const mode of ['fetch','native','native','fetch'])measurements.push(await profileTransport(mode));
    console.log(JSON.stringify({status:'fixture_passed',version:release.version,integrity,runtime:process.version,platform:process.platform,arch:process.arch,measurements,disclaimer:'Synthetic loopback only. Native adapter uses fixture port; generic fetch uses process configuration. Sequential runs may share runtime warm-up and allocator effects. No live inference, memory isolation, capacity certification or pass/fail speed threshold.'},null,2));
  }catch{console.log(JSON.stringify({status:'error',error:'transport_profile_failed'}));process.exitCode=1;}
}
