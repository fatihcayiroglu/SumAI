// Loopback-only synthetic transport test; no provider credentials or external requests.
import {createServer} from 'node:http';
import {performance} from 'node:perf_hooks';
import {race} from './race.mjs';
const rounds=100,targets=Array.from({length:6},(_,i)=>({id:'m'+i,provider:'ollama',model:'fixture-'+i}));
const text='synthetic sample '.repeat(5000);let calls=0,active=0,peak=0;const times=[],rss=[];
const server=createServer(async(req,res)=>{try{for await(const _ of req){}calls++;active++;peak=Math.max(peak,active);await new Promise(r=>setTimeout(r,2));active--;res.writeHead(200,{'content-type':'application/json'});res.end(JSON.stringify({message:{content:text},done:true,done_reason:'stop'}));}catch{res.destroy();}});
await new Promise((r,j)=>{server.once('error',j);server.listen(0,'127.0.0.1',r);});
try{
 for(let i=0;i<rounds;i++){
  const start=performance.now();const r=await race({prompt:'Synthetic loopback workload',targets,allowCloud:false,maxConcurrency:2,timeoutMs:10000},{env:{},fetcher:(_url,o)=>fetch(`http://127.0.0.1:${server.address().port}`,o)});
  if(r.results.length!==6||r.results.some(x=>x.status!=='ok'||x.text!==text)||!r.provisionalTargetId)throw new Error('fixture_failed');
  times.push(performance.now()-start);if((i+1)%10===0)rss.push({round:i+1,rssBytes:process.memoryUsage().rss});
 }
 if(calls!==rounds*6||peak!==2||active!==0)throw new Error('fixture_failed');
 times.sort((a,b)=>a-b);const pct=p=>Number(times[Math.ceil(times.length*p)-1].toFixed(2));
 console.log(JSON.stringify({status:'fixture_passed',runtime:process.version,platform:process.platform,rounds,calls,peakConcurrent:peak,responseCharacters:text.length,p50Ms:pct(.5),p95Ms:pct(.95),processPeakRssKiB:process.resourceUsage().maxRSS,rssSamples:rss,disclaimer:'Loopback HTTP with synthetic responses; no actual inference. Not a sustained production load or leak proof.'},null,2));
}finally{server.closeAllConnections();await new Promise(r=>server.close(r));}
