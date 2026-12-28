// Controlled local comparison workload. Explicit GC samples estimate retained heap, not leak proof.
import {createServer} from 'node:http';
import {performance} from 'node:perf_hooks';
import {race} from './race.mjs';
if(process.argv.length!==2||typeof global.gc!=='function')throw new Error('Run with node --expose-gc scripts/memory-profile.mjs');
const rounds=200, targets=Array.from({length:6},(_,i)=>({id:'m'+i,provider:'ollama',model:'fixture-'+i}));
const text='synthetic sample '.repeat(5000), body=JSON.stringify({message:{content:text},done:true,done_reason:'stop'});
let calls=0,active=0,peak=0;const times=[],samples=[];
const server=createServer(async(req,res)=>{try{for await(const _ of req){}calls++;active++;peak=Math.max(peak,active);await new Promise(r=>setTimeout(r,2));active--;res.writeHead(200,{'content-type':'application/json'});res.end(body);}catch{res.destroy();}});
await new Promise((r,j)=>{server.once('error',j);server.listen(0,'127.0.0.1',r);});
function sample(round){const before=process.memoryUsage();global.gc();global.gc();const after=process.memoryUsage();samples.push({round,rssBeforeBytes:before.rss,rssAfterBytes:after.rss,heapBeforeBytes:before.heapUsed,heapAfterBytes:after.heapUsed,externalAfterBytes:after.external,arrayBuffersAfterBytes:after.arrayBuffers});}
async function one(){const start=performance.now();const r=await race({prompt:'Synthetic loopback workload',targets,allowCloud:false,maxConcurrency:2,timeoutMs:10000},{env:{},fetcher:(_url,o)=>fetch(`http://127.0.0.1:${server.address().port}`,o)});if(r.results.length!==6||r.results.some(x=>x.status!=='ok'||x.text!==text)||!r.provisionalTargetId)throw new Error('fixture_failed');times.push(performance.now()-start);}
try{sample(0);for(let i=1;i<=rounds;i++){await one();if(i%20===0){await new Promise(r=>setImmediate(r));sample(i);}}if(calls!==rounds*6||peak!==2||active!==0)throw new Error('fixture_failed');}finally{server.closeAllConnections();await new Promise(r=>server.close(r));}
await new Promise(r=>setImmediate(r));sample('closed');times.sort((a,b)=>a-b);const pct=p=>Number(times[Math.ceil(times.length*p)-1].toFixed(2));console.log(JSON.stringify({status:'fixture_passed',runtime:process.version,platform:process.platform,rounds,calls,peakConcurrent:peak,responseCharacters:text.length,p50Ms:pct(.5),p95Ms:pct(.95),processPeakRssKiB:process.resourceUsage().maxRSS,samples,disclaimer:'Forced GC samples, synthetic loopback HTTP, no inference. RSS includes allocator/transport memory; does not prove absence of leaks.'},null,2));
