// Explicitly authorized, isolated execution of operator-defined test cases against candidate
// JavaScript (RC87). This is the only place SumAI runs candidate code, and only when the
// caller passes an explicit authorization object for that run.
//
// What is executed: one fixed command, never a model-supplied one. The Node.js binary that
// runs SumAI starts a fixed harness with the Node.js permission model enabled. The candidate is
// imported as an ES module and each operator test case calls one named export with JSON
// arguments; the JSON result is compared with the operator's expected JSON value. Test cases are
// data, never code. No shell is used at any point.
//
// What the isolation provides, and only this:
// - file writes, child processes, worker threads, native addons and WASI are refused by the
//   Node.js permission model; file reads are limited to the run's own temporary directory;
// - the child receives no parent environment variables except, on Windows, the system variables that
//   Node.js's process launcher (libuv) always copies (PATH, SYSTEMROOT, TEMP, USERNAME, USERPROFILE and
//   similar); the operating system may also add its own, such as macOS's __CF_USER_TEXT_ENCODING;
// - a wall-clock limit, a heap limit and an output limit, after which the child is killed.
// Network access is denied only on runtimes whose permission model controls it (--allow-net);
// elsewhere it is NOT restricted, and the caller must accept that explicitly or the run is
// refused. The candidate runs in the same process as the harness, so a deliberately hostile
// candidate can tamper with its own verdict: this is a correctness check for honest code, not
// a security gate, and it is not an operating-system sandbox.
import {spawn} from 'node:child_process';
import {mkdtemp,writeFile,rm,realpath} from 'node:fs/promises';
import {join} from 'node:path';
import {tmpdir} from 'node:os';
import {randomBytes} from 'node:crypto';
import {snapshotRequest} from './request-data.mjs';
import {hasDenseEntries} from './dense-array.mjs';
const fail=code=>Object.assign(new Error(code),{code});
const object=x=>x!==null&&typeof x==='object'&&!Array.isArray(x);
const exact=(x,keys)=>object(x)&&Object.keys(x).every(k=>keys.includes(k));
const int=(n,min,max)=>Number.isSafeInteger(n)&&n>=min&&n<=max;
const IDENT=/^[A-Za-z_$][A-Za-z0-9_$]{0,63}$/;
export function isolationCapabilities(flags=process.allowedNodeEnvironmentFlags,platform=process.platform){
  const permission=flags.has('--permission');
  return {permissionModel:permission,filesystemWrite:permission?'denied':'unavailable',filesystemRead:permission?'run_directory_only':'unavailable',childProcesses:permission?'denied':'unavailable',workerThreads:permission?'denied':'unavailable',nativeAddons:permission?'denied':'unavailable',network:permission&&flags.has('--allow-net')?'denied':'not_restricted',environment:platform==='win32'?'cleared_except_windows_system_variables':'cleared'};
}
function validate(raw){
  let x;try{x=snapshotRequest(raw,'invalid_isolated_test');}catch{throw fail('invalid_isolated_test');}
  if(!exact(x,['source','cases','authorization','timeoutMs','memoryMb']))throw fail('invalid_isolated_test');
  const a=x.authorization;
  if(!exact(a,['approved','scope','acceptUnrestrictedNetwork'])||a.approved!==true||a.scope!=='run_candidate_code_in_isolated_child')throw fail('execution_authorization_required');
  if(a.acceptUnrestrictedNetwork!==undefined&&typeof a.acceptUnrestrictedNetwork!=='boolean')throw fail('execution_authorization_required');
  if(typeof x.source!=='string'||!x.source.trim()||x.source.length>200000)throw fail('invalid_isolated_test');
  if(!Array.isArray(x.cases)||x.cases.length<1||x.cases.length>100||!hasDenseEntries(x.cases))throw fail('invalid_isolated_test');
  const names=new Set();
  const cases=x.cases.map(c=>{
    if(!exact(c,['name','export','args','expected'])||!['name','export','args','expected'].every(k=>Object.hasOwn(c,k)))throw fail('invalid_isolated_test');
    if(typeof c.name!=='string'||!/^[a-z0-9][a-z0-9 _-]{0,79}$/i.test(c.name)||names.has(c.name)||typeof c.export!=='string'||!IDENT.test(c.export)||!Array.isArray(c.args)||c.args.length>16)throw fail('invalid_isolated_test');
    names.add(c.name);return {name:c.name,export:c.export,args:c.args,expected:c.expected};
  });
  const timeoutMs=x.timeoutMs??5000,memoryMb=x.memoryMb??128;
  if(!int(timeoutMs,100,60000)||!int(memoryMb,32,1024))throw fail('invalid_isolated_test');
  return {source:x.source,cases,timeoutMs,memoryMb,acceptUnrestrictedNetwork:a.acceptUnrestrictedNetwork===true};
}
// Canonical JSON for comparison; non-JSON results never compare equal.
const HARNESS=`const nonce=process.argv[2];
const write=process.stdout.write.bind(process.stdout),stringify=JSON.stringify,parse=JSON.parse,keys=Object.keys,isArray=Array.isArray;
const {readFileSync}=await import('node:fs');
const cases=parse(readFileSync(new URL('./cases.json',import.meta.url),'utf8'));
function canon(v,d=0){if(d>64)throw new Error('depth');if(v===null||typeof v==='string'||typeof v==='boolean')return stringify(v);if(typeof v==='number'){if(!Number.isFinite(v))throw new Error('nonfinite');return stringify(v);}if(isArray(v))return '['+v.map(x=>canon(x,d+1)).join(',')+']';if(typeof v==='object'&&(Object.getPrototypeOf(v)===Object.prototype||Object.getPrototypeOf(v)===null))return '{'+keys(v).sort().map(k=>stringify(k)+':'+canon(v[k],d+1)).join(',')+'}';throw new Error('not_json');}
const expected=cases.map(c=>canon(c.expected));
let mod,loadError=null;
try{mod=await import('./candidate.mjs');}catch(e){loadError=e?.code??e?.name??'load_error';}
const out=[];
for(let i=0;i<cases.length;i++){const c=cases[i];
  if(loadError){out.push({name:c.name,status:'error',error:'candidate_load_failed'});continue;}
  const fn=Object.hasOwn(mod,c.export)?mod[c.export]:undefined;
  if(typeof fn!=='function'){out.push({name:c.name,status:'error',error:'export_not_function'});continue;}
  try{const v=await fn(...structuredClone(c.args));let got;try{got=canon(v);}catch{out.push({name:c.name,status:'failed',reason:'result_not_json'});continue;}out.push({name:c.name,status:got===expected[i]?'passed':'failed'});}
  catch(e){out.push({name:c.name,status:'error',error:e?.code==='ERR_ACCESS_DENIED'?'permission_denied':'threw'});}
}
write('\\n'+nonce+stringify(out)+'\\n');`;
export async function runIsolatedTests(raw,{flags=process.allowedNodeEnvironmentFlags,execPath=process.execPath,platform=process.platform}={}){
  const x=validate(raw);
  const isolation=isolationCapabilities(flags,platform);
  if(!isolation.permissionModel)throw fail('isolation_unavailable');
  if(isolation.network!=='denied'&&!x.acceptUnrestrictedNetwork)throw fail('isolation_insufficient_network_unrestricted');
  const dir=await realpath(await mkdtemp(join(tmpdir(),'sumai-isolated-')));
  const nonce='SUMAI-RESULT-'+randomBytes(16).toString('hex')+':';
  let cleanupFailure=null;
  const result=await (async()=>{try{
    await writeFile(join(dir,'candidate.mjs'),x.source,{mode:0o600});
    await writeFile(join(dir,'cases.json'),JSON.stringify(x.cases),{mode:0o600});
    await writeFile(join(dir,'harness.mjs'),HARNESS,{mode:0o600});
    const args=['--permission','--allow-fs-read='+dir,'--max-old-space-size='+x.memoryMb,join(dir,'harness.mjs'),nonce];
    const env=platform==='win32'&&process.env.SystemRoot?{SystemRoot:process.env.SystemRoot}:{};
    const outcome=await new Promise(resolve=>{
      const child=spawn(execPath,args,{cwd:dir,env,stdio:['ignore','pipe','pipe'],windowsHide:true,shell:false});
      let out='',size=0,overflow=false;
      const take=chunk=>{size+=chunk.length;if(size>1000000){overflow=true;child.kill('SIGKILL');return;}out+=chunk;};
      child.stdout.setEncoding('utf8');child.stdout.on('data',take);child.stderr.on('data',c=>{size+=c.length;if(size>1000000){overflow=true;child.kill('SIGKILL');}});
      // On timeout, kill and wait for the child to exit so its handles are released before cleanup
      // (Windows refuses to remove a directory still in use). A bounded grace period avoids hanging.
      let timedOut=false,grace=null;
      const timer=setTimeout(()=>{timedOut=true;child.kill('SIGKILL');grace=setTimeout(()=>resolve({timedOut:true}),5000);grace.unref?.();},x.timeoutMs);
      child.on('error',()=>{clearTimeout(timer);clearTimeout(grace);resolve(timedOut?{timedOut:true}:{spawnError:true});});
      child.on('close',(code,signal)=>{clearTimeout(timer);clearTimeout(grace);resolve(timedOut?{timedOut:true}:{code,signal,out,overflow});});
    });
    const base={isolation:{...isolation,timeLimitMs:x.timeoutMs,memoryLimitMb:x.memoryMb},command:'fixed_node_harness_no_shell',disclaimer:'Operator test cases against candidate code in a Node.js permission-model child; protects the host from file writes, child processes and workers, not an OS sandbox. Network is restricted only where reported. A deliberately hostile candidate can tamper with its own verdict.'};
    if(outcome.timedOut)return {status:'timeout',...base};
    if(outcome.spawnError)return {status:'error',error:'spawn_failed',...base};
    if(outcome.overflow)return {status:'error',error:'output_limit_exceeded',...base};
    const line=outcome.out.split('\n').reverse().find(l=>l.startsWith(nonce));
    let results=null;try{results=line?JSON.parse(line.slice(nonce.length)):null;}catch{results=null;}
    const valid=Array.isArray(results)&&results.length===x.cases.length&&results.every((r,i)=>object(r)&&r.name===x.cases[i].name&&['passed','failed','error'].includes(r.status));
    if(!valid)return {status:'error',error:outcome.code===0?'harness_output_invalid':'child_failed',...base};
    const passed=results.filter(r=>r.status==='passed').length;
    return {status:passed===results.length?'passed':'failed',passed,total:results.length,cases:results,...base};
  }finally{
    // Retry transient Windows locks; a directory that still cannot be removed is reported, never ignored silently.
    try{await rm(dir,{recursive:true,force:true,maxRetries:10,retryDelay:100});}catch(e){cleanupFailure=e.code??'cleanup_failed';}
  }})();
  return {...result,tempCleanup:cleanupFailure?{status:'failed',error:cleanupFailure}:{status:'removed'}};
}
