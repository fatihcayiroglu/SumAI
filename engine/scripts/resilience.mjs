// Explicit, run-scoped retry and circuit helpers. Retries are opt-in only.
import {snapshotRequest} from './request-data.mjs';
import {hasDenseEntries} from './dense-array.mjs';
const fail=code=>Object.assign(new Error(code),{code});
const object=x=>x!==null&&typeof x==='object'&&!Array.isArray(x);
const int=(n,min,max)=>Number.isSafeInteger(n)&&n>=min&&n<=max;
export const RETRYABLE_CATEGORIES=Object.freeze([
  'provider_server_error','rate_limit_or_quota','timeout','transport_or_response_error'
]);
const retryFields=['maxAttempts','baseDelayMs','maxDelayMs','jitterRatio','categories'];
const own=(o,k)=>Object.hasOwn(o,k);
export function validateRetry(input,targetCount){
  if(input===undefined)return null;
  input=snapshotRequest(input,'invalid_retry');
  if(!object(input)||Object.keys(input).some(k=>!retryFields.includes(k)))throw fail('invalid_retry');
  if(!int(targetCount,1,6))throw fail('invalid_retry');
  const maxAttempts=own(input,'maxAttempts')?input.maxAttempts:2;
  const baseDelayMs=own(input,'baseDelayMs')?input.baseDelayMs:100;
  const maxDelayMs=own(input,'maxDelayMs')?input.maxDelayMs:2000;
  const jitterRatio=own(input,'jitterRatio')?input.jitterRatio:0.2;
  if(!int(maxAttempts,2,3)||!int(baseDelayMs,0,10000)||!int(maxDelayMs,0,60000)||maxDelayMs<baseDelayMs)throw fail('invalid_retry');
  if(typeof jitterRatio!=='number'||!Number.isFinite(jitterRatio)||jitterRatio<0||jitterRatio>1)throw fail('invalid_retry');
  let categories;
  if(own(input,'categories')){
    if(!Array.isArray(input.categories)||!hasDenseEntries(input.categories)||input.categories.length<1||input.categories.length>RETRYABLE_CATEGORIES.length)throw fail('invalid_retry');
    categories=input.categories.slice();
  }else categories=['provider_server_error','rate_limit_or_quota'];
  if(categories.some(c=>typeof c!=='string'||!RETRYABLE_CATEGORIES.includes(c))||new Set(categories).size!==categories.length)throw fail('invalid_retry');
  if(targetCount*maxAttempts>6)throw fail('retry_budget_exceeded');
  return Object.freeze({maxAttempts,baseDelayMs,maxDelayMs,jitterRatio,categories:Object.freeze(categories)});
}
export function plannedAttempts(targetCount,retry){return targetCount*(retry?.maxAttempts??1);}
export function retryDelayMs(policy,completedAttempt,{random=Math.random}={}){
  if(!policy||!int(completedAttempt,1,10))throw fail('invalid_retry');
  const base=policy.baseDelayMs*2**(completedAttempt-1);
  const cap=Math.min(policy.maxDelayMs,base);
  if(cap<=0)return 0;
  let sample=0;
  try{const value=random();if(typeof value==='number'&&Number.isFinite(value))sample=Math.max(0,Math.min(1,value));}catch{
    // Injected randomness is untrusted; a neutral sample keeps delay deterministic and bounded.
    sample=0.5;
  }
  const spread=cap*policy.jitterRatio;
  const value=Math.round(cap+(sample*2-1)*spread);
  return Math.max(0,Math.min(policy.maxDelayMs,value));
}
export function retryableResult(result,policy){
  if(!policy||!result||result.status!=='error'||result.error==='cancelled'||result.retryAfterStatus==='unusable')return false;
  return typeof result.errorCategory==='string'&&policy.categories.includes(result.errorCategory);
}
export function sleep(ms,{signal}={}){
  if(!int(ms,0,60000))return Promise.reject(fail('invalid_retry_delay'));
  if(signal?.aborted)return Promise.reject(signal.reason??Object.assign(new Error('cancelled'),{code:'cancelled'}));
  if(ms===0)return Promise.resolve();
  return new Promise((resolve,reject)=>{
    const timer=setTimeout(()=>{cleanup();resolve();},ms);
    const abort=()=>{cleanup();reject(signal.reason??Object.assign(new Error('cancelled'),{code:'cancelled'}));};
    const cleanup=()=>{clearTimeout(timer);signal?.removeEventListener('abort',abort);};
    signal?.addEventListener('abort',abort,{once:true});
  });
}
export async function executeWithRetry({attempt,policy,deadlineAt=Infinity,now=Date.now,random=Math.random,sleepFn=sleep,signal,canAttempt=()=>true}={}){
  if(typeof attempt!=='function'||!policy)throw fail('invalid_retry');
  let last=null,attempts=0,totalDelayMs=0;
  for(let n=1;n<=policy.maxAttempts;n++){
    if(signal?.aborted)return {result:last,attempts,totalDelayMs,reason:'cancelled'};
    const remaining=deadlineAt-now();
    if(!Number.isFinite(remaining)&&remaining!==Infinity||remaining<=0)return {result:last,attempts,totalDelayMs,reason:'deadline_exceeded'};
    if(!canAttempt())return {result:last,attempts,totalDelayMs,reason:'circuit_open'};
    attempts=n;
    const result=await attempt(n,{attempt:n,remainingMs:remaining});
    last=result;
    if(signal?.aborted)break;
    if(!result||result.status==='ok')break;
    if(!retryableResult(result,policy)||!canAttempt())break;
    if(n>=policy.maxAttempts)break;
    let delay=retryDelayMs(policy,n,{random});
    const hint=result.retryAfterSeconds;
    if(hint!==null&&hint!==undefined){
      if(!Number.isSafeInteger(hint)||hint<0)break;
      const hinted=hint*1000;
      if(hinted>policy.maxDelayMs)break;
      if(hinted>delay)delay=hinted;
    }
    const left=deadlineAt-now();
    if(Number.isFinite(deadlineAt)&&(!Number.isFinite(left)||left<=delay))break;
    totalDelayMs+=delay;
    try{await sleepFn(delay,{signal});}catch{break;}
    if(signal?.aborted)break;
  }
  return {result:last,attempts,totalDelayMs};
}
// Run-scoped circuit helper: opens after repeated failures and permits one half-open probe after cooldown.
// Every admitted call receives a single-use ticket bound to the provider's
// circuit generation. Each state change (closed -> open, probe admitted,
// probe result) starts a new generation, so a completion that was admitted
// before the change is reported as stale and never moves the circuit: a late
// success cannot close an open circuit and a late failure cannot cancel or
// reopen around the half-open probe. Only the probe's own ticket settles a
// half-open circuit. Tickets are opaque and cannot be forged or replayed.
export function halfOpenGate({failureThreshold=3,cooldownMs=30000,now=Date.now}={}={}){
  if(!int(failureThreshold,1,100)||!int(cooldownMs,0,86400000)||typeof now!=='function')throw fail('invalid_half_open_config');
  const states=new Map(),issued=new WeakMap();
  const state=provider=>{let s=states.get(provider);if(!s){s={failures:0,openUntil:null,generation:0,probe:null};states.set(provider,s);}return s;};
  const clock=()=>{const t=now();if(!Number.isFinite(t))throw fail('invalid_half_open_clock');return t;};
  const view=s=>s.openUntil===null?'closed':s.probe?'half_open':'open';
  const ticket=(provider,s,probe)=>{const t=Object.freeze({});issued.set(t,{provider,generation:s.generation,probe});return t;};
  const snapshot=()=>[...states].map(([provider,s])=>({provider,state:view(s),failures:s.failures,openUntil:s.openUntil,generation:s.generation,probeInFlight:s.probe!==null}));
  return {
    allow(provider){
      if(typeof provider!=='string'||!provider)throw fail('invalid_half_open_provider');
      const s=state(provider);
      if(s.openUntil===null)return {allowed:true,state:'closed',ticket:ticket(provider,s,false)};
      const t=clock();
      if(s.probe)return {allowed:false,state:'half_open',retryAfterMs:0};
      if(t<s.openUntil)return {allowed:false,state:'open',retryAfterMs:s.openUntil-t};
      s.generation++;
      const probe=ticket(provider,s,true);s.probe=probe;
      return {allowed:true,state:'half_open',ticket:probe};
    },
    record(provider,{success,ticket:t}={}){
      if(typeof provider!=='string'||!provider)throw fail('invalid_half_open_provider');
      if(typeof success!=='boolean')throw fail('invalid_half_open_result');
      const meta=t!==null&&typeof t==='object'?issued.get(t):undefined;
      if(!meta||meta.provider!==provider)throw fail('invalid_half_open_ticket');
      issued.delete(t); // single use
      const s=state(provider);
      if(meta.generation!==s.generation)return {state:view(s),stale:true};
      if(meta.probe){
        if(s.probe!==t)return {state:view(s),stale:true};
        s.probe=null;s.generation++;
        if(success){s.failures=0;s.openUntil=null;return {state:'closed'};}
        s.failures++;s.openUntil=clock()+cooldownMs;return {state:'open'};
      }
      if(s.openUntil!==null)return {state:view(s),stale:true};
      if(success){s.failures=0;return {state:'closed'};}
      s.failures++;
      if(s.failures>=failureThreshold){s.generation++;s.openUntil=clock()+cooldownMs;return {state:'open'};}
      return {state:'closed'};
    },
    snapshot
  };
}
