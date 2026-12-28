import {snapshotFields,snapshotRequest} from './request-data.mjs';
import {hasDenseEntries} from './dense-array.mjs';
// Explicit, run-scoped policy; no persistent state or hidden calls.
const fail=code=>Object.assign(new Error(code),{code});
const object=x=>x!==null&&typeof x==='object'&&!Array.isArray(x);
const int=(n,min,max)=>Number.isSafeInteger(n)&&n>=min&&n<=max;
export function validateLimits(input,count,maxTokens){
  if(input===null||typeof input!=='object'||Array.isArray(input))throw fail('invalid_total_limits');
  const field=(key,code)=>{const d=Object.getOwnPropertyDescriptor(input,key);if(!d){if(key in input)throw fail(code);return undefined;}if(!d.enumerable||!Object.hasOwn(d,'value'))throw fail(code);return d.value;};
  const maxTotalCalls=(field('maxTotalCalls','invalid_total_limits')===undefined?count:input.maxTotalCalls);
  const maxTotalOutputTokens=(field('maxTotalOutputTokens','invalid_total_limits')===undefined?count*maxTokens:input.maxTotalOutputTokens);
  if(!int(maxTotalCalls,1,6)||!int(maxTotalOutputTokens,1,12288))throw fail('invalid_total_limits');
  // Conservative reservation of all approved targets, even fallback.
  if(count>maxTotalCalls||count*maxTokens>maxTotalOutputTokens)throw fail('total_limit_exceeded');
  const rawCircuit=field('circuitBreaker','invalid_circuit_breaker');
  const circuit=rawCircuit===undefined?undefined:snapshotFields(rawCircuit,{failureThreshold:'invalid_circuit_breaker'},'invalid_circuit_breaker');
  if(circuit!==undefined&&(!object(circuit)||Object.keys(circuit).some(k=>!['failureThreshold'].includes(k))||!int(circuit.failureThreshold,1,6)))throw fail('invalid_circuit_breaker');
  return {maxTotalCalls,maxTotalOutputTokens,reservedOutputTokens:count*maxTokens,circuitThreshold:circuit?.failureThreshold??null};
}
export function breaker(threshold){
  const states=new Map();
  const categories=new Set(['rate_limit_or_quota','authentication_or_permission','provider_server_error','timeout','transport_or_response_error','security_rejection']);
  return {
    blocked:provider=>states.get(provider)?.open===true,
    record(r){
      if(threshold===null)return;
      const p=r.provider, s=states.get(p)??{failures:0,open:false};
      if(s.open)return; // never re-open dispatch in this run
      if(r.status==='error'&&categories.has(r.errorCategory)){
        s.failures++;
        // Security, authentication and rate-limit failures immediately stop queued calls.
        if(['security_rejection','authentication_or_permission','rate_limit_or_quota'].includes(r.errorCategory)||s.failures>=threshold)s.open=true;
        states.set(p,s);
      }
    },
    snapshot:()=>[...states].map(([provider,s])=>({provider,...s}))
  };
}
export function performanceOrder(configs,history,minSamples=5){
  history=snapshotRequest(history,'invalid_routing');
  if(!Array.isArray(history)||history.length>6||!hasDenseEntries(history)||!int(minSamples,1,1000))throw fail('invalid_routing');
  const byModel=new Map();
  for(const h of history){
    if(!object(h)||h.provider==='custom'||Object.keys(h).some(k=>!['provider','model','attempted','complete','p95LatencyMs'].includes(k))||!configs.some(p=>p.id===h.provider&&p.model===h.model)||!int(h.attempted,1,1000)||!int(h.complete,0,h.attempted)||!int(h.p95LatencyMs,0,3600000))throw fail('invalid_routing');
    const k=JSON.stringify([h.provider,h.model]);if(byModel.has(k))throw fail('invalid_routing');byModel.set(k,h);
  }
  const lookup=p=>{const h=byModel.get(JSON.stringify([p.id,p.model]));return h&&h.attempted>=minSamples?h:null;};
  return configs.slice().sort((a,b)=>{const x=lookup(a),y=lookup(b);if(!x||!y)return x?-1:y?1:0;return (y.complete/y.attempted-x.complete/x.attempted)||x.p95LatencyMs-y.p95LatencyMs;});
}
