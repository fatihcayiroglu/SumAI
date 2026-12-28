import {snapshotRequest,snapshotEnv} from './request-data.mjs';
import {hasDenseEntries} from './dense-array.mjs';
import {readInputBytes} from './input-body.mjs';
import {sumCosts} from './estimate.mjs';
// Bounded smoke suite. All targets validated before any request; sequential, no retries.
import {pathToFileURL} from 'node:url';
import {parseStrictJson} from './strict-json.mjs';
import {acceptance,acceptancePlanDetails} from './acceptance.mjs';
import {isMainModule} from './main-module.mjs';
const fail=code=>Object.assign(new Error(code),{code});
const exact=(x,keys)=>x!==null&&typeof x==='object'&&!Array.isArray(x)&&Object.keys(x).every(k=>keys.includes(k));
const bounded=(n,min,max)=>Number.isSafeInteger(n)&&n>=min&&n<=max;
const budget=n=>typeof n==='number'&&Number.isFinite(n)&&n>=0&&n<=1000;
function prepare(input,env){
  env=snapshotEnv(env);
  if(!exact(input,['targets','allowCloud','maxCalls','maxCloudCalls','estimatedBudgetUsd'])||!Array.isArray(input.targets)||input.targets.length<1||input.targets.length>7||!bounded(input.maxCalls,1,7)||!bounded(input.maxCloudCalls,0,7)||typeof input.allowCloud!=='boolean'||!budget(input.estimatedBudgetUsd))throw fail('invalid_batch_input');
  if(!hasDenseEntries(input.targets)||input.targets.some(t=>!t||typeof t!=='object'||Array.isArray(t))||new Set(input.targets.map(t=>t.provider)).size!==input.targets.length)throw fail('duplicate_or_invalid_batch_provider');
  const details=input.targets.map(t=>acceptancePlanDetails(t,env)),plans=details.map(d=>d.planned);
  const calls=plans.length,cloud=plans.reduce((n,p)=>n+p.plannedCloudCalls,0);
  if(calls>input.maxCalls||cloud>input.maxCloudCalls)throw fail('batch_call_limit');
  if(cloud&&!input.allowCloud)throw fail('batch_cloud_approval_required');
  if(details.some(d=>d.amounts===null||!budget(d.planned.plannedEstimatedUsd)))throw fail('batch_missing_estimate');
  const total=sumCosts(details.flatMap(d=>d.amounts),input.estimatedBudgetUsd);
  if(total.exceeds)throw fail('batch_budget_exceeded');
  return {plans,reservation:{calls,cloudCalls:cloud,estimatedUsd:total.value}};
}
const disclaimer='Fixed numeric smoke per selected provider only. Estimates are not invoice caps. Fixture transport may be injected; no quality, agent-host, independent audit or marketplace acceptance claim. A local Ollama service must be operator-confirmed local; its own upstream behavior is not verified.';
export function batchPlan(input,env=process.env){const p=prepare(snapshotRequest(input,'invalid_batch_input'),env);return {status:'planned',execution:'not_run',scope:'provider_smoke_batch',...p,disclaimer};}
export async function batchAcceptance(input,{env=process.env,fetcher=fetch,execute=false}={}){
  if(execute!==true)return batchPlan(input,env);
  const snapshot=snapshotRequest(input,'invalid_batch_input'),environment=snapshotEnv(env);const p=prepare(snapshot,environment);
  const results=[];let stopped=false;
  for(const t of snapshot.targets){
    if(stopped){results.push({provider:t.provider,model:t.model,status:'not_run',execution:'not_run'});continue;}
    try{results.push(await acceptance(t,{env:environment,fetcher,execute:true}));}
    catch{results.push({provider:t.provider,model:t.model,status:'error',execution:'unknown',error:'batch_target_unexpected_failure'});stopped=true;}
  }
  const passed=results.filter(r=>r.status==='pass').length;
  return {status:passed===results.length?'pass':'fail',execution:'started',scope:'provider_smoke_batch',reservation:p.reservation,counts:{selected:results.length,passed,failed:results.filter(r=>r.status==='fail').length,errors:results.filter(r=>r.status==='error').length,notRun:results.filter(r=>r.status==='not_run').length},results,recordedAt:new Date().toISOString(),disclaimer};
}
if(isMainModule(import.meta.url)){
  try{const flags=process.argv.slice(2);if(flags.length>1||flags.length===1&&!['--plan','--execute'].includes(flags[0]))throw fail('invalid_cli_option');const inputBytes=await readInputBytes(process.stdin,65536,()=>fail('input_too_large'));let input;try{input=parseStrictJson(new TextDecoder('utf-8',{fatal:true}).decode(inputBytes),{exactNumbers:true});}catch{throw fail('invalid_json_input');}const out=await batchAcceptance(input,{execute:flags[0]==='--execute'});console.log(JSON.stringify(out,null,2));if(out.status==='fail')process.exitCode=2;
  }catch(e){console.log(JSON.stringify({status:'error',error:e?.code&&/^[a-z_]+$/.test(e.code)?e.code:'batch_operation_failed'}));process.exitCode=1;}
}
