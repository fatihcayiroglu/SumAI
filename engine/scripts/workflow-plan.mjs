// Static offline multi-stage reservation. This command never executes a stage,
// inserts model-generated text, or approves later transfers on the user's behalf.
import {snapshotRequest,snapshotEnv} from './request-data.mjs';
import {hasDenseEntries} from './dense-array.mjs';
import {planDetails} from './race.mjs';
import {sumCosts} from './estimate.mjs';
import {containsCredential} from './credentials.mjs';
import {PROVIDER_KEY_ENVS} from './providers.mjs';
import {readInputBytes} from './input-body.mjs';
import {parseStrictJson} from './strict-json.mjs';
import {isMainModule} from './main-module.mjs';
const fail=(code='invalid_workflow_plan')=>Object.assign(new Error(code),{code});
const exact=(x,keys)=>x!==null&&typeof x==='object'&&!Array.isArray(x)&&Object.keys(x).length===keys.length&&keys.every(k=>Object.hasOwn(x,k));
const int=(x,min,max)=>Number.isSafeInteger(x)&&x>=min&&x<=max;
const id=x=>typeof x==='string'&&/^[a-z][a-z0-9_-]{0,39}$/.test(x);
const unique=xs=>new Set(xs).size===xs.length;
export function workflowPlan(raw,env=process.env,{now=Date.now}={}){
  const input=snapshotRequest(raw,'invalid_workflow_plan'),environment=snapshotEnv(env);
  if(!exact(input,['stages','limits']))throw fail();
  const {stages,limits}=input;
  if(!Array.isArray(stages)||!hasDenseEntries(stages)||stages.length<1||stages.length>6||
    !exact(limits,['maxCalls','maxCloudCalls','maxOutputTokens','estimatedBudgetUsd'])||
    !int(limits.maxCalls,1,36)||!int(limits.maxCloudCalls,0,36)||!int(limits.maxOutputTokens,1,73728)||
    typeof limits.estimatedBudgetUsd!=='number'||!Number.isFinite(limits.estimatedBudgetUsd)||limits.estimatedBudgetUsd<0||limits.estimatedBudgetUsd>1000)throw fail();
  if(stages.some(s=>!exact(s,['id','dependsOn','request'])||!id(s.id)||!Array.isArray(s.dependsOn)||!hasDenseEntries(s.dependsOn)||s.dependsOn.length>5||!unique(s.dependsOn)||s.dependsOn.some(d=>!id(d))||!s.request||typeof s.request!=='object'||Array.isArray(s.request))||!unique(stages.map(s=>s.id)))throw fail();
  const ids=new Set(stages.map(s=>s.id)),secrets=PROVIDER_KEY_ENVS.map(k=>environment[k]).filter(k=>typeof k==='string'&&k.length);
  if(stages.some(s=>containsCredential(s.id,secrets)))throw fail('credential_in_input');
  if(stages.some(s=>s.dependsOn.some(d=>!ids.has(d))))throw fail();
  // Stable topological order, choosing the first caller-listed ready stage.
  const ordered=[],ready=new Set();
  while(ordered.length<stages.length){
    const stage=stages.find(s=>!ready.has(s.id)&&s.dependsOn.every(d=>ready.has(d)));
    if(!stage)throw fail('workflow_dependency_cycle');
    ready.add(stage.id);ordered.push(stage);
  }
  // One host-clock snapshot for every stage. The plan is static; future handoffs,
  // date changes or altered model/context data need a new plan and approval.
  const time=now();
  if(!Number.isSafeInteger(time)||time<0||time>253402300799999)throw fail('invalid_time');
  const details=ordered.map(s=>({stage:s,detail:planDetails(s.request,environment,{now:()=>time})}));
  let calls=0,cloudCalls=0,outputTokens=0;
  for(const {detail:{planned:p}} of details){
    // Use the fully reserved pool, not the capability-filtered returned target
    // list. Includes every approved retry, fallback position and omitted target.
    calls+=p.limits.reservedOutputTokens/p.maxTokens;
    cloudCalls+=p.plannedCloudCalls;outputTokens+=p.limits.reservedOutputTokens;
  }
  if(calls>limits.maxCalls||cloudCalls>limits.maxCloudCalls||outputTokens>limits.maxOutputTokens)throw fail('workflow_limit_exceeded');
  if(details.some(d=>d.detail.amounts===null))throw fail('workflow_missing_estimate');
  const sum=sumCosts(details.flatMap(d=>d.detail.amounts),limits.estimatedBudgetUsd);
  if(sum.exceeds)throw fail('workflow_budget_exceeded');
  return {status:'workflow_planned',scope:'static_caller_defined_stages',execution:'not_run',
    reservation:{calls,cloudCalls,outputTokens,estimatedUsd:sum.value},
    stages:details.map(({stage,detail})=>({id:stage.id,dependsOn:stage.dependsOn,
      handoff:stage.dependsOn.length?'separate_approval_and_replan':'none',
      planned:detail.planned})),
    limits,disclaimer:'Declared requests only, with full approved-pool estimated reservations. No automatic decomposition, execution or transfer. After a stage, explicitly approve any dependency output before inserting it into context; replan the changed requests and remaining budget. No invoice or correctness guarantee.'};
}
if(isMainModule(import.meta.url)){
  try{
    if(process.argv.length!==2&&!(process.argv.length===3&&process.argv[2]==='--plan'))throw fail('invalid_cli_option');
    const bytes=await readInputBytes(process.stdin,512000,()=>fail('input_too_large'));
    let input;try{input=parseStrictJson(new TextDecoder('utf-8',{fatal:true}).decode(bytes),{exactNumbers:true});}catch{throw fail('invalid_json_input');}
    console.log(JSON.stringify(workflowPlan(input),null,2));
  }catch(e){console.log(JSON.stringify({status:'error',error:e?.code&&/^[a-z_]+$/.test(e.code)?e.code:'invalid_workflow_plan'}));process.exitCode=1;}
}
