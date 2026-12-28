// Offline advisory only. Caller reports, dates and historical measurements are not
// authenticated. This deliberately does not execute, retry, resume or approve anything.
import {isDeepStrictEqual} from 'node:util';
import {snapshotRequest,snapshotEnv} from './request-data.mjs';
import {hasDenseEntries} from './dense-array.mjs';
import {validate} from './race.mjs';
import {containsCredential} from './credentials.mjs';
import {PROVIDER_KEY_ENVS} from './providers.mjs';
import {sumCosts,compareCosts} from './estimate.mjs';
import {isComplete,isTruncated} from './completion.mjs';
import {verify} from './verify.mjs';
import {failureCategory} from './review.mjs';
import {wilsonInterval95} from './accuracy-profile.mjs';
import {readInputBytes} from './input-body.mjs';
import {parseStrictJson} from './strict-json.mjs';
import {isMainModule} from './main-module.mjs';

const fail=(code='invalid_recovery_advice')=>Object.assign(new Error(code),{code});
const object=x=>x!==null&&typeof x==='object'&&!Array.isArray(x);
const exact=(x,keys)=>object(x)&&Object.keys(x).length===keys.length&&keys.every(k=>Object.hasOwn(x,k));
const int=(x,min,max)=>Number.isSafeInteger(x)&&x>=min&&x<=max;
const list=(x,min,max)=>Array.isArray(x)&&x.length>=min&&x.length<=max&&hasDenseEntries(x);
const id=x=>typeof x==='string'&&/^[a-z][a-z0-9_-]{0,39}$/.test(x);
const unique=xs=>new Set(xs).size===xs.length;
const identity=(provider,model)=>JSON.stringify([provider,model]);
const targetIdentity=t=>identity(t.provider,t.model);
const audienceIdentity=t=>JSON.stringify([t.id,t.provider,t.model]);
const finishes=new Set([null,'stop','length','STOP','MAX_TOKENS','end_turn','stop_sequence','max_tokens','tool_calls','refusal','blocked','incomplete']);
const skipped=new Set(['cancelled','circuit_open','manual_review_required','cooldown_active','probe_not_approved','recovery_probe_limit','cascade_not_permitted','fallback_complete']);
const errors=/^(http_[1-5][0-9]{2}|timeout|cancelled|request_failed|response_too_large|invalid_json|invalid_response_shape|reported_output_limit_exceeded|empty_body|no_text_response|credential_echo|unsafe_custom_address|unsafe_local_response|unsafe_cloud_response)$/;
const reserve=c=>({calls:c.limits.reservedOutputTokens/c.maxTokens,cloudCalls:c.cloudCount,outputTokens:c.limits.reservedOutputTokens,estimatedUsd:c.plannedUsd});
const within=(r,l)=>r.calls<=l.maxCalls&&r.cloudCalls<=l.maxCloudCalls&&r.outputTokens<=l.maxOutputTokens;
const explicit=r=>object(r)&&Array.isArray(r.targets)&&!Object.hasOwn(r,'providers');

function inspect(report,c){
  const held=new Set(c.recovery.map(e=>e.provider)),attempted=new Set(),findings=[];
  if(report===null)return {held,attempted,findings,hold:'unknown_dispatch_manual_reconciliation'};
  const bad=()=>{throw fail('inconsistent_prior_report');};
  if(!object(report)||report.mode!==c.mode||!list(report.results,c.configs.length,c.configs.length)||
    !object(report.limits)||report.limits.reservedOutputTokens!==c.limits.reservedOutputTokens||
    !object(report.budget)||report.budget.plannedCloudCalls!==c.cloudCount||
    report.budget.assumedInputTokens!==c.assumedInputTokens||report.budget.plannedEstimatedUsd!==c.plannedUsd)bad();
  let complete=false,security=false,cancelled=false,uncertain=false,manualResponse=false,fallbackSkipped=false;
  for(let i=0;i<c.configs.length;i++){
    const p=c.configs[i],r=report.results[i];
    if(!object(r)||r.provider!==p.id||r.model!==p.model||r.targetId!==p.targetId)bad();
    const allowed=!c.cascadeAllowed||c.cascadeAllowed.includes(p.targetId);
    if(!allowed&&(r.status!=='not_called'||r.reason!=='cascade_not_permitted'))bad();
    const n=r.attempts===undefined?(r.status==='not_called'?0:1):r.attempts;
    if(!int(n,r.status==='not_called'?0:1,c.retry?.maxAttempts??1))bad();
    // Earlier retry failures are not individually present in a race report.
    if(n>1)held.add(p.id);
    if(c.mode==='fallback'&&complete&&r.status!=='not_called')bad();
    let reason;
    if(r.status==='ok'){
      attempted.add(identity(p.id,p.model));
      if(typeof r.text!=='string'||!r.text.trim()||r.text.length>100000||!finishes.has(r.finish))bad();
      if(containsCredential(r.text,c.knownKeys)){security=true;reason='security_rejection';}
      else if(isComplete(r)){
        if(!c.check||verify(r.text,c.check).passed===true){complete=true;reason='complete_candidate';}
        else reason='reference_or_check_failed';
      }else if(['refusal','blocked','tool_calls'].includes(r.finish)){manualResponse=true;reason='response_requires_manual_review';}
      else reason=isTruncated(r)?'truncated_response':'incomplete_response';
    }else if(r.status==='error'){
      if(typeof r.error!=='string'||!errors.test(r.error))bad();
      attempted.add(identity(p.id,p.model));
      reason=r.error==='cancelled'?'cancelled':failureCategory(r.error);
      held.add(p.id);
      security||=reason==='security_rejection';cancelled||=reason==='cancelled';
    }else if(r.status==='not_called'){
      if(!skipped.has(r.reason))bad();
      if(r.reason==='fallback_complete'){
        if(c.mode!=='fallback'||!complete)fallbackSkipped=true;
      }else if(r.reason==='cascade_not_permitted'){
        if(allowed)bad();
      }else {
        held.add(p.id);cancelled||=r.reason==='cancelled';
      }
      if(n>0){uncertain=true;attempted.add(identity(p.id,p.model));}
      reason=r.reason;
    }else bad();
    findings.push({targetId:p.targetId,provider:p.id,model:p.model,reason});
  }
  if(fallbackSkipped&&!security)bad();
  // Never rely on report.verification, observed billing, or winner fields.
  const hold=security?'security_incident_manual_review':cancelled?'cancelled_no_new_calls':uncertain?'unknown_dispatch_manual_reconciliation':complete?'complete_candidate_available':manualResponse?'response_requires_manual_review':null;
  return {held,attempted,findings,hold};
}

function preservesPolicy(original,candidate){
  const a=original.routing,b=candidate.routing;
  if(!isDeepStrictEqual(a?.requirements,b?.requirements))return false;
  if(!['accuracy-cost','difficulty-adaptive','adaptive-cascade','qualified-cost'].includes(a?.policy))return true;
  // Keep the declared accuracy/qualification gate. Evidence can describe the new
  // model pool, but neither the threshold nor freshness requirement may weaken.
  if(!b||['policy','task','difficulty','minAccuracyPercent','minSamples'].some(k=>!isDeepStrictEqual(a[k],b[k])))return false;
  if(a.policy==='qualified-cost'){
    // A fresh alternative may have a new date pin and evidence for its own
    // pool, but its operational criteria may not be weakened or redefined.
    const {asOf:oldDay,...oldPolicy}=a.performancePolicy;
    const {asOf:newDay,...newPolicy}=b.performancePolicy;
    if(!isDeepStrictEqual(oldPolicy,newPolicy)||b.qualification.maxTargets>a.qualification.maxTargets||
      b.qualification.maxP95LatencyMs>a.qualification.maxP95LatencyMs)return false;
  }
  if(a.cascade?.acceptance!==b.cascade?.acceptance||
    (a.cascade&&b.cascade.maxTargets>a.cascade.maxTargets))return false;
  if(a.evidenceTimeline!==undefined&&(b.evidenceTimeline===undefined||b.maxEvidenceAgeDays>a.maxEvidenceAgeDays))return false;
  return true;
}

export function recoveryAdvice(raw,env=process.env,{now=Date.now}={}){
  const input=snapshotRequest(raw,'invalid_recovery_advice'),environment=snapshotEnv(env);
  if(!exact(input,['originalRequest','originalPlannedAtMs','report','alternatives','limits','history','minSamples','ranking']))throw fail();
  const {originalRequest,originalPlannedAtMs,report,alternatives,limits,history,minSamples,ranking}=input;
  const time=now();
  if(!int(time,0,253402300799999)||!int(originalPlannedAtMs,0,time))throw fail('invalid_time');
  if(!explicit(originalRequest)||!list(alternatives,1,6)||alternatives.some(a=>!exact(a,['id','request'])||!id(a.id)||!explicit(a.request))||
    !unique(alternatives.map(a=>a.id))||!exact(limits,['maxCalls','maxCloudCalls','maxOutputTokens','estimatedBudgetUsd'])||
    !int(limits.maxCalls,1,36)||!int(limits.maxCloudCalls,0,36)||!int(limits.maxOutputTokens,1,73728)||
    typeof limits.estimatedBudgetUsd!=='number'||!Number.isFinite(limits.estimatedBudgetUsd)||limits.estimatedBudgetUsd<0||limits.estimatedBudgetUsd>1000||
    !list(history,0,42)||!int(minSamples,1,1000)||!['reliability_first','cost_first'].includes(ranking))throw fail();
  const keys=PROVIDER_KEY_ENVS.map(k=>environment[k]).filter(k=>typeof k==='string'&&k.length);
  if(alternatives.some(a=>containsCredential(a.id,keys)))throw fail('credential_in_input');
  let original;
  try{original=validate(originalRequest,environment,{now:()=>originalPlannedAtMs});}
  catch{throw fail('invalid_original_request');}
  const prior=reserve(original),incident=inspect(report,original);
  const audience=new Set(originalRequest.targets.map(audienceIdentity));
  const declared=new Set([originalRequest,...alternatives.map(a=>a.request)].flatMap(r=>r.targets.filter(t=>object(t)&&typeof t.provider==='string'&&typeof t.model==='string').map(targetIdentity)));
  const measurements=new Map();
  for(const h of history){
    if(!exact(h,['provider','model','attempted','complete','p95LatencyMs'])||typeof h.provider!=='string'||typeof h.model!=='string'||h.provider==='custom'||
      !declared.has(targetIdentity(h))||measurements.has(targetIdentity(h))||!int(h.attempted,1,1000)||!int(h.complete,0,h.attempted)||!int(h.p95LatencyMs,0,3600000)||
      containsCredential(h.model,keys))throw fail('invalid_recovery_history');
    measurements.set(targetIdentity(h),h);
  }
  const hold=incident.hold??(original.amounts===null?'prior_estimate_unknown':!within(prior,limits)||sumCosts(original.amounts,limits.estimatedBudgetUsd).exceeds?'prior_reservation_exceeds_limits':null);
  const candidates=[];
  const assessed=alternatives.map(({id:alternativeId,request},index)=>{
    const blocked=reason=>({id:alternativeId,status:'blocked',reason});
    if(hold)return blocked(hold);
    let c;
    try{c=validate(request,environment,{now:()=>time});}catch{return blocked('invalid_alternative_request');}
    if(request.prompt!==originalRequest.prompt||c.prompt!==original.prompt||
      !isDeepStrictEqual(originalRequest.check,request.check)||!isDeepStrictEqual(originalRequest.privacy,request.privacy)||
      (originalRequest.allowCloud!==true&&request.allowCloud===true)||!preservesPolicy(originalRequest,request))return blocked('task_or_policy_changed');
    if(originalRequest.context!==undefined&&request.targets.some(t=>!audience.has(audienceIdentity(t))))return blocked('new_context_recipient');
    if(request.retry!==undefined)return blocked('retry_not_allowed');
    if(c.recovery.length)return blocked('alternative_has_recovery_hold');
    if(original.limits.circuitThreshold!==null&&(c.limits.circuitThreshold===null||c.limits.circuitThreshold>original.limits.circuitThreshold))return blocked('task_or_policy_changed');
    if(request.targets.some(t=>t.provider==='custom'))return blocked('custom_endpoint_requires_manual_review');
    if(request.targets.some(t=>incident.held.has(t.provider)))return blocked('provider_on_hold');
    if(request.targets.some(t=>incident.attempted.has(targetIdentity(t))))return blocked('previously_attempted_model');
    const reservation=reserve(c);
    const combined={calls:prior.calls+reservation.calls,cloudCalls:prior.cloudCalls+reservation.cloudCalls,outputTokens:prior.outputTokens+reservation.outputTokens};
    if(!within(combined,limits))return blocked('aggregate_limit_exceeded');
    if(c.amounts===null)return blocked('missing_alternative_estimate');
    const cost=sumCosts([...original.amounts,...c.amounts],limits.estimatedBudgetUsd);
    if(cost.exceeds)return blocked('aggregate_budget_exceeded');
    combined.estimatedUsd=cost.value;
    const eligible=c.configs.filter(p=>!c.cascadeAllowed||c.cascadeAllowed.includes(p.targetId));
    if(!eligible.length)return blocked('no_eligible_target');
    const samples=eligible.map(p=>measurements.get(identity(p.id,p.model)));
    const measured=samples.every(h=>h&&h.attempted>=minSamples);
    const evidence={status:measured?'caller_supplied_completion_history':'insufficient_history',
      minCompletionLower95:measured?Math.min(...samples.map(h=>wilsonInterval95(h.complete,h.attempted).lower)):null,
      maxP95LatencyMs:measured?Math.max(...samples.map(h=>h.p95LatencyMs)):null};
    const result={id:alternativeId,status:'eligible_for_fresh_approval',reservation,combined,evidence,
      targets:request.targets.map(t=>({targetId:t.id,provider:t.provider,model:t.model})),
      eligibleTargetIds:eligible.map(p=>p.targetId)};
    candidates.push({result,amounts:c.amounts,index});
    return result;
  });
  const reliability=(a,b)=>Number(b.result.evidence.minCompletionLower95!==null)-Number(a.result.evidence.minCompletionLower95!==null)||
    (b.result.evidence.minCompletionLower95??0)-(a.result.evidence.minCompletionLower95??0);
  const latency=(a,b)=>(a.result.evidence.maxP95LatencyMs??Infinity)===(b.result.evidence.maxP95LatencyMs??Infinity)?0:
    (a.result.evidence.maxP95LatencyMs??Infinity)<(b.result.evidence.maxP95LatencyMs??Infinity)?-1:1;
  candidates.sort((a,b)=>(ranking==='cost_first'?compareCosts(a.amounts,b.amounts)||reliability(a,b):reliability(a,b)||compareCosts(a.amounts,b.amounts))||latency(a,b)||a.index-b.index);
  return {status:hold?'recovery_held':candidates.length?'recovery_advised':'no_eligible_alternative',execution:'not_run',approval:'fresh_user_approval_required',
    holdReason:hold,priorReservation:prior,findings:incident.findings,alternatives:assessed,rankedAlternativeIds:candidates.map(c=>c.result.id),
    recommendedAlternativeId:candidates[0]?.result.id??null,
    disclaimer:'Unauthenticated caller report, rates, plan time and completion history; consistency checks are not proof of dispatch or factual accuracy. Full prior reservation is retained. Alternatives are mutually exclusive, not authorizations. Replan and obtain fresh human approval before any new call; no automatic retry, billing guarantee or durable budget enforcement.'};
}
if(isMainModule(import.meta.url)){
  try{
    if(process.argv.length!==3||process.argv[2]!=='--plan')throw fail('invalid_cli_option');
    const bytes=await readInputBytes(process.stdin,6000000,()=>fail('input_too_large'));
    let input;try{input=parseStrictJson(new TextDecoder('utf-8',{fatal:true}).decode(bytes),{exactNumbers:true});}catch{throw fail('invalid_json_input');}
    console.log(JSON.stringify(recoveryAdvice(input),null,2));
  }catch(e){
    const safe=['invalid_recovery_advice','invalid_time','invalid_original_request','inconsistent_prior_report','invalid_recovery_history','credential_in_input','invalid_cli_option','input_too_large','invalid_json_input'];
    console.log(JSON.stringify({status:'error',error:safe.includes(e?.code)?e.code:'invalid_recovery_advice'}));process.exitCode=1;
  }
}
