// Unified commercial task entry: signed entitlement -> feature/spend gate -> atomic
// usage reservation -> validated orchestration -> commit on success / release on failure.
// SECURITY NOTE: client-side enforcement is tamper-evident at best. Authoritative quota,
// founder-slot and entitlement revocation decisions belong to the commercial backend.
import {race,planDetails} from './race.mjs';
import {judge,judgePlanDetails} from './judge.mjs';
import {combinedPlan,combinedReview} from './combined.mjs';
import {debatePlan,debate,debateSynthesisPlan,debateSynthesis} from './debate.mjs';
import {executeGatedTask} from './commercial-gate.mjs';
import {snapshotRequest,snapshotEnv} from './request-data.mjs';
import {sumEstimates} from './estimate.mjs';

const fail=code=>Object.assign(new Error(code),{code});
const usd=v=>typeof v==='number'&&Number.isFinite(v)&&v>=0;
// An explicit estimate may raise, never lower, a determinable planned estimate; otherwise a caller
// could pass 0 to slip a priced cloud task under the spend limits.
function requireEstimate(explicit,planned){
  if(explicit!==undefined&&!usd(explicit))throw fail('missing_price_estimate');
  const estimate=usd(planned)?(explicit===undefined?planned:Math.max(explicit,planned)):explicit;
  if(!usd(estimate))throw fail('missing_price_estimate');
  return estimate;
}
// Plan and execute the same immutable request: snapshot once so the request cannot change between
// estimation/reservation and dispatch. Hostile inputs keep their module-specific error codes.
function stableRequest(input,env,plan,code){
  const environment=snapshotEnv(env);
  let request;
  try{request=snapshotRequest(input,code);}catch(error){plan(input,environment);throw error;}
  return {request,environment};
}

export async function runCommercialRace({input,taskId,envelope,licenseOptions,account,spendPolicy,approved=false,estimateUsd,spentTodayUsd=0,spentThisMonthUsd=0,advanced,feature,env=process.env,raceOptions={}}={}){
  const {request,environment}=stableRequest(input,env,planDetails,'invalid_race_input');
  const planned=planDetails(request,environment).planned;
  // Multi-target races are advanced by business rule; a caller may not downgrade them.
  if(advanced!==undefined&&typeof advanced!=='boolean')throw fail('invalid_task_kind');
  if(advanced===false&&planned.targets.length>1)throw fail('invalid_task_kind');
  const isAdvanced=planned.targets.length>1||advanced===true;
  const estimate=requireEstimate(estimateUsd,planned.plannedEstimatedUsd);
  const gated=await executeGatedTask({taskId,advanced:isAdvanced,envelope,licenseOptions,account,estimateUsd:estimate,spentTodayUsd,spentThisMonthUsd,spendPolicy,approved,feature,execute:()=>race(request,{...raceOptions,env:environment}),success:out=>out.status!=='failed'});
  return {...gated,planned};
}

export async function runCommercialJudge({input,taskId,envelope,licenseOptions,account,spendPolicy,approved=false,estimateUsd,spentTodayUsd=0,spentThisMonthUsd=0,feature,env=process.env,judgeOptions={}}={}){
  const {request,environment}=stableRequest(input,env,judgePlanDetails,'invalid_judge_input');
  const planned=judgePlanDetails(request,environment).planned;
  const estimate=requireEstimate(estimateUsd,planned.plannedEstimatedUsd);
  const gated=await executeGatedTask({taskId,advanced:true,envelope,licenseOptions,account,estimateUsd:estimate,spentTodayUsd,spentThisMonthUsd,spendPolicy,approved,feature,execute:()=>judge(request,{...judgeOptions,env:environment}),success:out=>out.status==='advisory_verdict'});
  return {...gated,planned};
}

export async function runCommercialCombined({input,taskId,envelope,licenseOptions,account,spendPolicy,approved=false,estimateUsd,spentTodayUsd=0,spentThisMonthUsd=0,feature,env=process.env,combinedOptions={}}={}){
  const {request,environment}=stableRequest(input,env,combinedPlan,'invalid_combined_input');
  const planned=combinedPlan(request,environment);
  const estimate=requireEstimate(estimateUsd,planned.reservation.estimatedUsd);
  const gated=await executeGatedTask({taskId,advanced:true,envelope,licenseOptions,account,estimateUsd:estimate,spentTodayUsd,spentThisMonthUsd,spendPolicy,approved,feature,execute:()=>combinedReview(request,{...combinedOptions,env:environment}),success:out=>out.status==='advisory_verdict'});
  return {...gated,planned};
}

// One logical SumAI task: a race and, only when explicitly approved, one advisory judge review of
// that race's eligible candidates, under ONE task identifier, ONE reservation and ONE commit.
// The judge's worst-case estimate is reserved before dispatch together with the race estimate.
// A later, separately requested review of the same candidates is a separate task by design.
const REVIEW_KEYS=['approved','judge','allowCloud','rate','estimatedBudgetUsd','maxTokens','timeoutMs','rubric'];
const own=(o,k)=>Object.hasOwn(o,k);
function judgeInputFor(raceRequest,review,candidates){
  const input={prompt:raceRequest.prompt,candidates,judge:review.judge,approveCandidateTransfer:true};
  for(const key of ['allowCloud','rate','estimatedBudgetUsd','maxTokens','timeoutMs','rubric'])if(own(review,key))input[key]=review[key];
  if(own(raceRequest,'privacy'))input.privacy=raceRequest.privacy;
  return input;
}
// Worst case for any judge prompt the race could later produce: two candidates (smallest fixed
// overhead) filled up to the race engine's prompt limit with 3-byte UTF-8 characters, the maximum
// bytes per UTF-16 unit. Real targets supply provider/model identities, so distinctness and privacy
// rules are validated before reservation exactly as for the real review.
function worstCaseJudge(raceRequest,review,targets,env){
  if(targets.length<2)throw fail('review_requires_multiple_targets');
  const make=(a,b)=>judgeInputFor(raceRequest,review,[{label:'R1',text:'\u4e00'.repeat(a),provider:targets[0].provider,model:targets[0].model},{label:'R2',text:'\u4e00'.repeat(b),provider:targets[1].provider,model:targets[1].model}]);
  // Each fill character adds one prompt unit; stay within both the judge's per-candidate limit
  // and the shared prompt limit so the worst case is itself a valid, plannable judge request.
  const split=n=>make(Math.min(12000,Math.ceil(n/2)),Math.min(12000,Math.floor(n/2)));
  const fits=n=>{try{judgePlanDetails(split(n),env);return true;}catch(e){if(e?.code==='invalid_prompt')return false;throw e;}};
  let lo=2,hi=24000;
  while(lo<hi){const mid=Math.ceil((lo+hi)/2);if(fits(mid))lo=mid;else hi=mid-1;}
  return judgePlanDetails(split(lo),env).planned;
}
function prepareTask(input,env){
  if(input===null||typeof input!=='object'||Array.isArray(input)||Object.keys(input).some(k=>k!=='race'&&k!=='review')||!own(input,'race'))throw fail('invalid_task_input');
  const raceRequest=input.race;
  const raced=planDetails(raceRequest,env).planned;
  const review=input.review;
  if(review===undefined)return {raceRequest,raced,review:null,judgePlanned:null};
  if(review===null||typeof review!=='object'||Array.isArray(review)||Object.keys(review).some(k=>!REVIEW_KEYS.includes(k))||typeof review.approved!=='boolean')throw fail('invalid_review_request');
  if(review.approved!==true)return {raceRequest,raced,review,judgePlanned:null};
  if(raceRequest.context!==undefined)throw fail('context_requires_separate_review');
  return {raceRequest,raced,review,judgePlanned:worstCaseJudge(raceRequest,review,raced.targets,env)};
}
export function commercialTaskPlan(input,env=process.env){
  const environment=snapshotEnv(env);
  const request=snapshotRequest(input,'invalid_task_input');
  const {raced,review,judgePlanned}=prepareTask(request,environment);
  const parts=[raced.plannedEstimatedUsd,...(judgePlanned?[judgePlanned.plannedEstimatedUsd]:[])];
  const estimate=parts.every(usd)?sumEstimates(parts).value:null;
  return {status:'planned',accounting:'one_logical_task',taskUnits:1,advanced:raced.targets.length>1||judgePlanned!==null,review:review===null?'not_requested':review.approved?'approved':'denied',race:raced,judge:judgePlanned?{...judgePlanned,estimateBasis:'worst_case_candidate_length'}:null,plannedEstimatedUsd:estimate,disclaimer:'Estimate from user-supplied rates and approximate token assumptions; not a verified invoice or hard cap. Failed or partial provider requests may still be billed.'};
}
export async function runCommercialTask({input,taskId,envelope,licenseOptions,account,spendPolicy,approved=false,estimateUsd,spentTodayUsd=0,spentThisMonthUsd=0,feature,env=process.env,raceOptions={},judgeOptions={}}={}){
  const environment=snapshotEnv(env);
  const request=snapshotRequest(input,'invalid_task_input');
  const planned=commercialTaskPlan(request,environment);
  const estimate=requireEstimate(estimateUsd,planned.plannedEstimatedUsd);
  const reservedJudgeUsd=planned.judge?planned.judge.plannedEstimatedUsd:null;
  const execute=async()=>{
    const raced=await race(request.race,{...raceOptions,env:environment});
    if(request.review===undefined)return {status:raced.status,race:raced,review:{status:'not_requested'}};
    if(request.review.approved!==true)return {status:raced.status,race:raced,review:{status:'denied',calls:0}};
    const packet=raced.review;
    if(!packet||packet.status!=='review_ready')return {status:raced.status,race:raced,review:{status:'skipped',reason:'insufficient_candidates',calls:0}};
    const ids=new Map(packet.identityMap.map(r=>[r.label,r]));
    const candidates=packet.candidates.map(c=>({label:c.label,text:c.text,provider:ids.get(c.label).provider,model:ids.get(c.label).model}));
    if(candidates.length>6||candidates.some(c=>c.text.length>12000))return {status:raced.status,race:raced,review:{status:'skipped',reason:'candidate_exceeds_judge_limits',calls:0}};
    const judgeInput=judgeInputFor(request.race,request.review,candidates);
    let actual;
    try{actual=judgePlanDetails(judgeInput,environment).planned;}
    catch(error){return {status:raced.status,race:raced,review:{status:'skipped',reason:error?.code&&/^[a-z_]+$/.test(error.code)?error.code:'invalid_judge_input',calls:0}};}
    // Never dispatch a judge call whose estimate exceeds what was authorized and reserved.
    if(usd(reservedJudgeUsd)&&(!usd(actual.plannedEstimatedUsd)||sumEstimates([actual.plannedEstimatedUsd],reservedJudgeUsd).exceeds))return {status:raced.status,race:raced,review:{status:'skipped',reason:'judge_estimate_exceeds_reservation',calls:0}};
    try{
      const verdict=await judge(judgeInput,{...judgeOptions,env:environment});
      return {status:raced.status,race:raced,review:{...verdict,calls:1,identityMap:packet.identityMap,blinding:'labels_shuffled_by_race_review_packet; judge prompt contains labels and texts only'}};
    }catch(error){return {status:raced.status,race:raced,review:{status:'error',error:error?.code&&/^[a-z_]+$/.test(error.code)?error.code:'unexpected_error',calls:1}};}
  };
  // The logical task succeeds when the race delivered at least one response; a failed, skipped or
  // abstaining judge is reported in the result and never charges a second unit.
  const gated=await executeGatedTask({taskId,advanced:planned.advanced,envelope,licenseOptions,account,estimateUsd:estimate,spentTodayUsd,spentThisMonthUsd,spendPolicy,approved,feature,execute,success:out=>out.race.status!=='failed'});
  return {...gated,planned};
}

// Each explicitly approved debate stage is one advanced logical task, not one
// unit per reviewer. The separate synthesis phase has its own approval and ID.
export async function runCommercialDebate({input,taskId,envelope,licenseOptions,account,spendPolicy,approved=false,estimateUsd,spentTodayUsd=0,spentThisMonthUsd=0,feature,env=process.env,debateOptions={}}={}){
  const {request,environment}=stableRequest(input,env,debatePlan,'invalid_debate_input');
  const planned=debatePlan(request,environment);
  const estimate=requireEstimate(estimateUsd,planned.reservation.estimatedUsd);
  const gated=await executeGatedTask({taskId,advanced:true,envelope,licenseOptions,account,spendPolicy,approved,
    estimateUsd:estimate,spentTodayUsd,spentThisMonthUsd,feature,execute:()=>debate(request,{...debateOptions,env:environment}),
    success:out=>['debate_complete','partial_debate'].includes(out.status)});
  return {...gated,planned};
}

export async function runCommercialDebateSynthesis({input,taskId,envelope,licenseOptions,account,spendPolicy,approved=false,estimateUsd,spentTodayUsd=0,spentThisMonthUsd=0,feature,env=process.env,debateOptions={}}={}){
  const {request,environment}=stableRequest(input,env,debateSynthesisPlan,'invalid_debate_input');
  const planned=debateSynthesisPlan(request,environment);
  const estimate=requireEstimate(estimateUsd,planned.plannedEstimatedUsd);
  const gated=await executeGatedTask({taskId,advanced:true,envelope,licenseOptions,account,spendPolicy,approved,
    estimateUsd:estimate,spentTodayUsd,spentThisMonthUsd,feature,execute:()=>debateSynthesis(request,{...debateOptions,env:environment}),
    success:out=>out.status==='advisory_verdict'});
  return {...gated,planned};
}
