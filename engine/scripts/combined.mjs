import {snapshotRequest,snapshotEnv} from './request-data.mjs';
import {readInputBytes} from './input-body.mjs';
import {sumCosts} from './estimate.mjs';
import {parseStrictJson} from './strict-json.mjs';
// Separate review approval; reserves the full original race plan, never reruns it.
import {pathToFileURL} from 'node:url';
import {planDetails} from './race.mjs';
import {judgePlanDetails,judge} from './judge.mjs';
import {isMainModule} from './main-module.mjs';
import {validatePrivacyPolicy,samePrivacyPolicy} from './privacy-policy.mjs';
const fail=code=>Object.assign(new Error(code),{code});
const exact=(x,keys)=>x!==null&&typeof x==='object'&&!Array.isArray(x)&&Object.keys(x).every(k=>keys.includes(k));
const integer=(x,min,max)=>Number.isSafeInteger(x)&&x>=min&&x<=max;
export function combinedPlan(input,env=process.env){
  env=snapshotEnv(env);
  input=snapshotRequest(input,'invalid_combined_input');
  if(!exact(input,['raceRequest','judgeRequest','limits'])||!exact(input.limits,['maxCalls','maxCloudCalls','maxOutputTokens','estimatedBudgetUsd']))throw fail('invalid_combined_input');
  const l=input.limits;
  if(!integer(l.maxCalls,1,7)||!integer(l.maxCloudCalls,0,7)||!integer(l.maxOutputTokens,1,14336)||typeof l.estimatedBudgetUsd!=='number'||!Number.isFinite(l.estimatedBudgetUsd)||l.estimatedBudgetUsd<0||l.estimatedBudgetUsd>1000)throw fail('invalid_combined_limits');
  if(input.raceRequest?.context!==undefined)throw fail('combined_context_requires_separate_review');
  const race=planDetails(input.raceRequest,env),a=race.planned;let review;try{review=judgePlanDetails(input.judgeRequest,env);}catch(e){if(e?.code==='duplicate_judge_model')throw fail('combined_candidate_mismatch');throw e;}
  const b=review.planned;
  if(input.raceRequest.prompt!==input.judgeRequest.prompt)throw fail('combined_prompt_mismatch');
  // RC87: the judge receives candidate text from the race, so it must run under the same privacy policy.
  if(!samePrivacyPolicy(validatePrivacyPolicy(input.raceRequest.privacy),validatePrivacyPolicy(input.judgeRequest.privacy)))throw fail('combined_privacy_mismatch');
  if(a.targets.some(t=>t.provider===b.targets[0].provider))throw fail('combined_judge_not_distinct');
  const matched=new Set();
  for(const c of input.judgeRequest.candidates){
    const t=a.targets.find(t=>t.provider===c.provider&&t.model===c.model);
    if(!t||matched.has(t.targetId))throw fail('combined_candidate_mismatch');
    matched.add(t.targetId);
  }
  const calls=(a.plannedAttempts??a.targets.length)+b.targets.length, cloud=a.plannedCloudCalls+b.plannedCloudCalls, tokens=a.limits.reservedOutputTokens+b.limits.reservedOutputTokens;
  if(calls>l.maxCalls||cloud>l.maxCloudCalls||tokens>l.maxOutputTokens)throw fail('combined_limit_exceeded');
  if(race.amounts===null||review.amounts===null)throw fail('combined_missing_estimate');
  const total=sumCosts([...race.amounts,...review.amounts],l.estimatedBudgetUsd);
  const estimatedUsd=total.value;
  if(total.exceeds)throw fail('combined_budget_exceeded');
  return {status:'combined_planned',reservation:{calls,cloudCalls:cloud,outputTokens:tokens,estimatedUsd},race:a,judge:b,disclaimer:'Full declared original race plan plus one judge call; no race replay. Candidate provenance and prior usage are user supplied, not authenticated. Estimates are not invoice caps; no cross-process or multi-run enforcement.'};
}
export async function combinedReview(input,{env=process.env,fetcher=fetch}={}){
  // Clone JSON-shaped input before any asynchronous operation, and use one environment snapshot.
  const snapshot=snapshotRequest(input,'invalid_combined_input'),environment=snapshotEnv(env);
  const p=combinedPlan(snapshot,environment);
  const result=await judge(snapshot.judgeRequest,{env:environment,fetcher});
  return {status:result.status,reservation:p.reservation,review:result,disclaimer:p.disclaimer};
}
if(isMainModule(import.meta.url)){
  try{const args=process.argv.slice(2);if(args.length!==1||!['--plan','--review'].includes(args[0]))throw fail('invalid_cli_option');const inputBytes=await readInputBytes(process.stdin,256000,()=>fail('input_too_large'));let input;try{input=parseStrictJson(new TextDecoder('utf-8',{fatal:true}).decode(inputBytes),{exactNumbers:true});}catch{throw fail('invalid_json_input');}const out=args[0]==='--plan'?combinedPlan(input):await combinedReview(input);console.log(JSON.stringify(out,null,2));if(out.status==='no_verdict')process.exitCode=2;}catch(e){console.log(JSON.stringify({status:'error',error:e?.code&&/^[a-z_]+$/.test(e.code)?e.code:'combined_operation_failed'}));process.exitCode=1;}
}
