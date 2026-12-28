// Bounded two-stage advisory debate. Stage 1 fans one approved blinded packet out
// to distinct configured reviewers. Stage 2 is a new, separately approved synthesis
// of selected reviewer outputs. There is no automatic transfer or recursive model call.
import {snapshotFields,snapshotEnv,explicitlyTrue} from './request-data.mjs';
import {hasDenseEntries} from './dense-array.mjs';
import {containsCredential} from './credentials.mjs';
import {EXECUTABLE_PROVIDER_IDS,PROVIDER_KEY_ENVS,isLocalProvider} from './providers.mjs';
import {judge,judgePlanDetails} from './judge.mjs';
import {aggregateVerdicts} from './judge-calibration.mjs';
import {sumCosts,sumEstimates} from './estimate.mjs';
import {readInputBytes} from './input-body.mjs';
import {parseStrictJson} from './strict-json.mjs';
import {isMainModule} from './main-module.mjs';

const fail=code=>Object.assign(new Error(code),{code});
const object=x=>x!==null&&typeof x==='object'&&!Array.isArray(x);
const exact=(x,keys)=>object(x)&&Object.keys(x).length===keys.length&&keys.every(k=>Object.hasOwn(x,k));
const int=(n,min,max)=>Number.isSafeInteger(n)&&n>=min&&n<=max;
const money=n=>typeof n==='number'&&Number.isFinite(n)&&n>=0&&n<=1000;
const ID=/^[a-z][a-z0-9_-]{0,39}$/;
const providers=new Set(EXECUTABLE_PROVIDER_IDS);
const disclosure='Advisory model critiques and agreement, not independent verification or a truth score. Configured provider identity does not prove backend independence. Failed requests may be billed.';

function prepareDebate(raw,env){
  const input=snapshotFields(raw,{prompt:'invalid_debate_input',candidates:'invalid_debate_input',reviewers:'invalid_debate_reviewers',approveCandidateTransfer:'candidate_transfer_approval_required',allowCloud:'debate_cloud_approval_required',maxTokens:'invalid_limits',timeoutMs:'invalid_limits',limits:'invalid_debate_limits',privacy:'invalid_privacy_policy',rubric:'invalid_judge_rubric'},'invalid_debate_input');
  if(!explicitlyTrue(input,'approveCandidateTransfer'))throw fail('candidate_transfer_approval_required');
  if(input.allowCloud!==undefined&&typeof input.allowCloud!=='boolean')throw fail('debate_cloud_approval_required');
  const reviewers=input.reviewers,l=input.limits;
  if(!Array.isArray(reviewers)||reviewers.length<2||reviewers.length>3||!hasDenseEntries(reviewers))throw fail('invalid_debate_reviewers');
  if(!exact(l,['maxCalls','maxCloudCalls','maxOutputTokens','estimatedBudgetUsd'])||!int(l.maxCalls,2,3)||!int(l.maxCloudCalls,0,3)||!int(l.maxOutputTokens,1,6144)||!money(l.estimatedBudgetUsd))throw fail('invalid_debate_limits');
  const ids=new Set(),seenProviders=new Set(),secrets=PROVIDER_KEY_ENVS.map(k=>env[k]).filter(k=>typeof k==='string'&&k.length);
  for(const r of reviewers){
    if(!object(r)||Object.keys(r).some(k=>!['id','provider','model','rate'].includes(k))||typeof r.id!=='string'||!ID.test(r.id)||!providers.has(r.provider)||typeof r.model!=='string'||ids.has(r.id)||seenProviders.has(r.provider))throw fail('invalid_debate_reviewers');
    if(containsCredential(r.id,secrets))throw fail('credential_in_input');
    ids.add(r.id);seenProviders.add(r.provider);
    const cloud=!isLocalProvider(r.provider);
    if(cloud&&(!explicitlyTrue(input,'allowCloud')||!exact(r.rate,['inputUsdPerMillion','outputUsdPerMillion'])))throw fail('debate_cloud_approval_required');
    if(!cloud&&Object.hasOwn(r,'rate'))throw fail('invalid_debate_reviewers');
  }
  const cloudCalls=reviewers.filter(r=>!isLocalProvider(r.provider)).length;
  const maxTokens=input.maxTokens??1024;
  if(!int(maxTokens,1,2048)||input.maxTokens===null)throw fail('invalid_limits');
  if(reviewers.length>l.maxCalls||cloudCalls>l.maxCloudCalls||reviewers.length*maxTokens>l.maxOutputTokens)throw fail('debate_limit_exceeded');
  const requests=reviewers.map(r=>({prompt:input.prompt,candidates:input.candidates,
    judge:{provider:r.provider,model:r.model},approveCandidateTransfer:true,
    allowCloud:!isLocalProvider(r.provider),maxTokens,
    ...(input.timeoutMs!==undefined?{timeoutMs:input.timeoutMs}:{}),
    ...(input.privacy!==undefined?{privacy:input.privacy}:{}),
    ...(input.rubric!==undefined?{rubric:input.rubric}:{}),
    ...(!isLocalProvider(r.provider)?{rate:r.rate,estimatedBudgetUsd:l.estimatedBudgetUsd}:{})}));
  // Preflight every request before any dispatch; the exact aggregate decimal
  // reservation includes all approved review calls, including unsuccessful ones.
  const detail=requests.map(r=>judgePlanDetails(r,env));
  if(detail.some(d=>d.amounts===null))throw fail('debate_missing_estimate');
  const total=sumCosts(detail.flatMap(d=>d.amounts),l.estimatedBudgetUsd);
  if(total.exceeds)throw fail('debate_budget_exceeded');
  const planned={status:'debate_planned',scope:'independent_blinded_reviews',candidateLabels:input.candidates.map(c=>c.label),
    reviewers:reviewers.map((r,i)=>({reviewerId:r.id,provider:r.provider,model:r.model,estimatedUsd:detail[i].planned.plannedEstimatedUsd})),
    reservation:{calls:reviewers.length,cloudCalls,outputTokens:reviewers.length*maxTokens,estimatedUsd:total.value},
    limits:{...l},executionOrder:'sequential',finalSynthesis:'separate_approval_required',
    disclaimer:disclosure+' No requests sent. Estimates are not invoice caps.'};
  return {requests,planned};
}
export function debatePlan(input,env=process.env){return prepareDebate(input,snapshotEnv(env)).planned;}

export async function debate(input,{env=process.env,fetcher=fetch}={}){
  const environment=snapshotEnv(env);
  const {requests,planned}=prepareDebate(input,environment);
  const reviews=[];let stop=false;
  for(let i=0;i<requests.length;i++){
    const meta=planned.reviewers[i];
    if(stop){reviews.push({...meta,status:'not_called',reason:'unexpected_review_error'});continue;}
    try{const result=await judge(requests[i],{env:environment,fetcher});reviews.push({...result,reviewerId:meta.reviewerId});}
    catch{reviews.push({...meta,status:'error',reason:'review_execution_failed',attemptedCloudCalls:null});stop=true;}
  }
  const valid=reviews.filter(r=>r.status==='advisory_verdict');
  const agreement=valid.length<2?null:aggregateVerdicts({labels:planned.candidateLabels,verdicts:valid.map(r=>({judgeId:r.reviewerId,preferredLabel:r.verdict.preferredLabel}))});
  const attempted=reviews.map(r=>r.status==='not_called'?0:r.budget?.attemptedCloudCalls??null);
  const amounts=reviews.map(r=>r.status==='not_called'?0:r.budget?.observedEstimatedUsd??null);
  return {status:valid.length===0?'no_verdict':valid.length===reviews.length?'debate_complete':'partial_debate',
    planned,coverage:{planned:reviews.length,valid:valid.length,invalidOrNotCalled:reviews.length-valid.length},
    agreement,agreementScope:'valid_advisory_verdicts_only',
    budget:{attemptedCloudCalls:attempted.some(v=>v===null)?null:attempted.reduce((a,b)=>a+b,0),
      observedEstimatedUsd:amounts.some(v=>v===null)?null:sumEstimates(amounts).value,
      disclaimer:'Observed estimated costs are not invoices; unknown is not zero.'},
    reviews,finalSynthesis:'not_run_requires_separate_approval',disclaimer:disclosure};
}

// Explicit, separate synthesis request. The caller supplies only selected review
// texts (not a trusted provenance object). A fresh approval covers the transfer;
// the final judge must not share a configured provider with those reviewers.
function prepareSynthesis(raw){
  const input=snapshotFields(raw,{prompt:'invalid_debate_input',reviews:'invalid_debate_reviews',judge:'invalid_judge_input',approveReviewTransfer:'review_transfer_approval_required',allowCloud:'judge_cloud_approval_and_budget_required',maxTokens:'invalid_limits',timeoutMs:'invalid_limits',estimatedBudgetUsd:'invalid_budget',rate:'invalid_rates',privacy:'invalid_privacy_policy',rubric:'invalid_judge_rubric'},'invalid_debate_input');
  if(!explicitlyTrue(input,'approveReviewTransfer'))throw fail('review_transfer_approval_required');
  if(input.allowCloud!==undefined&&typeof input.allowCloud!=='boolean')throw fail('judge_cloud_approval_and_budget_required');
  if(!Array.isArray(input.reviews)||input.reviews.length<2||input.reviews.length>3||!hasDenseEntries(input.reviews))throw fail('invalid_debate_reviews');
  const providersSeen=new Set();
  const candidates=input.reviews.map(r=>{
    if(!exact(r,['label','provider','model','rationale','synthesis'])||typeof r.rationale!=='string'||!r.rationale.trim()||r.rationale.length>12000||typeof r.synthesis!=='string'||!r.synthesis.trim()||r.synthesis.length>12000||providersSeen.has(r.provider))throw fail('invalid_debate_reviews');
    providersSeen.add(r.provider);
    return {label:r.label,provider:r.provider,model:r.model,text:JSON.stringify({rationale:r.rationale,synthesis:r.synthesis})};
  });
  const {reviews,approveReviewTransfer,...rest}=input;
  return {...rest,candidates,approveCandidateTransfer:true};
}
export function debateSynthesisPlan(input,env=process.env){
  const planned=judgePlanDetails(prepareSynthesis(input),snapshotEnv(env)).planned;
  return {...planned,scope:'separately_approved_debate_synthesis',labelMeaning:'reviewer_response_not_original_candidate'};
}
export async function debateSynthesis(input,{env=process.env,fetcher=fetch}={}){
  const result=await judge(prepareSynthesis(input),{env:snapshotEnv(env),fetcher});
  return {...result,scope:'separately_approved_debate_synthesis',labelMeaning:'reviewer_response_not_original_candidate'};
}

async function main(){
  try{
    const args=process.argv.slice(2);
    if(args.length!==1||!['--plan','--review','--synthesis-plan','--synthesize'].includes(args[0]))throw fail('invalid_cli_option');
    const bytes=await readInputBytes(process.stdin,128000,()=>fail('input_too_large'));
    let input;try{input=parseStrictJson(new TextDecoder('utf-8',{fatal:true}).decode(bytes),{exactNumbers:true});}catch{throw fail('invalid_json_input');}
    const out=args[0]==='--plan'?debatePlan(input):args[0]==='--review'?await debate(input):args[0]==='--synthesis-plan'?debateSynthesisPlan(input):await debateSynthesis(input);
    console.log(JSON.stringify(out,null,2));if(out.status==='no_verdict')process.exitCode=2;
  }catch(e){console.log(JSON.stringify({status:'error',error:e?.code&&/^[a-z_]+$/.test(e.code)?e.code:'debate_operation_failed'}));process.exitCode=1;}
}
if(isMainModule(import.meta.url))await main();
