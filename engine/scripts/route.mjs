import {snapshotFields} from './request-data.mjs';
import {hasDenseEntries} from './dense-array.mjs';
import {compareCosts} from './estimate.mjs';
import {performanceOrder} from './policy.mjs';
import {performanceWindow} from './performance-monitor.mjs';
import {accuracyOrder,accuracyEvidence,wilsonInterval95,DIFFICULTIES,freshEvidence} from './accuracy-profile.mjs';
import {PROVIDERS as PROVIDER_CATALOG,selectCapableTargets} from './providers.mjs';
// User-configured capabilities, not inferred model intelligence or benchmarks.
const fail=(code='invalid_routing')=>Object.assign(new Error(code),{code});
const TASKS=['general','code','math','writing','analysis'];
const POLICIES=['given-order','local-first','lowest-estimate','task-fit','observed-performance','recent-performance','observed-accuracy','accuracy-cost','difficulty-adaptive','adaptive-cascade','qualified-cost'];
// RC87: optional session stickiness. A caller that continues a conversation can name the
// target it used last; if that target is still configured and eligible it is moved to the
// front, so fallback keeps the same provider (and any provider-side prompt cache) instead of
// switching. It never adds a target, never bypasses capability or privacy filtering and never
// changes which targets a parallel race calls.
function sticky(ordered,session){
  if(session===undefined)return {ordered,session:null};
  if(!session||typeof session!=='object'||Array.isArray(session)||Object.keys(session).some(k=>!['previousTargetId'].includes(k))||typeof session.previousTargetId!=='string'||!/^[a-z][a-z0-9_-]{0,39}$/.test(session.previousTargetId))throw fail();
  const i=ordered.findIndex(p=>p.targetId===session.previousTargetId);
  if(i<0)return {ordered,session:{previousTargetId:session.previousTargetId,kept:false,reason:'previous_target_unavailable',cacheContinuity:'switched'}};
  return {ordered:[ordered[i],...ordered.slice(0,i),...ordered.slice(i+1)],session:{previousTargetId:session.previousTargetId,kept:true,reason:i===0?'already_first':'promoted_previous_target',cacheContinuity:'same_target_first'}};
}
export function route(configs, costs, routing, context={}){
  if(routing===undefined)return {ordered:configs,policy:'given-order',task:null};
  routing=snapshotFields(routing,{policy:"invalid_routing",task:"invalid_routing",capabilities:"invalid_routing",history:"invalid_routing",minSamples:"invalid_routing",accuracyProfile:"invalid_routing",requirements:"invalid_routing",session:"invalid_routing",minAccuracyPercent:"invalid_routing",difficulty:"invalid_routing",difficultyProfiles:"invalid_routing",cascade:"invalid_routing",evidenceTimeline:"invalid_routing",maxEvidenceAgeDays:"invalid_routing",evidenceAsOf:"invalid_routing",performanceEvidence:"invalid_routing",performancePolicy:"invalid_routing",qualification:"invalid_routing"},"invalid_routing");
  const {session,...rest}=routing;
  // Do not let cache continuity override an explicitly selected accuracy/cost policy.
  if(['accuracy-cost','difficulty-adaptive','adaptive-cascade','recent-performance','qualified-cost'].includes(rest.policy)&&session!==undefined)throw fail();
  const out=policyRoute(configs,costs,rest,context);
  if(session===undefined)return out;
  const s=sticky(out.ordered,session);
  return {...out,ordered:s.ordered,session:s.session};
}
function policyRoute(configs,costs,routing,context){
  const {policy='given-order',task,capabilities={},history,minSamples,accuracyProfile,requirements,minAccuracyPercent,difficulty,difficultyProfiles,cascade,evidenceTimeline,maxEvidenceAgeDays,evidenceAsOf,performanceEvidence,performancePolicy,qualification}=routing;
  if(!POLICIES.includes(policy)|| (task!==undefined&&!TASKS.includes(task))||!capabilities||typeof capabilities!=='object'||Array.isArray(capabilities))throw fail();
  if(policy==='task-fit'&&task===undefined)throw fail();
  if((performanceEvidence!==undefined||performancePolicy!==undefined)&&!['recent-performance','qualified-cost'].includes(policy))throw fail();
  if((evidenceTimeline!==undefined||maxEvidenceAgeDays!==undefined||evidenceAsOf!==undefined)&&!['adaptive-cascade','difficulty-adaptive','qualified-cost'].includes(policy))throw fail();
  if((evidenceTimeline!==undefined||maxEvidenceAgeDays!==undefined||evidenceAsOf!==undefined)&&(difficultyProfiles!==undefined||evidenceTimeline===undefined||maxEvidenceAgeDays===undefined))throw fail();
  for(const [id,tasks] of Object.entries(capabilities))if(!configs.some(p=>p.targetId===id)||!Array.isArray(tasks)||tasks.length>5||!hasDenseEntries(tasks)||tasks.some(t=>!TASKS.includes(t))||new Set(tasks).size!==tasks.length)throw fail();
  // Optional provider capability requirements filter targets before any policy runs.
  // Unknown capabilities and missing declarations are treated as unsupported.
  let pool=configs;
  if(requirements!==undefined){
    let selected;
    try{selected=selectCapableTargets(configs.map(c=>({id:c.targetId,provider:c.id})),requirements);}catch{throw fail();}
    if(selected.eligible.length===0)throw fail('no_capable_provider');
    const allowed=new Set(selected.eligible.map(t=>t.id));
    pool=configs.filter(c=>allowed.has(c.targetId));
  }
  if(qualification!==undefined&&policy!=='qualified-cost')throw fail();
  if(policy==='qualified-cost'){
    if(history!==undefined||accuracyProfile!==undefined||difficultyProfiles!==undefined||cascade!==undefined||Object.keys(capabilities).length!==0||
      task===undefined||!DIFFICULTIES.includes(difficulty)||!Number.isSafeInteger(minAccuracyPercent)||minAccuracyPercent<1||minAccuracyPercent>100||
      evidenceTimeline===undefined||evidenceAsOf===undefined||maxEvidenceAgeDays===undefined||performanceEvidence===undefined||performancePolicy===undefined)throw fail();
    if(context.mode!=='fallback'||context.retry||!qualification||typeof qualification!=='object'||Array.isArray(qualification)||Object.keys(qualification).length!==2||
      !Number.isSafeInteger(qualification.maxP95LatencyMs)||qualification.maxP95LatencyMs<1||qualification.maxP95LatencyMs>3600000||
      !Number.isSafeInteger(qualification.maxTargets)||qualification.maxTargets<1||qualification.maxTargets>6)throw fail('invalid_qualification');
    return {...qualifiedCostRoute(configs,pool,costs,routing,context),policy,task};
  }
  if(policy==='adaptive-cascade'){
    if(history!==undefined||accuracyProfile!==undefined||Object.keys(capabilities).length!==0||task===undefined||!Number.isSafeInteger(minAccuracyPercent)||minAccuracyPercent<1||minAccuracyPercent>100||!(DIFFICULTIES.includes(difficulty)||difficulty==='auto'))throw fail();
    if(context.mode!=='fallback'||context.retry||!cascade||typeof cascade!=='object'||Array.isArray(cascade)||Object.keys(cascade).length!==2||!['reference','qualified'].includes(cascade.acceptance)||!Number.isSafeInteger(cascade.maxTargets)||cascade.maxTargets<1||cascade.maxTargets>6)throw fail('invalid_cascade');
    if(cascade.acceptance==='reference'&&!['number','exact-text'].includes(context.check?.kind))throw fail('cascade_reference_required');
    const classification=difficulty==='auto'?classifyDifficulty(context.prompt,task):{difficulty,source:'caller_selected'};
    return {...timedDifficultyRoute(configs,pool,costs,routing,classification.difficulty,context,{cascade,classification}),policy,task};
  }
  if(cascade!==undefined)throw fail();
  if(policy==='difficulty-adaptive'){
    if(history!==undefined||accuracyProfile!==undefined||Object.keys(capabilities).length!==0||task===undefined||!Number.isSafeInteger(minAccuracyPercent)||minAccuracyPercent<1||minAccuracyPercent>100||!DIFFICULTIES.includes(difficulty))throw fail();
    return {...timedDifficultyRoute(configs,pool,costs,routing,difficulty,context),policy,task};
  }
  if(difficulty!==undefined||difficultyProfiles!==undefined)throw fail();
  if(policy==='accuracy-cost'){
    if(history!==undefined||Object.keys(capabilities).length!==0||task===undefined||!Number.isSafeInteger(minAccuracyPercent)||minAccuracyPercent<1||minAccuracyPercent>100)throw fail();
    return {...accuracyCostRoute(configs,pool,costs,accuracyProfile,task,minSamples,minAccuracyPercent),policy,task};
  }
  if(minAccuracyPercent!==undefined)throw fail();
  if(policy==='observed-accuracy'){
    if(history!==undefined||Object.keys(capabilities).length!==0||task===undefined)throw fail();
    return {ordered:accuracyOrder(pool,accuracyProfile,task,minSamples),policy,task};
  }
  if(accuracyProfile!==undefined)throw fail();
  if(policy==='recent-performance'){
    if(task===undefined||history!==undefined||minSamples!==undefined||Object.keys(capabilities).length!==0||performanceEvidence===undefined||performancePolicy===undefined)throw fail();
    const monitor=performanceWindow({
      targets:configs.map(p=>({id:p.targetId,provider:p.id,model:p.model})),task,evidence:performanceEvidence,policy:performancePolicy
    },{}, {now:()=>context.nowMs,knownKeys:context.knownKeys??[]});
    const byId=new Map(pool.map(p=>[p.targetId,p]));
    const ordered=monitor.orderedTargetIds.filter(id=>byId.has(id)).map(id=>byId.get(id));
    return {ordered,policy,task,decision:{...monitor,orderedTargetIds:ordered.map(p=>p.targetId),targets:monitor.targets.filter(r=>byId.has(r.targetId)),
      recentHistory:monitor.recentHistory.filter(h=>ordered.some(p=>p.id===h.provider&&p.model===h.model))}};
  }
  if(policy==='observed-performance'){
    if(Object.keys(capabilities).length!==0)throw fail();
    return {ordered:performanceOrder(pool,history,minSamples),policy,task:task??null};
  }
  if(history!==undefined||minSamples!==undefined)throw fail();
  if(policy==='lowest-estimate'){
    const prices=new Map(configs.map((p,i)=>[p.targetId,costs[i]]));
    return {ordered:pool.slice().sort((a,b)=>compareCosts(prices.get(a.targetId),prices.get(b.targetId))),policy,task:task??null};
  }
  const local=p=>Object.hasOwn(PROVIDER_CATALOG,p.id)&&PROVIDER_CATALOG[p.id].mode==='local';
  const score=p=>policy==='local-first'?(local(p)?0:1):policy==='task-fit'?(Object.hasOwn(capabilities,p.targetId)&&capabilities[p.targetId].includes(task)?0:1):0;
  return {ordered:pool.slice().sort((a,b)=>{const x=score(a),y=score(b);return x===y?0:x<y?-1:1}),policy,task:task??null};
}

function timedDifficultyRoute(configs,pool,costs,routing,difficulty,context,adaptive){
  const {difficultyProfiles,evidenceTimeline,maxEvidenceAgeDays,evidenceAsOf,task,minSamples,minAccuracyPercent}=routing;
  const fresh=evidenceTimeline===undefined?null:freshEvidence(configs,evidenceTimeline,task,difficulty,maxEvidenceAgeDays,context.nowMs,minSamples,evidenceAsOf);
  const profiles=fresh?{[difficulty]:fresh.profile}:difficultyProfiles;
  const result=difficultyRoute(configs,pool,costs,profiles,difficulty,task,minSamples,minAccuracyPercent,adaptive);
  if(fresh){
    // Report only the selected/capability-admitted target IDs, no evaluation texts.
    const ids=new Set(pool.map(p=>p.targetId));
    result.decision={...result.decision,evidence:'caller_supplied_fresh_difficulty_labeled_cases',freshness:{...fresh.freshness,trend:fresh.freshness.trend.filter(t=>ids.has(t.targetId))}};
  }
  return result;
}

// Local, deliberately limited shape heuristic. No model, language detection, model
// response, or claimed confidence score; arbitrary short prose never becomes simple.
// No raw prompt, excerpts or counts of private text are emitted in the plan.
export function classifyDifficulty(prompt,task){
  if(typeof prompt!=='string'||!prompt.trim()||prompt.length>24000||!TASKS.includes(task))throw fail();
  const text=prompt.trim(),lines=text.split(/\r\n|\r|\n/u);
  const signals=[];
  if(task==='code'||task==='analysis')signals.push('technical_task');
  if(text.length>1500)signals.push('long_input');
  if(lines.length>=12)signals.push('many_lines');
  if(text.includes('```')||text.includes('~~~'))signals.push('code_fence');
  if(signals.length)return {difficulty:'complex',source:'local_shape_heuristic_v1',signals};
  // Only a narrow, single arithmetic expression with small unsigned operands.
  // Not evaluated here; its result must be verified separately when requested.
  if(task==='math'&&/^\d{1,3}\s*[+*\-]\s*\d{1,3}\s*[=?]?$/u.test(text)&&lines.length===1&&text.length<=24)
    return {difficulty:'simple',source:'local_shape_heuristic_v1',signals:['short_arithmetic_shape']};
  return {difficulty:'standard',source:'local_shape_heuristic_v1',signals:['unclassified_shape']};
}

// Use only the caller's selected difficulty stratum. Never infer difficulty from
// prompt length, merge buckets, or extrapolate from easier tasks. Validate every
// supplied profile, including currently unused buckets, before selecting.
function difficultyRoute(configs,pool,costs,profiles,difficulty,task,minSamples=10,minAccuracyPercent,adaptive){
  if(!profiles||typeof profiles!=='object'||Array.isArray(profiles)||!Object.hasOwn(profiles,difficulty)||Object.keys(profiles).some(k=>!DIFFICULTIES.includes(k)))throw fail();
  const evidence=new Map(Object.entries(profiles).map(([tier,profile])=>[tier,accuracyEvidence(configs,profile,task,minSamples)])).get(difficulty);
  const prices=new Map(configs.map((p,i)=>[p.targetId,costs[i]]));
  const rows=pool.map(p=>{
    const m=evidence.get(p),sampled=Boolean(evidence.eligible(p));
    const interval=m?wilsonInterval95(m.correct,evidence.caseCount):null;
    const meets=sampled&&interval.lower>=minAccuracyPercent/100;
    return {p,correct:m?.correct??null,attempted:m?m.correct+m.incorrect+m.incomplete+m.error:0,
      interval,tier:meets?0:sampled?1:2,price:prices.get(p.targetId)};
  });
  // Eligible cheapest-first only when the conservative bound meets the threshold.
  // Otherwise prefer the stronger bound, then price. Unsampled targets stay last.
  rows.sort((a,b)=>a.tier-b.tier||(a.tier===0?
    compareCosts(a.price,b.price)||b.interval.lower-a.interval.lower:
    a.tier===1?b.interval.lower-a.interval.lower||compareCosts(a.price,b.price):0));
  if(adaptive){
    const {cascade,classification}=adaptive;
    if(cascade.acceptance==='reference'){
      // Budget-first probe among measured targets (unknown prices last). The
      // remaining approved targets are ordered by strongest measured bound.
      // Unsampled targets are never described as stronger, but may match a reference.
      const measured=r=>r.tier!==2;
      const strength=(a,b)=>Number(measured(b))-Number(measured(a))||(measured(a)&&measured(b)?b.interval.lower-a.interval.lower:0)||compareCosts(a.price,b.price);
      const probe=rows.slice().sort((a,b)=>Number(measured(b))-Number(measured(a))||compareCosts(a.price,b.price)||strength(a,b))[0];
      const remaining=rows.filter(r=>r!==probe).sort(strength);
      rows.splice(0,rows.length,probe,...remaining);
    }
    const admissible=rows.filter(r=>cascade.acceptance==='reference'||r.tier===0);
    if(admissible.length===0)throw fail('no_qualified_provider');
    const allowed=admissible.slice(0,cascade.maxTargets).map(r=>r.p.targetId);
    return {ordered:rows.map(r=>r.p),cascadeAllowed:allowed,decision:{
      evidence:'caller_supplied_difficulty_labeled_cases',difficulty,difficultySource:classification.source,
      ...(classification.signals?{difficultySignals:classification.signals}:{}),
      thresholdBasis:'descriptive_wilson_lower_95',caseCount:evidence.caseCount,minSamples,minAccuracyPercent,
      thresholdMet:rows.some(r=>r.tier===0),cascade:{acceptance:cascade.acceptance,maxTargets:cascade.maxTargets,
        permittedTargetIds:allowed,maxProviderCalls:allowed.length,fullApprovedPoolReserved:true,
        stopCondition:cascade.acceptance==='reference'?'complete_reference_match':'complete_qualified_target_and_requested_check'},
      targets:rows.map(r=>({targetId:r.p.targetId,correct:r.correct,attempted:r.attempted,observedAccuracyInterval95:r.interval,
        status:['meets_threshold','below_threshold','insufficient_evidence'][r.tier],priceKnown:r.price!==null,
        permitted:allowed.includes(r.p.targetId)})),
      disclaimer:'Difficulty heuristic, caller labels and descriptive bounds are not calibrated predictions. Only a supplied reference match or a complete evidence-qualified response satisfying any requested check stops the bounded cascade. No general truth guarantee.'
    }};
  }
  return {ordered:rows.map(r=>r.p),decision:{
    evidence:'caller_supplied_difficulty_labeled_cases',difficulty,difficultySource:'caller_selected',
    thresholdBasis:'descriptive_wilson_lower_95',caseCount:evidence.caseCount,minSamples,minAccuracyPercent,
    thresholdMet:rows.some(r=>r.tier===0),
    targets:rows.map(r=>({targetId:r.p.targetId,correct:r.correct,attempted:r.attempted,observedAccuracyInterval95:r.interval,
      status:['meets_threshold','below_threshold','insufficient_evidence'][r.tier],priceKnown:r.price!==null})),
    disclaimer:'Difficulty and labels are caller supplied, not authenticated. Wilson bounds are descriptive, not future accuracy guarantees. Threshold is a routing preference; fallback may use other approved targets.'
  }};
}


// Caller-supplied labeled evidence, never a claim of future accuracy.
// Eligibility uses the entire comparable case denominator, including missing
// and failed cases. Validate against all approved models first, even when a
// provider capability requirement then excludes some from the routing pool.
function accuracyCostRoute(configs,pool,costs,profile,task,minSamples=10,minAccuracyPercent){
  const evidence=accuracyEvidence(configs,profile,task,minSamples);
  const prices=new Map(configs.map((p,i)=>[p.targetId,costs[i]]));
  const rows=pool.map(p=>{
    const m=evidence.get(p), sampled=Boolean(evidence.eligible(p));
    const meets=sampled&&m.correct*100>=minAccuracyPercent*evidence.caseCount;
    return {p,correct:m?.correct??null,attempted:m?m.correct+m.incorrect+m.incomplete+m.error:0,
      tier:meets?0:sampled?1:2,price:prices.get(p.targetId)};
  });
  // Qualifying models: cheapest known estimate, then accuracy; below-threshold
  // models: best observed accuracy, then price. Unmeasured models keep their
  // original relative order. The threshold is a preference, not an admission
  // rule; fallback may still use the remaining explicitly approved models.
  rows.sort((a,b)=>a.tier-b.tier||(a.tier===0?
    compareCosts(a.price,b.price)||b.correct-a.correct:
    a.tier===1?b.correct-a.correct||compareCosts(a.price,b.price):0));
  return {ordered:rows.map(r=>r.p),decision:{
    evidence:'caller_supplied_labeled_cases',caseCount:evidence.caseCount,minSamples,minAccuracyPercent,
    thresholdMet:rows.some(r=>r.tier===0),
    targets:rows.map(r=>({targetId:r.p.targetId,correct:r.correct,attempted:r.attempted,
      status:['meets_threshold','below_threshold','insufficient_evidence'][r.tier],
      priceKnown:r.price!==null})),
    disclaimer:'Observed labeled accuracy is not a guarantee. Threshold is a routing preference; fallback may use other approved targets.'
  }};
}

// Strict admission based on independently supplied accuracy and operational
// windows. Neither a cheap estimate nor an absent alarm is proof of quality.
// The shared cascade dispatcher enforces this allowlist, not just its ordering.
function qualifiedCostRoute(configs,pool,costs,routing,context){
  const {task,difficulty,minSamples=10,minAccuracyPercent,evidenceTimeline,maxEvidenceAgeDays,evidenceAsOf,performanceEvidence,performancePolicy,qualification}=routing;
  const fresh=freshEvidence(configs,evidenceTimeline,task,difficulty,maxEvidenceAgeDays,context.nowMs,minSamples,evidenceAsOf);
  const accuracy=accuracyEvidence(configs,fresh.profile,task,minSamples);
  const monitor=performanceWindow({
    targets:configs.map(p=>({id:p.targetId,provider:p.id,model:p.model})),task,evidence:performanceEvidence,policy:performancePolicy
  },{}, {now:()=>context.nowMs,knownKeys:context.knownKeys??[]});
  const prices=new Map(configs.map((p,i)=>[p.targetId,costs[i]]));
  const operational=new Map(monitor.targets.map(t=>[t.targetId,t]));
  const rows=pool.map(p=>{
    const measured=accuracy.get(p),interval=measured?wilsonInterval95(measured.correct,accuracy.caseCount):null;
    const perf=operational.get(p.targetId),price=prices.get(p.targetId),reasons=[];
    if(!accuracy.eligible(p))reasons.push('insufficient_accuracy');
    else if(interval.lower<minAccuracyPercent/100)reasons.push('accuracy_below_threshold');
    if(!perf.recent.sufficient)reasons.push('insufficient_recent');
    else if(perf.recent.completionInterval95.lower<performancePolicy.preferredCompletionPercent/100)reasons.push('completion_below_threshold');
    if(!perf.baseline.sufficient)reasons.push('insufficient_baseline');
    if(!perf.latencyComparisonAvailable)reasons.push('latency_comparison_unavailable');
    if(perf.recent.p95LatencyMs!==null&&perf.recent.p95LatencyMs>qualification.maxP95LatencyMs)reasons.push('latency_above_limit');
    if(perf.completionDropDetected)reasons.push('completion_drop');
    if(perf.latencyIncreaseDetected)reasons.push('latency_increase');
    if(price===null)reasons.push('unknown_price');
    return {p,price,interval,perf,reasons,qualified:reasons.length===0,correct:measured?.correct??null};
  });
  // Only qualified rows enter the price ranking; ties are deterministic and
  // preserve the caller's order when all metrics tie.
  rows.sort((a,b)=>Number(b.qualified)-Number(a.qualified)||(a.qualified&&b.qualified?
    compareCosts(a.price,b.price)||b.interval.lower-a.interval.lower||
    b.perf.recent.completionInterval95.lower-a.perf.recent.completionInterval95.lower||
    a.perf.recent.p95LatencyMs-b.perf.recent.p95LatencyMs:0));
  const allowed=rows.filter(r=>r.qualified).slice(0,qualification.maxTargets).map(r=>r.p.targetId);
  if(!allowed.length)throw fail('no_qualified_provider');
  const ids=new Set(pool.map(p=>p.targetId));
  return {ordered:rows.map(r=>r.p),cascadeAllowed:allowed,decision:{
    evidence:'caller_supplied_fresh_accuracy_and_operational_windows',difficulty,difficultySource:'caller_selected',
    thresholdBasis:'descriptive_wilson_lower_95',caseCount:accuracy.caseCount,minSamples,minAccuracyPercent,
    freshness:{...fresh.freshness,trend:fresh.freshness.trend.filter(t=>ids.has(t.targetId))},
    performance:{asOf:monitor.asOf,windows:monitor.windows,policy:monitor.policy},
    qualification:{...qualification,permittedTargetIds:allowed,maxProviderCalls:allowed.length,fullApprovedPoolReserved:true,
      stopCondition:'complete_qualified_target_and_requested_check'},
    targets:rows.map(r=>({targetId:r.p.targetId,correct:r.correct,observedAccuracyInterval95:r.interval,
      recent:r.perf.recent,baseline:r.perf.baseline,completionDropDetected:r.perf.completionDropDetected,
      latencyIncreaseDetected:r.perf.latencyIncreaseDetected,priceKnown:r.price!==null,qualified:r.qualified,
      permitted:allowed.includes(r.p.targetId),reasons:r.reasons})),
    disclaimer:'Caller dates, cases, labels, prices and operational observations are unauthenticated. Descriptive bounds, sampled p95 and absence of detected deterioration do not guarantee future correctness, performance or billed cost. Completion is not accuracy. Only explicitly qualified approved targets may be called.'
  }};
}
