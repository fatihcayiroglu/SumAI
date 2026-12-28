// Offline, reference-grounded quality audit. Consensus is never a correctness oracle.
// No model calls, network access, generated-code execution, or automatic ranking changes.
import {evaluate} from './evaluate.mjs';
import {buildProfile,wilsonInterval95} from './accuracy-profile.mjs';
import {snapshotRequest,snapshotEnv} from './request-data.mjs';
import {readInputBytes} from './input-body.mjs';
import {parseStrictJson} from './strict-json.mjs';
import {isMainModule} from './main-module.mjs';

const fail=()=>Object.assign(new Error('invalid_quality_audit'),{code:'invalid_quality_audit'});
const fraction=(n,d)=>d===0?null:n/d;

function caseAudit(detail,report,targetCount){
  const rows=new Map((report?.results??[]).map(r=>[r.targetId,r]));
  const groups=new Map();
  const complete=detail.results.filter(r=>r.status==='correct'||r.status==='incorrect');
  const incorrect=complete.filter(r=>r.status==='incorrect');
  for(const r of complete){
    // Deliberately exact trimmed equality, not semantic or numeric equivalence.
    // Do not expose answer text, digest, reference, or even token excerpts.
    const answer=rows.get(r.targetId).text.trim();
    let group=groups.get(answer);
    if(!group){group={status:r.status,targetIds:[]};groups.set(answer,group);}
    if(group.status!==r.status)throw fail(); // identical complete text shares a reference
    group.targetIds.push(r.targetId);
  }
  const agreement=[...groups.values()].filter(g=>g.targetIds.length>=2);
  const wrong=agreement.filter(g=>g.status==='incorrect');
  const enough=complete.length>=2,wrongMajority=wrong.some(g=>g.targetIds.length>complete.length/2);
  const wrongUnanimous=wrong.some(g=>g.targetIds.length===complete.length);
  const allCompleteIncorrect=enough&&incorrect.length===complete.length;
  const classification=!enough?'insufficient_complete_responses':
    wrongUnanimous?'incorrect_unanimity_among_complete':
    wrongMajority?'incorrect_majority_among_complete':
    wrong.length?'incorrect_shared_answer':
    agreement.some(g=>g.status==='correct')?'correct_shared_answer':'no_exact_agreement';
  return {caseId:detail.caseId,classification,completeResponses:complete.length,
    totalTargets:targetCount,fullCoverage:complete.length===targetCount,
    correctResponses:complete.length-incorrect.length,incorrectResponses:incorrect.length,
    agreementGroups:agreement,incorrectSharedAnswer:wrong.length>0,incorrectMajority:wrongMajority,
    incorrectUnanimity:wrongUnanimous,allCompleteIncorrect,
    selectedTargetId:detail.selectedTargetId,selectedStatus:detail.selectedStatus};
}

export function auditQuality(input,env=process.env){
  let source;
  try{source=snapshotRequest(input,'invalid_quality_audit');}catch{throw fail();}
  if(!source||typeof source!=='object'||Array.isArray(source)||
    Object.keys(source).some(k=>!['task','evaluation','minSamples'].includes(k))||
    !Object.hasOwn(source,'task')||!Object.hasOwn(source,'evaluation'))throw fail();
  const minSamples=Object.hasOwn(source,'minSamples')?source.minSamples:10;
  if(!Number.isSafeInteger(minSamples)||minSamples<10||minSamples>200)throw fail();
  // Reuse the exact RC89 profile validator (including duplicate prompt and custom
  // provider identity refusals), and the exact evaluation outcome classifier.
  // Both use the same private immutable-in-practice snapshot, not caller getters.
  const environment=snapshotEnv(env);
  let profile,e;
  try{
    profile=buildProfile({task:source.task,evaluation:source.evaluation},environment);
    e=evaluate(source.evaluation,environment);
  }catch{throw fail();}
  const reports=new Map(source.evaluation.runs.map(r=>[r.caseId,r.report]));
  const cases=e.details.map(d=>caseAudit(d,reports.get(d.caseId),e.models.length));
  const comparable=cases.filter(c=>c.completeResponses>=2);
  const count=fn=>cases.filter(fn).length;
  const shared=count(c=>c.incorrectSharedAnswer),majority=count(c=>c.incorrectMajority);
  const unanimous=count(c=>c.incorrectUnanimity);
  return {status:'quality_audited',task:profile.task,caseCount:e.caseCount,minSamples,
    models:e.models.map(m=>{
      const attempted=m.correct+m.incorrect+m.incomplete+m.error,complete=m.correct+m.incorrect;
      return {...m,completeRate:fraction(complete,e.caseCount),attempted,
        observedAccuracyInterval95:wilsonInterval95(m.correct,e.caseCount),
        evidence:e.caseCount>=minSamples&&attempted>=minSamples?'meets_sample_minimum':'insufficient_samples'};
    }),
    consensus:{comparableCases:comparable.length,insufficientCompleteCases:cases.length-comparable.length,
      fullCoverageCases:count(c=>c.fullCoverage),incorrectSharedAnswerCases:shared,
      incorrectMajorityCases:majority,incorrectUnanimityCases:unanimous,
      fullCoverageIncorrectUnanimityCases:count(c=>c.fullCoverage&&c.incorrectUnanimity),
      allCompleteIncorrectCases:count(c=>c.allCompleteIncorrect),
      incorrectSharedRateAmongComparable:fraction(shared,comparable.length),
      incorrectMajorityRateAmongComparable:fraction(majority,comparable.length),
      incorrectUnanimityRateAmongComparable:fraction(unanimous,comparable.length)},
    selection:e.selection,cases,accuracyProfile:profile,
    scope:'caller_supplied_exact_text_and_numeric_references_only',
    disclaimer:'Exactly matching trimmed text is not semantic agreement. Incorrectness means mismatch with the supplied reference, not proof of hallucination. Partial coverage is not full consensus. Reports, labels, and references are unauthenticated. Wilson intervals are descriptive; representative independent sampling is not established. No general truth score or automatic routing change. No prompts or answer text are returned.'};
}

if(isMainModule(import.meta.url)){
  try{
    if(process.argv.length!==2)throw fail();
    const bytes=await readInputBytes(process.stdin,16_000_000,()=>fail());
    const input=parseStrictJson(new TextDecoder('utf-8',{fatal:true}).decode(bytes),{exactNumbers:true});
    console.log(JSON.stringify(auditQuality(input),null,2));
  }catch{
    console.log(JSON.stringify({status:'error',error:'invalid_quality_audit'}));process.exitCode=1;
  }
}
