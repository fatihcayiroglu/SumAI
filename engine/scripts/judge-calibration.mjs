// Offline judge calibration and disagreement reporting (RC87). No network, no model calls,
// no code execution. Inputs are advisory verdicts already produced by separate, explicitly
// approved judge calls on the same blinded review packet (labels R1..R6, identities hidden),
// plus, for calibration, operator-supplied correctness labels for each case.
//
// Agreement between judges is reported as agreement, never as truth. Calibration measures how
// often a judge's pick matched the operator's reference on labeled cases; it says nothing about
// unlabeled tasks and is only as good as those references.
import {snapshotRequest} from './request-data.mjs';
import {hasDenseEntries} from './dense-array.mjs';
import {readInputBytes} from './input-body.mjs';
import {parseStrictJson} from './strict-json.mjs';
import {isMainModule} from './main-module.mjs';
const fail=()=>Object.assign(new Error('invalid_calibration_input'),{code:'invalid_calibration_input'});
const object=x=>x!==null&&typeof x==='object'&&!Array.isArray(x);
const exact=(x,keys)=>object(x)&&Object.keys(x).length===keys.length&&keys.every(k=>Object.hasOwn(x,k));
const LABEL=/^R[1-6]$/,ID=/^[a-z][a-z0-9_-]{0,39}$/;
const ratio=(a,b)=>b===0?null:Math.round(a/b*1000)/1000;
function verdictList(verdicts,labels){
  if(!Array.isArray(verdicts)||verdicts.length<1||verdicts.length>9||!hasDenseEntries(verdicts))throw fail();
  const ids=new Set();
  return verdicts.map(v=>{
    if(!exact(v,['judgeId','preferredLabel'])||typeof v.judgeId!=='string'||!ID.test(v.judgeId)||ids.has(v.judgeId))throw fail();
    if(v.preferredLabel!==null&&(typeof v.preferredLabel!=='string'||!labels.includes(v.preferredLabel)))throw fail();
    ids.add(v.judgeId);return {judgeId:v.judgeId,preferredLabel:v.preferredLabel};
  });
}
function labelList(labels){
  if(!Array.isArray(labels)||labels.length<2||labels.length>6||!hasDenseEntries(labels)||labels.some(l=>typeof l!=='string'||!LABEL.test(l))||new Set(labels).size!==labels.length)throw fail();
  return [...labels];
}
// Disagreement report for one blinded packet judged by several independent judges.
export function aggregateVerdicts(input){
  let x;try{x=snapshotRequest(input,'invalid_calibration_input');}catch{throw fail();}
  if(!exact(x,['labels','verdicts']))throw fail();
  const labels=labelList(x.labels),verdicts=verdictList(x.verdicts,labels);
  const votes=Object.fromEntries(labels.map(l=>[l,0]));let abstentions=0;
  for(const v of verdicts){if(v.preferredLabel===null)abstentions++;else votes[v.preferredLabel]++;}
  const picks=verdicts.length-abstentions,best=Math.max(...Object.values(votes));
  const leaders=labels.filter(l=>votes[l]===best&&best>0);
  let agreeing=0,pairs=0;
  for(let i=0;i<verdicts.length;i++)for(let j=i+1;j<verdicts.length;j++){pairs++;if(verdicts[i].preferredLabel===verdicts[j].preferredLabel)agreeing++;}
  const status=picks===0?'all_abstained':leaders.length>1?'split':best===verdicts.length?'unanimous':best*2>verdicts.length?'majority':'plurality';
  return {status,votes,abstentions,judges:verdicts.length,leadingLabels:leaders,pairwiseAgreement:ratio(agreeing,pairs),dissent:verdicts.filter(v=>leaders.length!==1||v.preferredLabel!==leaders[0]).map(v=>({judgeId:v.judgeId,preferredLabel:v.preferredLabel})),
    disclaimer:'Agreement among advisory judges is not evidence of truth; judges may share training data, providers or failure modes. Review candidate texts before the identity map.'};
}
// Calibration of each judge against operator-labeled cases.
export function calibrateJudges(input){
  let x;try{x=snapshotRequest(input,'invalid_calibration_input');}catch{throw fail();}
  if(!exact(x,['cases'])||!Array.isArray(x.cases)||x.cases.length<1||x.cases.length>500||!hasDenseEntries(x.cases))throw fail();
  const caseIds=new Set(),stats=new Map(),cases=[];
  for(const c of x.cases){
    if(!exact(c,['caseId','labels','acceptableLabels','verdicts'])||typeof c.caseId!=='string'||!ID.test(c.caseId)||caseIds.has(c.caseId))throw fail();
    caseIds.add(c.caseId);
    const labels=labelList(c.labels);
    if(!Array.isArray(c.acceptableLabels)||c.acceptableLabels.length>labels.length||!hasDenseEntries(c.acceptableLabels)||c.acceptableLabels.some(l=>!labels.includes(l))||new Set(c.acceptableLabels).size!==c.acceptableLabels.length)throw fail();
    const verdicts=verdictList(c.verdicts,labels);
    for(const v of verdicts){
      const s=stats.get(v.judgeId)??{judgeId:v.judgeId,cases:0,picks:0,correctPicks:0,abstentions:0,correctAbstentions:0};
      s.cases++;
      const noneAcceptable=c.acceptableLabels.length===0;
      if(v.preferredLabel===null){s.abstentions++;if(noneAcceptable)s.correctAbstentions++;}
      else{s.picks++;if(c.acceptableLabels.includes(v.preferredLabel))s.correctPicks++;}
      stats.set(v.judgeId,s);
    }
    cases.push({caseId:c.caseId,agreement:aggregateVerdicts({labels,verdicts}).status});
  }
  const judges=[...stats.values()].map(s=>({...s,coverage:ratio(s.picks,s.cases),pickAccuracy:ratio(s.correctPicks,s.picks),overallAccuracy:ratio(s.correctPicks+s.correctAbstentions,s.cases),sampleSize:s.cases<20?'small_sample':'adequate_sample'}));
  return {status:'calibration_complete',judges,cases,disclaimer:'Calibration against operator-supplied acceptable labels on these cases only. Small samples are noisy. Not a guarantee of future judge accuracy.'};
}
async function main(){
  try{
    const args=process.argv.slice(2);if(args.length!==1||!['--aggregate','--calibrate'].includes(args[0]))throw fail();
    const bytes=await readInputBytes(process.stdin,4000000,()=>fail());
    let input;try{input=parseStrictJson(new TextDecoder('utf-8',{fatal:true}).decode(bytes));}catch{throw fail();}
    console.log(JSON.stringify(args[0]==='--aggregate'?aggregateVerdicts(input):calibrateJudges(input),null,2));
  }catch{console.log(JSON.stringify({status:'error',error:'invalid_calibration_input'}));process.exitCode=1;}
}
if(isMainModule(import.meta.url))await main();
