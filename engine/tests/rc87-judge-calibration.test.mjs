// RC87: structured judge rubrics, disagreement reports and offline calibration.
import test from 'node:test';
import assert from 'node:assert/strict';
import {spawnSync} from 'node:child_process';
import {fileURLToPath} from 'node:url';
import {judge,judgePlan} from '../scripts/judge.mjs';
import {aggregateVerdicts,calibrateJudges} from '../scripts/judge-calibration.mjs';
const script=fileURLToPath(new URL('../scripts/judge-calibration.mjs',import.meta.url));
const review={prompt:'Question',candidates:[{label:'R1',text:'One',provider:'openai',model:'a'},{label:'R2',text:'Two',provider:'groq',model:'b'}],judge:{provider:'ollama',model:'judge-local'},approveCandidateTransfer:true};
const rubric={criteria:[{id:'correctness',description:'Factually supported answer',weight:3},{id:'clarity',description:'Clear and direct',weight:1}]};
const verdict=v=>async()=>Response.json({message:{content:JSON.stringify(v)},done:true,done_reason:'stop'});
test('a rubric verdict reports weighted totals and whether the preference matches them',async()=>{
  let sent='';
  const r=await judge({...review,rubric},{env:{},fetcher:async(url,o)=>{sent=JSON.parse(o.body).messages[0].content;return verdict({preferredLabel:'R2',rationale:'r',synthesis:'s',scores:{R1:{correctness:9,clarity:2},R2:{correctness:4,clarity:10}}})();}});
  assert.match(sent,/correctness/);assert.ok(!sent.includes('openai')&&!sent.includes('groq'),'judge prompt stays blinded');
  assert.equal(r.status,'advisory_verdict');assert.deepEqual(r.rubric.weightedTotals,{R1:29,R2:22});assert.deepEqual(r.rubric.topLabels,['R1']);
  assert.equal(r.rubric.preferenceConsistency,'inconsistent');assert.equal(r.rubric.maxWeightedTotal,40);
  const tie=await judge({...review,rubric},{env:{},fetcher:verdict({preferredLabel:'R1',rationale:'r',synthesis:'s',scores:{R1:{correctness:5,clarity:5},R2:{correctness:5,clarity:5}}})});
  assert.equal(tie.rubric.preferenceConsistency,'tied_top_score');
  const abstain=await judge({...review,rubric},{env:{},fetcher:verdict({preferredLabel:null,rationale:'r',synthesis:'s',scores:{R1:{correctness:5,clarity:5},R2:{correctness:6,clarity:5}}})});
  assert.equal(abstain.rubric.preferenceConsistency,'abstained');
});
test('malformed rubric scores yield no verdict',async()=>{
  for(const scores of [undefined,{R1:{correctness:9,clarity:2}},{R1:{correctness:11,clarity:2},R2:{correctness:1,clarity:1}},{R1:{correctness:1.5,clarity:2},R2:{correctness:1,clarity:1}},{R1:{correctness:1,clarity:2,extra:1},R2:{correctness:1,clarity:1}},{R1:{correctness:1,clarity:2},R3:{correctness:1,clarity:1}}]){
    const r=await judge({...review,rubric},{env:{},fetcher:verdict({preferredLabel:'R1',rationale:'r',synthesis:'s',...(scores?{scores}:{})})});
    assert.deepEqual([r.status,r.reason],['no_verdict','invalid_verdict_schema'],JSON.stringify(scores));
  }
  for(const bad of [{criteria:[]},{criteria:[{id:'Bad',description:'x',weight:1}]},{criteria:[{id:'a',description:'x',weight:0}]},{criteria:[{id:'a',description:'x',weight:1},{id:'a',description:'y',weight:1}]},{criteria:[{id:'a',description:'x'}]}])
    assert.throws(()=>judgePlan({...review,rubric:bad},{}),{code:'invalid_judge_rubric'});
  // Without a rubric the RC86 verdict shape is unchanged.
  const plain=await judge(review,{env:{},fetcher:verdict({preferredLabel:'R1',rationale:'r',synthesis:'s'})});
  assert.equal(plain.status,'advisory_verdict');assert.equal(plain.rubric,undefined);
});
test('disagreement between independent judges is reported, not resolved into truth',()=>{
  const labels=['R1','R2','R3'];
  const u=aggregateVerdicts({labels,verdicts:[{judgeId:'j1',preferredLabel:'R2'},{judgeId:'j2',preferredLabel:'R2'}]});
  assert.equal(u.status,'unanimous');assert.equal(u.pairwiseAgreement,1);assert.deepEqual(u.dissent,[]);
  const split=aggregateVerdicts({labels,verdicts:[{judgeId:'j1',preferredLabel:'R1'},{judgeId:'j2',preferredLabel:'R2'},{judgeId:'j3',preferredLabel:null}]});
  assert.equal(split.status,'split');assert.equal(split.abstentions,1);assert.equal(split.pairwiseAgreement,0);assert.equal(split.dissent.length,3);
  const maj=aggregateVerdicts({labels,verdicts:[{judgeId:'j1',preferredLabel:'R1'},{judgeId:'j2',preferredLabel:'R1'},{judgeId:'j3',preferredLabel:'R3'}]});
  assert.equal(maj.status,'majority');assert.deepEqual(maj.dissent,[{judgeId:'j3',preferredLabel:'R3'}]);assert.match(maj.disclaimer,/not evidence of truth/);
  assert.equal(aggregateVerdicts({labels,verdicts:[{judgeId:'j1',preferredLabel:null}]}).status,'all_abstained');
  for(const bad of [{labels,verdicts:[{judgeId:'j1',preferredLabel:'R4'}]},{labels,verdicts:[{judgeId:'j1',preferredLabel:'R1'},{judgeId:'j1',preferredLabel:'R2'}]},{labels:['R1'],verdicts:[]},{labels,verdicts:[{judgeId:'j1',preferredLabel:'R1',provider:'openai'}]}])
    assert.throws(()=>aggregateVerdicts(bad),{code:'invalid_calibration_input'});
});
test('calibration measures each judge against operator-labeled cases',()=>{
  const cases=[
    {caseId:'c1',labels:['R1','R2'],acceptableLabels:['R1'],verdicts:[{judgeId:'a',preferredLabel:'R1'},{judgeId:'b',preferredLabel:'R2'}]},
    {caseId:'c2',labels:['R1','R2'],acceptableLabels:[],verdicts:[{judgeId:'a',preferredLabel:null},{judgeId:'b',preferredLabel:'R1'}]},
    {caseId:'c3',labels:['R1','R2','R3'],acceptableLabels:['R2','R3'],verdicts:[{judgeId:'a',preferredLabel:'R3'},{judgeId:'b',preferredLabel:null}]}];
  const r=calibrateJudges({cases});
  const a=r.judges.find(j=>j.judgeId==='a'),b=r.judges.find(j=>j.judgeId==='b');
  assert.deepEqual([a.picks,a.correctPicks,a.correctAbstentions,a.pickAccuracy,a.overallAccuracy,a.coverage],[2,2,1,1,1,0.667]);
  assert.deepEqual([b.picks,b.correctPicks,b.pickAccuracy,b.overallAccuracy],[2,0,0,0]);
  assert.equal(a.sampleSize,'small_sample');assert.deepEqual(r.cases.map(c=>c.agreement),['split','plurality','plurality']);
  assert.throws(()=>calibrateJudges({cases:[{...cases[0],acceptableLabels:['R5']}]}),{code:'invalid_calibration_input'});
  const cli=spawnSync(process.execPath,[script,'--calibrate'],{input:JSON.stringify({cases}),encoding:'utf8',windowsHide:true});
  assert.equal(cli.status,0,cli.stderr);assert.equal(JSON.parse(cli.stdout).status,'calibration_complete');
  const badCli=spawnSync(process.execPath,[script,'--run'],{input:'{}',encoding:'utf8',windowsHide:true});
  assert.equal(badCli.status,1);
});
