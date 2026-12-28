import test from 'node:test';
import assert from 'node:assert/strict';
import {spawnSync} from 'node:child_process';
import {fileURLToPath} from 'node:url';
import {auditQuality} from '../scripts/quality-audit.mjs';
import {buildProfile,accuracyEvidence} from '../scripts/accuracy-profile.mjs';
import {validateCheck,verify} from '../scripts/verify.mjs';
import {race,plan} from '../scripts/race.mjs';
import {summarize} from '../scripts/benchmark.mjs';
import {updateHistory} from '../scripts/history.mjs';

const targets=[
  {id:'a',provider:'ollama',model:'alpha'},
  {id:'b',provider:'lmstudio',model:'beta'},
  {id:'c',provider:'gemini',model:'gamma'}
];
const row=(i,text,extra={})=>({targetId:targets[i].id,provider:targets[i].provider,model:targets[i].model,status:'ok',finish:i===2?'STOP':'stop',text,...extra});
const example=(texts=['41','41','42'],{selected='a',reference={kind:'number',expected:42},targetCount=3,task='math'}={})=>{
  const results=texts.flatMap((x,i)=>x===undefined?[]:[typeof x==='string'?row(i,x):x]);
  return {task,evaluation:{targets:targets.slice(0,targetCount),cases:[{id:'q1',prompt:'Private fixture question',reference}],
    runs:[{caseId:'q1',report:{results,provisionalTargetId:selected}}]}};
};
const expectInvalid=x=>assert.throws(()=>auditQuality(x,{}),{code:'invalid_quality_audit'});
const check=(texts,options)=>auditQuality(example(texts,options),{});
const get=x=>x.cases[0];

test('shared incorrect majority is flagged even when a minority answer is correct',()=>{
  const a=check(['41','41','42']);
  assert.equal(get(a).classification,'incorrect_majority_among_complete');
  assert.equal(a.consensus.incorrectMajorityCases,1);
  assert.equal(a.consensus.incorrectUnanimityCases,0);
  assert.equal(a.selection.incorrect,1);
  assert.deepEqual(get(a).agreementGroups,[{status:'incorrect',targetIds:['a','b']}]);
  assert.equal(get(a).fullCoverage,true);
});
test('all models can return exactly the same incorrect answer',()=>{
  const a=check(['41','41','41']);
  assert.equal(a.consensus.fullCoverageIncorrectUnanimityCases,1);
  assert.equal(get(a).classification,'incorrect_unanimity_among_complete');
  assert.equal(a.consensus.allCompleteIncorrectCases,1);
});
test('partial incorrect unanimity is not full-coverage unanimity',()=>{
  const a=check(['41','41',undefined]);
  assert.equal(a.consensus.incorrectUnanimityCases,1);
  assert.equal(a.consensus.fullCoverageIncorrectUnanimityCases,0);
  assert.equal(get(a).fullCoverage,false);
  assert.equal(get(a).completeResponses,2);
  assert.equal(a.models[2].missing,1);
});
test('unanimous correct answers are reference matches, not false consensus',()=>{
  const a=check(['42','42','42']);
  assert.equal(get(a).classification,'correct_shared_answer');
  assert.equal(a.consensus.incorrectSharedAnswerCases,0);
  assert.deepEqual(get(a).agreementGroups,[{status:'correct',targetIds:['a','b','c']}]);
});
test('all complete answers are wrong but distinct, so no exact false agreement',()=>{
  const a=check(['41','40','39']);
  assert.equal(get(a).classification,'no_exact_agreement');
  assert.equal(get(a).allCompleteIncorrect,true);
  assert.equal(a.consensus.incorrectSharedAnswerCases,0);
});
test('only one complete result has no consensus or false-consensus rate',()=>{
  const a=check(['41',row(1,'41',{finish:'length'}),row(2,'41',{status:'error'})]);
  assert.equal(get(a).classification,'insufficient_complete_responses');
  assert.equal(a.consensus.comparableCases,0);
  assert.equal(a.consensus.incorrectSharedRateAmongComparable,null);
  assert.equal(a.consensus.allCompleteIncorrectCases,0);
  assert.equal(a.models[1].incomplete,1);assert.equal(a.models[2].error,1);
});
test('missing run remains in denominator, without a fabricated selection or agreement',()=>{
  const x=example();x.evaluation.runs=[];
  const a=auditQuality(x,{});
  assert.equal(a.selection.missingRun,1);
  assert.equal(a.consensus.insufficientCompleteCases,1);
  assert.ok(a.models.every(m=>m.missing===1&&m.accuracyAllCases===0&&m.accuracyComplete===null));
});
test('not-called and empty normal-completion rows are not complete votes',()=>{
  const a=check(['41',row(1,'41',{status:'not_called'}),row(2,' ')]);
  assert.equal(get(a).completeResponses,1);
  assert.equal(a.models[1].notCalled,1);assert.equal(a.models[2].incomplete,1);
});
test('trimming only defines matching: numerically equivalent different literals are not exact agreement',()=>{
  let a=check([' 41 ','41','41.0']);
  assert.equal(get(a).classification,'incorrect_majority_among_complete');
  assert.equal(get(a).incorrectUnanimity,false);
  a=check(['42','42.0','4.2e1']);
  assert.ok(a.models.every(m=>m.correct===1));
  assert.equal(get(a).classification,'no_exact_agreement');
});
test('numeric tolerance comes from the reference, not from model voting',()=>{
  const a=check(['41','41','42'],{reference:{kind:'number',expected:42,absoluteTolerance:1}});
  assert.equal(get(a).classification,'correct_shared_answer');
  assert.equal(get(a).correctResponses,3);
});
test('exact-text reference may accept distinct strings, without claiming exact agreement',()=>{
  const a=check(['yes','YES','no'],{reference:{kind:'exact-text',accepted:['yes','YES']}});
  assert.equal(get(a).correctResponses,2);
  assert.equal(get(a).classification,'no_exact_agreement');
});
test('two models with identical wrong answers and one missing produce partial coverage',()=>{
  const input=example(['wrong','wrong'],{reference:{kind:'exact-text',accepted:['right']}});
  const a=auditQuality(input,{});
  assert.equal(get(a).incorrectUnanimity,true);
  assert.equal(get(a).fullCoverage,false);
});
test('four-way tie is shared incorrect answer, not an incorrect majority',()=>{
  const x=example(['41','41','42']);const t={id:'d',provider:'vllm',model:'delta'};
  x.evaluation.targets.push(t);x.evaluation.runs[0].report.results.push({targetId:t.id,provider:t.provider,model:t.model,status:'ok',finish:'stop',text:'42'});
  const a=auditQuality(x,{});
  assert.equal(get(a).classification,'incorrect_shared_answer');
  assert.equal(get(a).incorrectMajority,false);
  assert.equal(get(a).agreementGroups.length,2);
});
test('reference-grounded profiles keep all-case denominator and expose sample eligibility',()=>{
  const x=example();x.evaluation.cases=Array.from({length:12},(_,i)=>({id:'q'+i,prompt:'Unique question '+i,reference:{kind:'number',expected:42}}));
  x.evaluation.runs=x.evaluation.cases.slice(0,10).map(c=>({caseId:c.id,report:{results:[row(0,'42'),row(1,'41')],provisionalTargetId:'a'}}));
  const a=auditQuality(x,{});
  assert.equal(a.models[0].accuracyAllCases,10/12);
  assert.equal(a.models[0].accuracyComplete,1);
  assert.equal(a.models[0].completeRate,10/12);
  assert.equal(a.models[0].evidence,'meets_sample_minimum');
  assert.equal(a.models[2].evidence,'insufficient_samples');
  assert.equal(a.consensus.comparableCases,10);
  assert.equal(a.consensus.incorrectSharedRateAmongComparable,0);
  assert.equal(a.consensus.insufficientCompleteCases,2);
  assert.deepEqual(a.accuracyProfile,buildProfile(x,{}));
  const e=accuracyEvidence(targets.map(t=>({id:t.provider,model:t.model})),a.accuracyProfile,'math');
  assert.equal(e.eligible({id:'ollama',model:'alpha'}),true);
  assert.equal(e.eligible({id:'gemini',model:'gamma'}),false);
  assert.equal(auditQuality({...x,minSamples:11},{}).models[0].evidence,'insufficient_samples');
});
test('Wilson interval describes uncertainty even for one correct or incorrect case',()=>{
  const a=check(['42','41','42']);
  const p=a.models[0].observedAccuracyInterval95,n=a.models[1].observedAccuracyInterval95;
  assert.ok(p.lower>.2&&p.lower<.21&&p.upper>.99999999&&p.upper<=1);
  assert.ok(n.lower>=0&&n.lower<1e-12&&n.upper>.79&&n.upper<.8);
  assert.match(a.disclaimer,/representative independent sampling is not established/);
});
test('task is explicit and no new routing is performed',()=>{
  const a=check(['42','42','42'],{task:'code'});
  assert.equal(a.task,'code');assert.equal(a.accuracyProfile.task,'code');
  assert.match(a.disclaimer,/No general truth score or automatic routing change/);
  expectInvalid({...example(),task:'unknown'});
});
test('no answer, question or reference content escapes the report',()=>{
  const x=example(['SECRET_CANDIDATE','SECRET_CANDIDATE','SECRET_REFERENCE'],{reference:{kind:'exact-text',accepted:['SECRET_REFERENCE']}});
  const a=JSON.stringify(auditQuality(x,{}));
  for(const s of ['SECRET_CANDIDATE','SECRET_REFERENCE','Private fixture question'])assert.ok(!a.includes(s));
});
test('duplicate normalized prompts cannot inflate the routing evidence',()=>{
  const x=example();x.evaluation.cases.push({id:'q2',prompt:'  Private   fixture question ',reference:{kind:'number',expected:42}});
  expectInvalid(x);
});
test('custom or mismatched provider/model identities, invalid selection and duplicate rows are refused',()=>{
  const x=example();x.evaluation.targets[0]={...x.evaluation.targets[0],provider:'custom'};x.evaluation.runs[0].report.results[0].provider='custom';expectInvalid(x);
  const y=example();y.evaluation.runs[0].report.results[0].model='different';expectInvalid(y);
  expectInvalid(example(['41','42','42'],{selected:'missing'}));
  const z=example();z.evaluation.runs[0].report.results[1]=z.evaluation.runs[0].report.results[0];expectInvalid(z);
});
test('getter, non-dense arrays, hidden fields and bad limits fail closed',()=>{
  let touched=0;expectInvalid({get task(){touched++;return 'math';},evaluation:example().evaluation});assert.equal(touched,0);
  const x=example();delete x.evaluation.runs[0].report.results[1];expectInvalid(x);
  const y=example();Object.defineProperty(y,'hidden',{value:1});expectInvalid(y);
  for(const minSamples of [null,0,9,201,10.5,'10',undefined])expectInvalid({...example(),minSamples});
});
test('credential-bearing report identifiers are refused without exposing the secret',()=>{
  const x=example();x.evaluation.targets[0].model='fixture-secret';x.evaluation.runs[0].report.results[0].model='fixture-secret';
  assert.throws(()=>auditQuality(x,{OPENAI_API_KEY:'fixture-secret'}),{code:'invalid_quality_audit'});
});
test('CLI succeeds on stdin and rejects duplicate keys and unexpected arguments',()=>{
  const file=fileURLToPath(new URL('../scripts/quality-audit.mjs',import.meta.url));
  const run=(text,args=[])=>spawnSync(process.execPath,[file,...args],{input:text,encoding:'utf8'});
  const ok=run(JSON.stringify(example()));assert.equal(ok.status,0);assert.equal(JSON.parse(ok.stdout).consensus.incorrectMajorityCases,1);
  for(const r of [run('{"task":"math","task":"code"}'),run(JSON.stringify(example()),['--bogus'])]){
    assert.equal(r.status,1);assert.deepEqual(JSON.parse(r.stdout),{status:'error',error:'invalid_quality_audit'});
  }
});

const request=(extra={})=>({prompt:'Give the capital of the example country.',targets:[
  {id:'a',provider:'ollama',model:'alpha'},{id:'b',provider:'lmstudio',model:'beta'},{id:'c',provider:'vllm',model:'gamma'}
],allowCloud:false,check:{kind:'exact-text',accepted:['Paris','PARIS']},...extra});
const response=(url,text,complete=true)=>url.includes('11434')?
  Response.json({message:{content:text},done:true,done_reason:complete?'stop':'length',prompt_eval_count:20,eval_count:5}):
  Response.json({choices:[{message:{content:text},finish_reason:complete?'stop':'length'}],usage:{prompt_tokens:20,completion_tokens:5}});

test('runtime exact-text verifier is whitespace trimmed and case sensitive, not substring matching',()=>{
  const c=validateCheck({kind:'exact-text',accepted:[' Paris ','PARIS']});
  assert.deepEqual(c,{kind:'exact-text',accepted:['Paris','PARIS']});
  assert.equal(verify(' Paris\n',c).passed,true);
  for(const text of ['paris','Not Paris','Paris and Lyon','Paris.'])assert.equal(verify(text,c).passed,false);
});
test('invalid reference shape, duplicate trimmed labels and sparse data fail before dispatch',async()=>{
  let calls=0;const sparse=new Array(1);
  for(const check of [{kind:'exact-text'}, {kind:'exact-text',accepted:[]},{kind:'exact-text',accepted:[' ']},
    {kind:'exact-text',accepted:['one',' one ']},{kind:'exact-text',accepted:[1]},{kind:'exact-text',accepted:['x'.repeat(10001)]},
    {kind:'exact-text',accepted:Array.from({length:11},(_,i)=>String(i))},{kind:'exact-text',accepted:sparse},
    {kind:'exact-text',accepted:['Paris'],extra:true}]){
    await assert.rejects(race(request({check}),{env:{},fetcher:async()=>{calls++;throw Error('must not dispatch');}}),{code:'invalid_check'});
  }
  assert.equal(calls,0);
});
test('runtime reference plan exposes type and count only; accepted values never go into model prompt',async()=>{
  const input=request({check:{kind:'exact-text',accepted:['PRIVATE_REFERENCE_91']}});
  const p=plan(input,{});assert.deepEqual(p.referenceCheck,{kind:'exact-text',acceptedCount:1,transfer:'local_check_only'});
  assert.ok(!JSON.stringify(p).includes('PRIVATE_REFERENCE_91'));
  const bodies=[];
  const r=await race(input,{env:{},fetcher:async(url,opts)=>{
    bodies.push(opts.body);return response(url,'incorrect');
  }});
  assert.equal(bodies.length,3);assert.ok(bodies.every(b=>!b.includes('PRIVATE_REFERENCE_91')));
  assert.equal(r.referenceAgreement.referenceMismatchCount,3);
});
test('runtime exact-text check refuses configured credentials without dispatch',async()=>{
  let calls=0;
  await assert.rejects(race(request({check:{kind:'exact-text',accepted:['fixture-secret']}}),{env:{OPENAI_API_KEY:'fixture-secret'},fetcher:async()=>{calls++;throw Error('must not dispatch');}}),{code:'credential_in_input'});
  assert.equal(calls,0);
});
test('runtime wrong consensus is not selected: reference-matching minority becomes provisional',async()=>{
  const r=await race(request(),{env:{},fetcher:async(url,opts)=>response(url,JSON.parse(opts.body).model==='gamma'?'Paris':'Lyon')});
  assert.equal(r.provisionalTargetId,'c');assert.equal(r.verificationStatus,'passed');
  assert.deepEqual(r.review.identityMap.map(x=>x.targetId),['c']);
  assert.deepEqual(r.referenceAgreement.sharedIncorrectGroups,[['a','b']]);
  assert.equal(r.referenceAgreement.incorrectMajorityAmongComplete,true);
  assert.equal(r.referenceAgreement.incorrectUnanimityAmongComplete,false);
});
test('unanimous incorrect runtime results produce no eligible provisional candidate',async()=>{
  const r=await race(request(),{env:{},fetcher:async url=>response(url,'Lyon')});
  assert.equal(r.selectionStatus,'no_complete_candidate');assert.equal(r.provisionalTargetId,null);
  assert.equal(r.referenceAgreement.fullCoverage,true);
  assert.equal(r.referenceAgreement.incorrectUnanimityAmongComplete,true);
  assert.equal(r.referenceAgreement.referenceMismatchCount,3);
});
test('fallback proceeds on a wrong reference and stops after a correct complete response',async()=>{
  let calls=0;
  const r=await race(request({mode:'fallback'}),{env:{},fetcher:async url=>response(url,++calls===1?'Lyon':'PARIS')});
  assert.equal(calls,2);assert.equal(r.provisionalTargetId,'b');
  assert.equal(r.results[2].status,'not_called');assert.equal(r.referenceAgreement.fullCoverage,false);
});
test('incomplete matching and mismatching runtime text is not counted as a vote',async()=>{
  const r=await race(request(),{env:{},fetcher:async(url,opts)=>response(url,JSON.parse(opts.body).model==='gamma'?'Paris':'Lyon',JSON.parse(opts.body).model==='alpha')});
  assert.equal(r.provisionalTargetId,null);assert.equal(r.referenceAgreement.completeResponses,1);
  assert.deepEqual(r.referenceAgreement.sharedIncorrectGroups,[]);
  assert.equal(r.referenceAgreement.incorrectUnanimityAmongComplete,false);
});
test('numeric runtime false agreement uses exact numeric reference, syntax checks do not claim reference truth',async()=>{
  const r=await race(request({check:{kind:'number',expected:42}}),{env:{},fetcher:async url=>response(url,'41')});
  assert.equal(r.referenceAgreement.kind,'number');assert.equal(r.referenceAgreement.incorrectUnanimityAmongComplete,true);
  const syntax=await race(request({check:{kind:'json'}}),{env:{},fetcher:async url=>response(url,'invalid')});
  assert.equal(Object.hasOwn(syntax,'referenceAgreement'),false);
});
test('benchmark and history retain only exact-text pass flag, never the reference or response',async()=>{
  const r=await race(request({check:{kind:'exact-text',accepted:['PRIVATE_REFERENCE_91']}}),{env:{},fetcher:async url=>response(url,'PRIVATE_ANSWER_91')});
  const summary=summarize([r],{});assert.deepEqual(summary.models[0].checks['exact-text'],{attempted:1,passed:0});
  const history=updateHistory({report:r,targets:[{provider:'ollama',model:'alpha'}]},{});
  assert.deepEqual(history.snapshot.runs[0].results[0].verification,{kind:'exact-text',passed:false});
  for(const secret of ['PRIVATE_ANSWER_91','PRIVATE_REFERENCE_91'])assert.ok(!JSON.stringify(history).includes(secret));
  assert.deepEqual(updateHistory({previous:history.snapshot,targets:[{provider:'ollama',model:'alpha'}]},{}).snapshot,history.snapshot);
});
