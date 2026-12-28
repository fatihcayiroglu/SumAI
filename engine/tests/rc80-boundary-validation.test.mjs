import test from 'node:test';
import assert from 'node:assert/strict';
import {validateCheck} from '../scripts/verify.mjs';
import {evaluate} from '../scripts/evaluate.mjs';
import {buildProfile,accuracyOrder} from '../scripts/accuracy-profile.mjs';
import {validateLimits,performanceOrder} from '../scripts/policy.mjs';

const errorCode=(code)=>(error)=>error&&error.code===code;
const target={id:'a',provider:'ollama',model:'fixture-a'};
const task={id:'q1',prompt:'Return 4',reference:{kind:'number',expected:4}};
const row={targetId:'a',provider:'ollama',model:'fixture-a',status:'ok',finish:'stop',text:'4'};
const evaluation=()=>({cases:[structuredClone(task)],targets:[{...target}],runs:[{caseId:'q1',report:{results:[{...row}],provisionalTargetId:'a'}}]});

test('validateCheck rejects getter without invoking it',()=>{
  let reads=0;
  const check={kind:'number',expected:4};
  Object.defineProperty(check,'absoluteTolerance',{enumerable:true,get(){reads++;return 0;}});
  assert.throws(()=>validateCheck(check),errorCode('invalid_check'));
  assert.equal(reads,0);
});

test('validateCheck rejects inherited and non-enumerable fields',()=>{
  const inherited=Object.create(Object.prototype);Object.assign(inherited,{kind:'number',expected:4});
  Object.setPrototypeOf(inherited,{absoluteTolerance:0});
  assert.throws(()=>validateCheck(inherited),errorCode('invalid_check'));
  const hidden={kind:'json'};Object.defineProperty(hidden,'expected',{value:1,enumerable:false});
  assert.throws(()=>validateCheck(hidden),errorCode('invalid_check'));
});

test('evaluate rejects nested getters without invoking them',()=>{
  let reads=0;
  const input=evaluation();
  Object.defineProperty(input.cases[0],'prompt',{enumerable:true,get(){reads++;return 'Return 4';}});
  assert.throws(()=>evaluate(input,{}),errorCode('invalid_evaluation_input'));
  assert.equal(reads,0);
});

test('evaluate rejects inherited root fields and prototype pollution',()=>{
  const inherited=Object.create({cases:[structuredClone(task)],targets:[{...target}],runs:[]});
  assert.throws(()=>evaluate(inherited,{}),errorCode('invalid_evaluation_input'));
  const polluted=evaluation();
  Object.defineProperty(polluted,'extra',{value:true,enumerable:true});
  assert.throws(()=>evaluate(polluted,{}),errorCode('invalid_evaluation_input'));
});

test('accuracy profile APIs reject getters at the boundary',()=>{
  let reads=0;
  const input={task:'math',evaluation:evaluation()};
  Object.defineProperty(input,'task',{enumerable:true,get(){reads++;return 'math';}});
  assert.throws(()=>buildProfile(input,{}),errorCode('invalid_accuracy_profile'));
  assert.equal(reads,0);

  const profile=buildProfile({task:'math',evaluation:evaluation()},{});
  const configs=[{id:'ollama',model:'fixture-a',targetId:'a'}];
  const profileWithGetter=structuredClone(profile);
  Object.defineProperty(profileWithGetter,'task',{enumerable:true,get(){reads++;return 'math';}});
  assert.throws(()=>accuracyOrder(configs,profileWithGetter,'math'),errorCode('invalid_accuracy_profile'));
  assert.equal(reads,0);
});


test('validateLimits rejects limit accessors without invocation and inherited values',()=>{
  let reads=0;
  const input={};
  Object.defineProperty(input,'maxTotalCalls',{enumerable:true,get(){reads++;return 1;}});
  assert.throws(()=>validateLimits(input,1,100),errorCode('invalid_total_limits'));
  assert.equal(reads,0);
  assert.throws(()=>validateLimits(Object.create({maxTotalCalls:1}),1,100),errorCode('invalid_total_limits'));
});

test('performanceOrder rejects accessor arrays and element getters without invocation',()=>{
  let reads=0;
  const history=[{provider:'ollama',model:'m',attempted:10,complete:10,p95LatencyMs:5}];
  Object.defineProperty(history,'0',{enumerable:true,get(){reads++;return history[0];}});
  const configs=[{id:'ollama',model:'m',targetId:'a'}];
  assert.throws(()=>performanceOrder(configs,history),errorCode('invalid_routing'));
  assert.equal(reads,0);
  const element={provider:'ollama',model:'m',attempted:10,complete:10};
  Object.defineProperty(element,'p95LatencyMs',{enumerable:true,get(){reads++;return 5;}});
  assert.throws(()=>performanceOrder(configs,[element]),errorCode('invalid_routing'));
  assert.equal(reads,0);
});
