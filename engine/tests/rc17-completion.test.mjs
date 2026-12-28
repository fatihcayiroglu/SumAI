import test from 'node:test';
import assert from 'node:assert/strict';
import {isComplete,isTruncated} from '../scripts/completion.mjs';
import {summarize} from '../scripts/benchmark.mjs';
import {updateHistory} from '../scripts/history.mjs';
import {reviewPacket} from '../scripts/review.mjs';
import {evaluate} from '../scripts/evaluate.mjs';
const protocols={openai:['stop','length'],deepseek:['stop','length'],groq:['stop','length'],custom:['stop','length'],ollama:['stop','length'],anthropic:['end_turn','max_tokens'],gemini:['STOP','MAX_TOKENS']};
const row=(provider,finish,extra={})=>({provider,model:'fixture',targetId:'a',status:'ok',finish,latencyMs:1,text:'42',verification:{kind:'number',passed:true},...extra});
for(const [provider,[normal,truncated]] of Object.entries(protocols)){
 test('protocol-specific finish codes: '+provider,()=>{
  for(const f of ['stop','STOP','end_turn','stop_sequence','length','MAX_TOKENS','max_tokens','tool_calls','blocked','incomplete',null]){
   const r=row(provider,f);assert.equal(isComplete(r),f===normal||provider==='anthropic'&&f==='stop_sequence');assert.equal(isTruncated(r),f===truncated);
   assert.equal(isComplete({...r,status:'error'}),false);
  }
 });
 if(provider!=='custom')test('benchmark rejects foreign completion for '+provider,()=>{
  const foreign=provider==='gemini'?'stop':'STOP';const r=summarize([{results:[row(provider,foreign)]},{results:[row(provider,normal)]}],{}).models[0];assert.equal(r.attempted,2);assert.equal(r.complete,1);assert.equal(r.incomplete,1);assert.equal(r.checks.number.passed,1);
 });
}
test('history cannot promote wrong-protocol finish',()=>{
 const targets=[{provider:'gemini',model:'fixture'}];const r=updateHistory({targets,report:{results:[row('gemini','stop')]}},{});assert.equal(r.history[0].complete,0);const next=updateHistory({targets,previous:r.snapshot,report:{results:[row('gemini','STOP')]}},{});assert.equal(next.history[0].complete,1);assert.equal(next.history[0].attempted,2);
});
test('review does not admit a wrong-protocol response',()=>{const r=reviewPacket([row('openai','STOP'),row('anthropic','end_turn')],null,false);assert.equal(r.status,'single_candidate');assert.equal(r.identityMap[0].provider,'anthropic');});
test('reference evaluator agrees with benchmark for valid and foreign finishes',()=>{for(const finish of ['stop','STOP']){const r=row('gemini',finish);const e=evaluate({cases:[{id:'q',prompt:'42?',reference:{kind:'number',expected:42}}],targets:[{id:'a',provider:'gemini',model:'fixture'}],runs:[{caseId:'q',report:{results:[r]}}]},{});assert.equal(e.models[0].correct,summarize([{results:[r]}],{}).models[0].complete);}});
test('unknown provider cannot be treated as complete or truncated',()=>{assert.equal(isComplete(row('constructor','stop')),false);assert.equal(isTruncated(row('unknown','length')),false);assert.equal(isComplete(null),false);});
