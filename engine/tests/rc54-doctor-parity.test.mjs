import test from 'node:test';
import assert from 'node:assert/strict';
import {doctor} from '../scripts/doctor.mjs';
import {plan} from '../scripts/race.mjs';
import {supportReport} from '../scripts/support-report.mjs';
const base={OPENAI_API_KEY:'synthetic-openai-key-54',SUMAI_OPENAI_MODEL:'model-54',SUMAI_OLLAMA_MODEL:'local-model-54',SUMAI_CUSTOM_API_KEY:'synthetic-custom-key-54',SUMAI_CUSTOM_MODEL:'custom-model-54',SUMAI_CUSTOM_ENDPOINT:'https://vendor.net/v1/chat/completions',SUMAI_CUSTOM_TRUSTED_HOST:'vendor.net'};
const lookup=(report,id)=>report.providers.find(p=>p.provider===id);
const request=id=>({prompt:'Return the number 42.',providers:[id],allowCloud:true});
for(const [id,key] of [['openai','openai'],['ollama','ollama'],['custom','custom'],['openai','penai']]){
  test(`legacy diagnostic agrees with planner on blocked identity ${id}/${key}`,()=>{
    const env={...base,ANTHROPIC_API_KEY:key};
    assert.throws(()=>plan(request(id),env),{code:'credential_in_input'});
    const d=lookup(doctor(env,'22.16.0'),id);
    assert.equal(d.legacyReady,false);assert.equal(d.legacyTargetId,'blocked');
  });
}
test('valid legacy identity remains ready and plannable',()=>{
  const d=lookup(doctor(base,'22.16.0'),'openai');assert.equal(d.legacyReady,true);assert.equal(d.legacyTargetId,'allowed');assert.doesNotThrow(()=>plan(request('openai'),base));
});
test('non-string supplied key is invalid rather than missing',()=>{
  for(const value of [0,false,{},[],null]){
    const env={...base,OPENAI_API_KEY:value};assert.equal(lookup(doctor(env),'openai').credential,'invalid');assert.throws(()=>plan(request('openai'),env),{code:'missing_or_invalid_key_openai'});
  }
});
test('absent and empty keys remain missing',()=>{for(const value of [undefined,''])assert.equal(lookup(doctor({...base,OPENAI_API_KEY:value}),'openai').credential,'missing');});
test('support report retains blocked identity status without printing synthetic key',async()=>{
  const r=await supportReport({...base,ANTHROPIC_API_KEY:'penai'});const p=lookup(r,'openai');assert.equal(p.legacyReady,false);assert.equal(p.legacyTargetId,'blocked');assert.ok(!JSON.stringify(r).includes(base.OPENAI_API_KEY));
});
