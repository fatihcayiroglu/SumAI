import test from 'node:test';
import assert from 'node:assert/strict';
import {validateRecovery} from '../scripts/recovery.mjs';
const configs=[{id:'openai'}];
const hold={provider:'openai',category:'security_rejection',untilMs:null,allowProbe:false};
const invalid=e=>e?.code==='invalid_recovery';
test('reject recovery array accessor without invoking it',()=>{let reads=0;const a=[hold];Object.defineProperty(a,'0',{get(){reads++;return hold;}});assert.throws(()=>validateRecovery(a,configs),invalid);assert.equal(reads,0);});
test('reject hidden incident metadata',()=>{const r={...hold};Object.defineProperty(r,'extra',{value:true});assert.throws(()=>validateRecovery([r],configs),invalid);});
test('reject symbol incident metadata',()=>{assert.throws(()=>validateRecovery([{...hold,[Symbol('extra')]:true}],configs),invalid);});
