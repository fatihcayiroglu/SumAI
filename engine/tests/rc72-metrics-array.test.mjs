import test from 'node:test';
import assert from 'node:assert/strict';
import {updateHistory} from '../scripts/history.mjs';
import {summarize} from '../scripts/benchmark.mjs';
const row={provider:'ollama',model:'fixture',status:'ok',finish:'stop',latencyMs:1};
const targets=[{provider:'ollama',model:'fixture'}];
test('history rejects hidden target array metadata',()=>{const t=[...targets];Object.defineProperty(t,'hidden',{value:true});assert.throws(()=>updateHistory({targets:t},{}),/invalid_history/);});
test('history rejects symbol result array metadata',()=>{const results=[row];results[Symbol('extra')]=true;assert.throws(()=>updateHistory({targets,report:{results}},{}),/invalid_history/);});
test('benchmark rejects extra array getter without invoking it',()=>{let called=false;const runs=[{results:[row]}];Object.defineProperty(runs,'extra',{get(){called=true;return 1;}});assert.throws(()=>summarize(runs,{}),/invalid_benchmark_report/);assert.equal(called,false);});
