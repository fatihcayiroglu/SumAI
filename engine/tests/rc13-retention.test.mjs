import test from 'node:test';
import assert from 'node:assert/strict';
import {assessRetention,policy} from '../scripts/memory-gate.mjs';
const fixture=()=>Array.from({length:11},(_,i)=>({round:i*100,heapUsed:10_000_000,arrayBuffers:100_000,external:1_000_000,rss:100_000_000}));
test('stable retained memory passes',()=>assert.equal(assessRetention(fixture()).status,'retention_gate_pass'));
for(const [field,limit] of [['heapUsed',policy.heapGrowthBytes],['arrayBuffers',policy.arrayBufferGrowthBytes],['external',policy.externalGrowthBytes]]){
 test(`${field} exact limit is accepted`,()=>{const s=fixture();for(const row of s.slice(8))row[field]+=limit;assert.equal(assessRetention(s).status,'retention_gate_pass');});
 test(`${field} growth beyond limit fails`,()=>{const s=fixture();for(const row of s.slice(8))row[field]+=limit+1;const r=assessRetention(s);assert.equal(r.status,'retention_gate_fail');assert.equal(r.metrics[field].pass,false);});
}
test('RSS growth is reported without being a retained heap gate',()=>{const s=fixture();s[9].rss*=10;const r=assessRetention(s);assert.equal(r.status,'retention_gate_pass');assert.equal(r.rssInformational.maxSample,s[9].rss);});
test('single late outlier does not change median',()=>{const s=fixture();s[9].heapUsed*=100;assert.equal(assessRetention(s).status,'retention_gate_pass');});
for(const [name,mutate] of [['missing sample',s=>s.pop()],['wrong round',s=>s[9].round=800],['negative bytes',s=>s[3].external=-1],['nonfinite bytes',s=>s[3].heapUsed=Infinity],['missing metric',s=>delete s[3].rss],['fractional bytes',s=>s[3].arrayBuffers=1.5]])test('rejects '+name,()=>{const s=fixture();mutate(s);assert.throws(()=>assessRetention(s));});
