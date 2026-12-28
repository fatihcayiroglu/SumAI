import test from 'node:test';
import assert from 'node:assert/strict';
import {profileTransport} from '../scripts/transport-profile.mjs';
for(const mode of ['fetch','native'])test(`${mode} actual loopback diagnostic`,async()=>{
  const r=await profileTransport(mode,{rounds:3});
  assert.equal(r.mode,mode);assert.equal(r.rounds,3);assert.equal(r.calls,18);assert.equal(r.peakConcurrent,2);assert.equal(r.responseCharacters,85000);assert.equal(r.cloudCalls,0);
  for(const k of ['elapsedMs','callsPerSecond','p50Ms','p95Ms'])assert.ok(Number.isFinite(r[k])&&r[k]>0,k);
  assert.ok(r.p95Ms>=r.p50Ms);
});
test('diagnostic rejects unknown transport',async()=>{await assert.rejects(profileTransport('external'),/transport_profile_failed/);});
test('diagnostic rejects unbounded or invalid workloads',async()=>{for(const rounds of [0,-1,201,1.5,NaN,Infinity,'3'])await assert.rejects(profileTransport('native',{rounds}),/transport_profile_failed/);});
