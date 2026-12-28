import {readInputBytes} from './input-body.mjs';
// Offline validation of two unsigned reports against this exact extracted package.
// Does not authenticate their origin or prove that the test commands actually ran.
import {isDeepStrictEqual} from 'node:util';
import {fileURLToPath,pathToFileURL} from 'node:url';
import {verifyPackage} from './integrity.mjs';
import {release} from './release-info.mjs';
import {assessRetention,policy} from './memory-gate.mjs';
import {parseStrictJson} from './strict-json.mjs';
import {isMainModule} from './main-module.mjs';
const invalid=()=>new Error('evidence_pair_invalid');
const digest=x=>typeof x==='string'&&/^[0-9a-f]{64}$/.test(x);
const expectedPlatforms=['linux','win32','darwin'];
const expectedArch=['x64','arm64'];
export function validateEvidencePair(preflight,memory,integrity){
  if(integrity?.status!=='integrity_ok'||!digest(integrity.manifestSha256)||!Number.isSafeInteger(integrity.files)||integrity.files<1)throw invalid();
  for(const r of [preflight,memory])if(r?.version!==release.version||r.integrity?.status!=='integrity_ok'||r.integrity.manifestSha256!==integrity.manifestSha256||r.integrity.files!==integrity.files)throw invalid();
  const e=preflight.environment,s=preflight.regression;
  if(preflight.status!=='offline_preflight_pass'||preflight.localPlan!=='planned_not_run'||preflight.liveProviders!=='not_run'||preflight.agentHosts!=='not_run'||preflight.marketplace!=='not_verified'||!expectedPlatforms.includes(e?.platform)||!expectedArch.includes(e?.arch)||typeof e?.node!=='string'||! /^(?:22|24|26)\.\d+\.\d+$/.test(e.node)||s?.tests!==release.testCount||s.pass!==release.testCount||['fail','cancelled','skipped','todo'].some(k=>s[k]!==0))throw invalid();
  if(memory.platform!==e.platform||memory.arch!==e.arch||memory.runtime!=='v'+e.node||memory.rounds!==policy.rounds||memory.calls!==policy.rounds*6||memory.peakConcurrent!==2||memory.responseCharacters!==85000||!isDeepStrictEqual(memory.policy,policy))throw invalid();
  const actual=assessRetention(memory.samples);
  if(actual.status!=='retention_gate_pass'||memory.status!==actual.status||!isDeepStrictEqual(memory.metrics,actual.metrics)||!isDeepStrictEqual(memory.rssInformational,actual.rssInformational))throw invalid();
  return {status:'offline_evidence_pair_pass',version:release.version,manifestSha256:integrity.manifestSha256,environment:{platform:e.platform,arch:e.arch,node:e.node},tests:s.tests,calls:memory.calls,liveProviders:'not_run',agentHosts:'not_run',marketplace:'not_verified',disclaimer:'Consistency of unsigned supplied reports only. Not provenance, actual execution, cross-platform matrix acceptance, leak absence, live API, host or commercial approval.'};
}
if(isMainModule(import.meta.url)){
  try{if(process.argv.length!==2)throw invalid();const inputBytes=await readInputBytes(process.stdin,1_000_000,()=>invalid());const input=parseStrictJson(new TextDecoder('utf-8',{fatal:true}).decode(inputBytes),{exactNumbers:true});if(!input||Object.keys(input).length!==2||!Object.hasOwn(input,'preflight')||!Object.hasOwn(input,'memory'))throw invalid();const integrity=await verifyPackage(fileURLToPath(new URL('../',import.meta.url)));console.log(JSON.stringify(validateEvidencePair(input.preflight,input.memory,integrity),null,2));}catch{console.log(JSON.stringify({status:'error',error:'evidence_pair_invalid'}));process.exitCode=1;}
}
