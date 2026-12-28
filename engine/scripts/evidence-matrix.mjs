import {readInputBytes} from './input-body.mjs';
// Verify a fixed release matrix from unsigned offline evidence, not its provenance.
import {pathToFileURL,fileURLToPath} from 'node:url';
import {verifyPackage} from './integrity.mjs';
import {release} from './release-info.mjs';
import {validateEvidencePair} from './evidence-pair.mjs';
import {parseStrictJson} from './strict-json.mjs';
import {isMainModule} from './main-module.mjs';
export const matrixPlatforms=Object.freeze(['win32','linux','darwin']);
// Exact versions pinned to the previously verified compatibility baseline.
export const matrixRuntimes=Object.freeze(['22.24.0','24.24.0','26.15.0']);
const invalid=()=>new Error('evidence_matrix_invalid');
const key=(p,n)=>`${p}:${n}`;
export function validateEvidenceMatrix(pairs,integrity){
  if(!Array.isArray(pairs)||pairs.length!==matrixPlatforms.length*matrixRuntimes.length)throw invalid();
  const results=new Map();
  for(const pair of pairs){
    if(!pair||typeof pair!=='object'||Array.isArray(pair)||Object.keys(pair).length!==2||!Object.hasOwn(pair,'preflight')||!Object.hasOwn(pair,'memory'))throw invalid();
    const r=validateEvidencePair(pair.preflight,pair.memory,integrity);
    const {platform,node}=r.environment;
    if(!matrixPlatforms.includes(platform)||!matrixRuntimes.includes(node)||results.has(key(platform,node)))throw invalid();
    results.set(key(platform,node),{...r.environment,tests:r.tests,calls:r.calls});
  }
  const environments=matrixPlatforms.flatMap(p=>matrixRuntimes.map(n=>results.get(key(p,n))));
  if(environments.some(e=>!e))throw invalid();
  return {status:'offline_matrix_consistency_pass',version:release.version,manifestSha256:integrity.manifestSha256,environments,tests:environments.reduce((s,e)=>s+e.tests,0),calls:environments.reduce((s,e)=>s+e.calls,0),liveProviders:'not_run',agentHosts:'not_run',marketplace:'not_verified',disclaimer:'Unsigned report consistency only. Does not prove execution, provenance, architecture coverage beyond the listed environments, leak absence, live API/agent behavior or commercial approval.'};
}
if(isMainModule(import.meta.url)){
  try{
    if(process.argv.length!==2)throw invalid();
    const inputBytes=await readInputBytes(process.stdin,2_000_000,()=>invalid());
    const input=parseStrictJson(new TextDecoder('utf-8',{fatal:true}).decode(inputBytes),{exactNumbers:true});
    const integrity=await verifyPackage(fileURLToPath(new URL('../',import.meta.url)));
    console.log(JSON.stringify(validateEvidenceMatrix(input,integrity),null,2));
  }catch{console.log(JSON.stringify({status:'error',error:'evidence_matrix_invalid'}));process.exitCode=1;}
}
