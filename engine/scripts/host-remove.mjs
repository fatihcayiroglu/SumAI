// Explicit removal of an exact verified project-scoped install; no host launch or network.
import {lstat,realpath,rm} from 'node:fs/promises';
import {join,isAbsolute,relative,sep} from 'node:path';
import {fileURLToPath,pathToFileURL} from 'node:url';
import {hostPlan,checkInstalledRelease} from './host-layout.mjs';
import {isMainModule} from './main-module.mjs';
const packageRoot=fileURLToPath(new URL('../',import.meta.url));
const bad=()=>new Error('host_remove_failed');
const within=(a,b)=>{const r=relative(a,b);return r===''||(!isAbsolute(r)&&r!=='..'&&!r.startsWith('..'+sep));};
export async function removeHost(host,project,{source=packageRoot,execute=false}={}){
  const plan=hostPlan(host);
  if(typeof project!=='string'||!isAbsolute(project)||typeof source!=='string'||!isAbsolute(source)||typeof execute!=='boolean')throw bad();
  if(!execute)return {...plan,status:'planned_not_removed'};
  // Stop agents and other writers first. This is not race-safe against malicious filesystem changes.
  for(const p of [project,source]){const st=await lstat(p);if(!st.isDirectory()||st.isSymbolicLink())throw bad();}
  const base=await realpath(project),src=await realpath(source);
  const dest=join(base,...plan.relativeDirectory.split('/'));
  const installed=await checkInstalledRelease(host,base,src);
  const actual=await realpath(dest);
  if(within(src,actual)||within(actual,src))throw bad();
  // Exact inventory check rejects every extra file or directory. Keep all parent directories and siblings.
  await rm(actual,{recursive:true,force:false});
  return {...installed,status:'removed_exact_release',network:'not_used',hostExecution:'not_run'};
}
if(isMainModule(import.meta.url)){
  try{const [host,project,flag,...rest]=process.argv.slice(2);if(rest.length||!project||(flag!==undefined&&flag!=='--execute'))throw bad();
    console.log(JSON.stringify(await removeHost(host,project,{execute:flag==='--execute'}),null,2));
  }catch{console.log(JSON.stringify({status:'error',error:'host_remove_failed'}));process.exitCode=1;}
}
