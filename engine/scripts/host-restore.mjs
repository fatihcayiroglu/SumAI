// Restore an exact retained upgrade backup into a vacant skill slot. No network or host launch.
import {lstat,realpath} from 'node:fs/promises';
import {join,isAbsolute,relative,sep} from 'node:path';
import {pathToFileURL} from 'node:url';
import {hostPlan,checkInstalledRelease} from './host-layout.mjs';
import {verifyPackage} from './integrity.mjs';
import {installHost} from './host-install.mjs';
import {isMainModule} from './main-module.mjs';
const bad=()=>new Error('host_restore_failed');
const within=(a,b)=>{const r=relative(a,b);return r===''||(!isAbsolute(r)&&r!=='..'&&!r.startsWith('..'+sep));};
const overlaps=(a,b)=>within(a,b)||within(b,a);
async function directory(p){const s=await lstat(p);if(!s.isDirectory()||s.isSymbolicLink())throw bad();return realpath(p);}
async function requireVacant(base,parts){
  let p=base;
  for(let i=0;i<parts.length;i++){
    p=join(p,parts[i]);
    let s;
    try{s=await lstat(p);}catch(e){if(e.code==='ENOENT')return;throw e;}
    if(i===parts.length-1||!s.isDirectory()||s.isSymbolicLink())throw bad();
  }
}
export async function restoreHost(host,project,workspace,previous,{execute=false}={}){
  const plan=hostPlan(host);
  if(typeof project!=='string'||!isAbsolute(project)||typeof previous!=='string'||!isAbsolute(previous)||typeof workspace!=='string'||!/^\.sumai-upgrade-[A-Za-z0-9]{6}$/.test(workspace)||workspace.length!==21||typeof execute!=='boolean')throw bad();
  // Trusted, quiescent trees and ancestors required. Never move or delete the backup.
  const base=await directory(project),prior=await directory(previous);
  const stage=await directory(join(base,workspace));
  const backup=await directory(join(stage,'previous-release'));
  const parts=plan.relativeDirectory.split('/'),dest=join(base,...parts);
  if(overlaps(prior,stage)||overlaps(prior,dest)||overlaps(backup,dest))throw bad();
  await requireVacant(base,parts);
  const expected=await verifyPackage(prior),saved=await verifyPackage(backup);
  if(saved.manifestSha256!==expected.manifestSha256||saved.files!==expected.files)throw bad();
  const report={...plan,status:'planned_not_restored',workspace,backupRelativeDirectory:workspace+'/previous-release',previousManifestSha256:expected.manifestSha256,backupRetained:true};
  if(!execute)return report;
  // installHost exclusively creates the skill root; refuses to overwrite even an empty directory.
  await installHost(host,base,{source:backup,execute:true});
  await checkInstalledRelease(host,base,prior);
  return {...report,status:'restored_layout_verified',disclaimer:'Retained backup is not removed. Stable trusted trees and stopped hosts required; not crash-atomic. No host execution or live inference.'};
}
if(isMainModule(import.meta.url)){
  try{const [host,project,workspace,previous,flag,...rest]=process.argv.slice(2);
    if(rest.length||!previous||(flag!==undefined&&flag!=='--execute'))throw bad();
    console.log(JSON.stringify(await restoreHost(host,project,workspace,previous,{execute:flag==='--execute'}),null,2));
  }catch{console.log(JSON.stringify({status:'error',error:'host_restore_failed'}));process.exitCode=1;}
}
