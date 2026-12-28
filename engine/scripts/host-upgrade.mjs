// Explicit project-scoped upgrade. Stable trusted directories, stopped hosts, no network.
import {lstat,realpath,mkdtemp,rename,rm,mkdir,rmdir} from 'node:fs/promises';
import {join,isAbsolute,relative,sep,basename,dirname} from 'node:path';
import {fileURLToPath,pathToFileURL} from 'node:url';
import {hostPlan,checkInstalledRelease} from './host-layout.mjs';
import {installHost} from './host-install.mjs';
import {verifyPackage} from './integrity.mjs';
import {isMainModule} from './main-module.mjs';
import {upgradeStatus} from './host-upgrade-status.mjs';
import {syncDirectoryDurability} from './atomic-storage.mjs';
import {publishDirectory,isEmptyDirectory} from './exclusive-publish.mjs';
const sourceRoot=fileURLToPath(new URL('../',import.meta.url));
const bad=()=>new Error('host_upgrade_failed');
const within=(a,b)=>{const r=relative(a,b);return r===''||(!isAbsolute(r)&&r!=='..'&&!r.startsWith('..'+sep));};
const overlaps=(a,b)=>within(a,b)||within(b,a);
async function directory(p){const s=await lstat(p);if(!s.isDirectory()||s.isSymbolicLink())throw bad();return realpath(p);}
// RC87: every move goes through publishDirectory, which never replaces an
// existing destination (POSIX: mkdir claim then rename; Windows: the directory
// rename refuses an existing target). See exclusive-publish.mjs.
async function moveToVacant(from,to,options={}){
  try{await publishDirectory(from,to,options);}
  catch(e){if(e?.code==='destination_exists')throw bad();throw e;}
}
// Internal filesystem transaction; exported for fault-path regression tests.
// No recursive deletion of either version in this step. A failed rollback retains the backup.
export async function swapDirectories(dest,staged,backup,verifyNew,options={}){
  let movedOld=false,movedNew=false;
  try{
    await moveToVacant(dest,backup,options);movedOld=true;
    await moveToVacant(staged,dest,options);movedNew=true;
    await verifyNew();
    return 'upgraded_layout_verified';
  }catch{
    if(!movedOld)return 'upgrade_not_swapped';
    try{
      if(movedNew)await moveToVacant(dest,staged,options);
      await moveToVacant(backup,dest,options);
      return 'upgrade_rolled_back';
    }catch{return 'upgrade_recovery_required';}
  }
}
export async function upgradeHost(host,project,previous,{source=sourceRoot,execute=false}={}){
  const plan=hostPlan(host);
  if([project,previous,source].some(p=>typeof p!=='string'||!isAbsolute(p))||typeof execute!=='boolean')throw bad();
  if(!execute)return {...plan,status:'planned_not_upgraded',backupPolicy:'retain_previous_release'};
  const base=await directory(project),old=await directory(previous),next=await directory(source);
  const dest=join(base,...plan.relativeDirectory.split('/'));
  // Reject even equal source releases or nesting that might move a verification source.
  if(overlaps(dest,old)||overlaps(dest,next)||overlaps(old,next))throw bad();
  const prior=await checkInstalledRelease(host,base,old),expected=await verifyPackage(next);
  if(prior.integrity.manifestSha256===expected.manifestSha256)throw bad();
  const stage=await mkdtemp(join(base,'.sumai-upgrade-'));
  const staged=join(stage,...plan.relativeDirectory.split('/')),backup=join(stage,'previous-release');
  try{
    await installHost(host,stage,{source:next,execute:true});
    await checkInstalledRelease(host,stage,next);
    await checkInstalledRelease(host,base,old);
  }catch(e){await rm(stage,{recursive:true,force:true});throw e;}
  const status=await swapDirectories(dest,staged,backup,()=>checkInstalledRelease(host,base,next));
  // Flush both directories touched by the renames so the outcome survives a crash (POSIX).
  const flushed=[await syncDirectoryDurability(dirname(dest)),await syncDirectoryDurability(stage),await syncDirectoryDurability(dirname(staged))];
  const durability=flushed.some(r=>r.status==='failed')?{directory:'failed',guarantee:'content_only'}:flushed.some(r=>r.status==='unsupported')?{directory:'unsupported',guarantee:'content_only'}:{directory:'synced',guarantee:'crash_durable'};
  // Keep staging and any backup after the swap attempt, even on failure: no uncertain deletion.
  return {...plan,status,workspace:basename(stage),backupRelativeDirectory:basename(stage)+'/previous-release',
    previousManifestSha256:prior.integrity.manifestSha256,nextManifestSha256:expected.manifestSha256,
    backupRetained:status==='upgraded_layout_verified'?true:status==='upgrade_recovery_required'?null:false,
    durability,
    disclaimer:'Stop hosts and other writers. Each step is a single directory rename; after a crash between the two renames, recoverHostUpgrade completes or rolls back the swap from the retained workspace. No host execution or live inference.'};
}
// Crash recovery for an interrupted upgrade swap. Classification uses the
// read-only slot inspection against both independent trusted releases; only
// whole-directory renames are performed and nothing is deleted.
export async function recoverHostUpgrade(host,project,workspace,previous,{source=sourceRoot,execute=false}={}){
  const plan=hostPlan(host);
  if([project,previous,source].some(p=>typeof p!=='string'||!isAbsolute(p))||typeof execute!=='boolean')throw bad();
  const inspection=await upgradeStatus(host,project,workspace,previous,source);
  const base=await directory(project),stage=await directory(join(base,workspace));
  const parts=plan.relativeDirectory.split('/'),dest=join(base,...parts),staged=join(stage,...parts),backup=join(stage,'previous-release');
  const {backup:saved,staged:pending}=inspection.slots;
  // An empty active directory is the claim left by a crash between claim and rename (POSIX).
  const emptyClaim=inspection.slots.active==='invalid_or_unreadable'&&await isEmptyDirectory(dest);
  const active=emptyClaim?'absent':inspection.slots.active;
  const action=active==='next'||active==='previous'?'none_active_slot_verified':
    active==='absent'&&pending==='next'?'complete_upgrade':
    active==='absent'&&saved==='previous'?'roll_back_to_previous':'manual_inspection_required';
  const report={...plan,workspace,slots:inspection.slots,...(emptyClaim?{activeSlot:'empty_claim_directory'}:{}),action,previousManifestSha256:inspection.previousManifestSha256,nextManifestSha256:inspection.nextManifestSha256,hostExecution:'not_run',network:'not_used'};
  if(!execute||!['complete_upgrade','roll_back_to_previous'].includes(action))return {...report,status:execute?'upgrade_recovery_not_needed_or_manual':'upgrade_recovery_planned'};
  let p=base;for(const c of parts.slice(0,-1)){p=join(p,c);try{await mkdir(p);}catch(e){if(e.code!=='EEXIST')throw e;}await directory(p);}
  // rmdir refuses anything but an empty directory, so no data can be removed here.
  if(emptyClaim)await rmdir(dest);
  await moveToVacant(action==='complete_upgrade'?staged:backup,dest);
  await syncDirectoryDurability(dirname(dest));await syncDirectoryDurability(stage);
  await checkInstalledRelease(host,base,action==='complete_upgrade'?await directory(source):await directory(previous));
  return {...report,status:action==='complete_upgrade'?'upgrade_completed_after_recovery':'upgrade_rolled_back_after_recovery'};
}
if(isMainModule(import.meta.url)){
  try{
    if(process.argv[2]==='--recover'){
      const [,host,project,workspace,previous,flag,...rest]=process.argv.slice(2);
      if(rest.length||!previous||(flag!==undefined&&flag!=='--execute'))throw bad();
      const r=await recoverHostUpgrade(host,project,workspace,previous,{execute:flag==='--execute'});
      console.log(JSON.stringify(r,null,2));
      if(flag==='--execute'&&!['upgrade_completed_after_recovery','upgrade_rolled_back_after_recovery','upgrade_recovery_not_needed_or_manual'].includes(r.status))process.exitCode=1;
      if(r.action==='manual_inspection_required')process.exitCode=1;
    }else{
    const [host,project,previous,flag,...rest]=process.argv.slice(2);
    if(rest.length||!previous||(flag!==undefined&&flag!=='--execute'))throw bad();
    const r=await upgradeHost(host,project,previous,{execute:flag==='--execute'});
    console.log(JSON.stringify(r,null,2));
    if(!['planned_not_upgraded','upgraded_layout_verified'].includes(r.status))process.exitCode=1;
    }
  }catch{console.log(JSON.stringify({status:'error',error:'host_upgrade_failed'}));process.exitCode=1;}
}
