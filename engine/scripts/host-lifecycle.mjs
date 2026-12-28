// Offline end-to-end fixture for three project layouts; never uses user project paths.
import {mkdtemp,mkdir,writeFile,readFile,lstat,rm} from 'node:fs/promises';
import {join,dirname} from 'node:path';
import {tmpdir} from 'node:os';
import {createHash} from 'node:crypto';
import {fileURLToPath,pathToFileURL} from 'node:url';
import {verifyPackage} from './integrity.mjs';
import {release} from './release-info.mjs';
import {hostPlan,checkInstalledRelease} from './host-layout.mjs';
import {installHost} from './host-install.mjs';
import {upgradeHost} from './host-upgrade.mjs';
import {upgradeStatus} from './host-upgrade-status.mjs';
import {hostSmoke} from './host-smoke.mjs';
import {removeHost} from './host-remove.mjs';
import {restoreHost} from './host-restore.mjs';
import {isMainModule} from './main-module.mjs';
const source=fileURLToPath(new URL('../',import.meta.url));
const hosts=['claude-code','codex','cursor'];
const bad=()=>new Error('host_lifecycle_failed');
const require=(value,expected)=>{if(value!==expected)throw bad();};
async function absent(p){try{await lstat(p);}catch(e){if(e.code==='ENOENT')return;throw e;}throw bad();}
async function lifecycle(root,host,previous,integrity,prior){
 const project=join(root,host);await mkdir(project);
 const dest=join(project,...hostPlan(host).relativeDirectory.split('/'));
 const oldInstall=await installHost(host,project,{source:previous,execute:true});require(oldInstall.status,'installed_layout_verified');
 const sibling=join(dirname(dest),'neighbor-fixture');await mkdir(sibling);
 const marker=join(sibling,'marker.txt');await writeFile(marker,'keep fixture');
 const upgraded=await upgradeHost(host,project,previous,{source,execute:true});require(upgraded.status,'upgraded_layout_verified');
 require(upgraded.backupRetained,true);
 const inspection=await upgradeStatus(host,project,upgraded.workspace,previous,source);
 require(inspection.observation,'new_active_with_previous_backup');
 const smoke=await hostSmoke(host,project);require(smoke.status,'installed_cli_smoke_pass');require(smoke.manifestSha256,integrity.manifestSha256);
 require((await removeHost(host,project,{source,execute:true})).status,'removed_exact_release');
 await absent(dest);
 require((await upgradeStatus(host,project,upgraded.workspace,previous,source)).observation,'vacant_active_with_previous_backup');
 require((await restoreHost(host,project,upgraded.workspace,previous)).status,'planned_not_restored');await absent(dest);
 require((await restoreHost(host,project,upgraded.workspace,previous,{execute:true})).status,'restored_layout_verified');
 require((await checkInstalledRelease(host,project,previous)).integrity.manifestSha256,prior.manifestSha256);
 require((await removeHost(host,project,{source:previous,execute:true})).status,'removed_exact_release');await absent(dest);
 require(await readFile(marker,'utf8'),'keep fixture');
 require((await verifyPackage(join(project,upgraded.backupRelativeDirectory))).manifestSha256,prior.manifestSha256);
 return {host,checks:{installPrevious:'pass',upgrade:'pass',verifyNewSlots:'pass',installedCliSmoke:'pass',removeNew:'pass',verifyVacancy:'pass',restorePlan:'pass',restorePrevious:'pass',removePrevious:'pass',preserveSibling:'pass',preserveBackup:'pass'}};
}
export async function hostLifecycle(){
 const integrity=await verifyPackage(source);
 const root=await mkdtemp(join(tmpdir(),'sumai lifecycle '));
 try{
  const previous=join(root,'previous-fixture');await mkdir(previous);
  const skill='---\nname: sumai-agent\ndescription: Synthetic previous release fixture\n---\n';
  await writeFile(join(previous,'SKILL.md'),skill);
  await writeFile(join(previous,'MANIFEST.sha256'),createHash('sha256').update(skill).digest('hex')+'  SKILL.md\n');
  const prior=await verifyPackage(previous),results=[];
  for(const host of hosts)results.push(await lifecycle(root,host,previous,integrity,prior));
  return {status:'offline_host_lifecycle_pass',version:release.version,manifestSha256:integrity.manifestSha256,environment:{platform:process.platform,arch:process.arch,node:process.versions.node},results,hostExecution:'not_run',liveProviders:'not_run',disclaimer:'Synthetic previous release and temporary project layouts only; not a real agent invocation, live inference, crash recovery or cross-platform acceptance. Unsigned report.'};
 }finally{await rm(root,{recursive:true,force:true});}
}
if(isMainModule(import.meta.url)){
 try{if(process.argv.length!==2)throw bad();console.log(JSON.stringify(await hostLifecycle(),null,2));}
 catch{console.log(JSON.stringify({status:'error',error:'host_lifecycle_failed'}));process.exitCode=1;}
}
