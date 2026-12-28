// Read-only classification of retained upgrade slots against two independent trusted releases.
import {lstat,realpath} from 'node:fs/promises';
import {join,isAbsolute,relative,sep} from 'node:path';
import {pathToFileURL} from 'node:url';
import {hostPlan} from './host-layout.mjs';
import {verifyPackage} from './integrity.mjs';
import {isMainModule} from './main-module.mjs';
const bad=()=>new Error('host_upgrade_status_failed');
const within=(a,b)=>{const r=relative(a,b);return r===''||(!isAbsolute(r)&&r!=='..'&&!r.startsWith('..'+sep));};
const overlaps=(a,b)=>within(a,b)||within(b,a);
async function directory(p){const s=await lstat(p);if(!s.isDirectory()||s.isSymbolicLink())throw bad();return realpath(p);}
const matches=(a,b)=>a.manifestSha256===b.manifestSha256&&a.files===b.files;
async function inspect(base,parts,previous,next){
 let root=base;
 for(const part of parts){
  root=join(root,part);
  try{const s=await lstat(root);if(!s.isDirectory()||s.isSymbolicLink())return 'invalid_or_unreadable';}
  catch(e){return e.code==='ENOENT'?'absent':'invalid_or_unreadable';}
 }
 try{
  const actual=await verifyPackage(root);
  return matches(actual,previous)?'previous':matches(actual,next)?'next':'other_verified';
 }catch{return 'invalid_or_unreadable';}
}
export async function upgradeStatus(host,project,workspace,previous,next){
 const plan=hostPlan(host);
 if([project,previous,next].some(p=>typeof p!=='string'||!isAbsolute(p))||typeof workspace!=='string'||workspace.length!==21||!/^\.sumai-upgrade-[A-Za-z0-9]{6}$/.test(workspace))throw bad();
 const base=await directory(project),stage=await directory(join(base,workspace));
 const old=await directory(previous),fresh=await directory(next),parts=plan.relativeDirectory.split('/'),active=join(base,...parts);
 if(overlaps(old,fresh)||[old,fresh].some(p=>overlaps(p,stage)||overlaps(p,active)))throw bad();
 const prior=await verifyPackage(old),expected=await verifyPackage(fresh);
 if(matches(prior,expected))throw bad();
 const slots={
  active:await inspect(base,parts,prior,expected),
  backup:await inspect(stage,['previous-release'],prior,expected),
  staged:await inspect(stage,parts,prior,expected)
 };
 // A verified package in a slot is not proof of an interrupted transaction's history.
 const observation=slots.active==='next'&&slots.backup==='previous'&&slots.staged==='absent'?'new_active_with_previous_backup':
 slots.active==='previous'&&slots.backup==='absent'&&slots.staged==='next'?'previous_active_with_staged_next':
 slots.active==='absent'&&slots.backup==='previous'?'vacant_active_with_previous_backup':
 'manual_inspection_required';
 return {...plan,status:'inspection_completed',workspace,slots,observation,
  previousManifestSha256:prior.manifestSha256,nextManifestSha256:expected.manifestSha256,
  disclaimer:'Read-only snapshot of three known slots; not a transaction log, host layout or publisher authenticity check. Stop writers; preserve all files. Use host-restore plan separately before any approved restoration.'};
}
if(isMainModule(import.meta.url)){
 try{const [host,project,workspace,previous,next,...rest]=process.argv.slice(2);
 if(rest.length||!next)throw bad();
 console.log(JSON.stringify(await upgradeStatus(host,project,workspace,previous,next),null,2));
 }catch{console.log(JSON.stringify({status:'error',error:'host_upgrade_status_failed'}));process.exitCode=1;}
}
