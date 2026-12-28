// Explicit project-scoped install. No host launch, network or credential access.
// RC86: the release is copied and verified in a private workspace in the
// project root, flushed, and only then published into the skill slot with a
// single directory rename. A crash leaves either no skill folder (plus a
// workspace that recoverHostInstall rolls forward or discards) or the complete
// verified release, never a partial skill folder.
// RC87: publication goes through publishDirectory (exclusive-publish.mjs): on
// POSIX the slot is claimed with mkdir before the rename, so an existing or
// concurrently created destination is never replaced; on Windows the directory
// rename itself refuses an existing target. A crash between claim and rename
// leaves an empty claim directory that the journal marks and recovery handles.
import {lstat,mkdir,readFile,copyFile,rm,realpath,mkdtemp,rename,rmdir,open,readdir,writeFile,unlink} from 'node:fs/promises';
import {constants} from 'node:fs';
import {join,dirname,isAbsolute,relative,sep} from 'node:path';
import {fileURLToPath} from 'node:url';
import {hostPlan,checkLayout} from './host-layout.mjs';
import {verifyPackage} from './integrity.mjs';
import {syncDirectoryDurability} from './atomic-storage.mjs';
import {parseStrictJson} from './strict-json.mjs';
import {isMainModule} from './main-module.mjs';
import {publishDirectory,directoryPublication,isEmptyDirectory} from './exclusive-publish.mjs';
const packageRoot=fileURLToPath(new URL('../',import.meta.url));
const bad=()=>new Error('host_install_failed');
const WORKSPACE=/^\.sumai-install-[A-Za-z0-9]{6}$/;
const JOURNAL='install.json',STAGED='sumai-agent';
const within=(a,b)=>{const r=relative(a,b);return r===''||(!isAbsolute(r)&&r!=='..'&&!r.startsWith('..'+sep));};
const pause=ms=>new Promise(r=>setTimeout(r,ms));
async function checkedDir(p){const st=await lstat(p);if(!st.isDirectory()||st.isSymbolicLink())throw bad();}
async function absent(p){try{await lstat(p);}catch(e){if(e.code==='ENOENT')return true;throw e;}return false;}
async function syncFile(path){const h=await open(path,'r+');try{await h.sync();}finally{await h.close();}}
// Default filesystem steps; tests replace single steps to inject faults.
const defaultOps={copyFile,rename,syncFile,syncDirectory:dir=>syncDirectoryDurability(dir),pause};
function summarize(results){
  const failed=results.filter(r=>r?.status==='failed'||!['synced','unsupported'].includes(r?.status));
  if(failed.length)return {directory:'failed',guarantee:'content_only',directorySyncError:failed[0]?.code??'unknown_error'};
  if(results.some(r=>r.status==='unsupported'))return {directory:'unsupported',guarantee:'content_only'};
  return {directory:'synced',guarantee:'crash_durable'};
}
async function publish(staged,dest,ops,journal){
  // Record the claim intent durably first, so recovery can recognise our own empty claim.
  const onClaim=journal?async()=>{await writeJournal(journal.workspace,{...journal.data,phase:'publishing'});}:undefined;
  try{return await publishDirectory(staged,dest,{ops:{rename:ops.rename,pause:ops.pause,...(ops.mkdir?{mkdir:ops.mkdir}:{})},platform:ops.platform??process.platform,onClaim});}
  catch(e){if(e?.code==='destination_exists')throw bad();throw e;}
}
async function writeJournal(workspace,data){
  const tmp=join(workspace,JOURNAL+'.tmp');
  await writeFile(tmp,JSON.stringify(data)+'\n',{mode:0o600});await syncFile(tmp);
  await rename(tmp,join(workspace,JOURNAL));
}
async function ensureParents(base,parents,ops,sync){
  let p=base;
  for(const component of parents){
    p=join(p,component);
    try{await mkdir(p);if(sync)sync.push(await ops.syncDirectory(dirname(p)));}catch(e){if(e.code!=='EEXIST')throw e;}
    await checkedDir(p);
  }
}
const safeRelative=p=>typeof p==='string'&&p.length>0&&p.length<=4096&&!p.includes('\\')&&!p.includes('\0')&&p.split('/').every(c=>c!==''&&c!=='.'&&c!=='..')&&!isAbsolute(p);
async function readJournal(workspace){
  try{const raw=parseStrictJson(await readFile(join(workspace,JOURNAL),'utf8'));return raw&&typeof raw==='object'&&!Array.isArray(raw)?raw:null;}catch{return null;}
}
export async function installHost(host,project,{source=packageRoot,execute=false,ops:injected}={}){
  const plan=hostPlan(host);
  if(typeof project!=='string'||!isAbsolute(project)||typeof source!=='string'||!isAbsolute(source)||typeof execute!=='boolean')throw bad();
  if(!execute)return {...plan,network:'not_used'};
  const ops={...defaultOps,...(injected??{})};
  // A trusted, quiescent project and source tree (including their ancestors) are required.
  await checkedDir(project);await checkedDir(source);
  const base=await realpath(project),src=await realpath(source);
  const dest=join(base,...plan.relativeDirectory.split('/'));
  if(within(src,dest)||within(dest,src)||within(src,base))throw bad();
  const expected=await verifyPackage(src);
  const raw=await readFile(join(src,'MANIFEST.sha256'),'utf8');
  const paths=raw.trimEnd().split('\n').map(x=>x.slice(66));
  // Refuse an occupied slot, or a parent that is not a real directory, before writing anything.
  const parents=plan.relativeDirectory.split('/').slice(0,-1);
  {let p=base;for(const c of parents){p=join(p,c);if(await absent(p))break;await checkedDir(p);}}
  if(!await absent(dest))throw bad();
  const workspace=await mkdtemp(join(base,'.sumai-install-'));
  const staged=join(workspace,STAGED);
  let published=false;
  try{
    const journalData={schemaVersion:1,host,manifestSha256:expected.manifestSha256,files:expected.files,paths,phase:'staging'};
    await writeFile(join(workspace,JOURNAL),JSON.stringify(journalData)+'\n',{flag:'wx',mode:0o600});
    await mkdir(staged);
    const dirs=new Set([staged]);
    for(const name of [...paths.filter(p=>p!=='SKILL.md'),'MANIFEST.sha256','SKILL.md']){
      const out=join(staged,name);await mkdir(dirname(out),{recursive:true});
      for(let d=dirname(out);d!==staged&&within(staged,d);d=dirname(d))dirs.add(d);
      await ops.copyFile(join(src,name),out,constants.COPYFILE_EXCL);
      await ops.syncFile(out);
    }
    // Verify the staged copy before it can become visible to a host.
    const staging=await verifyPackage(staged);
    if(staging.manifestSha256!==expected.manifestSha256||staging.files!==expected.files)throw bad();
    const sync=[];
    for(const d of [...dirs].sort((a,b)=>b.length-a.length))sync.push(await ops.syncDirectory(d));
    await ensureParents(base,parents,ops,sync);
    const publication=await publish(staged,dest,ops,{workspace,data:journalData});published=true;
    sync.push(await ops.syncDirectory(dirname(dest)),await ops.syncDirectory(workspace));
    const r=await checkLayout(host,base);
    if(r.integrity.manifestSha256!==expected.manifestSha256||r.integrity.files!==expected.files)throw bad();
    await unlink(join(workspace,JOURNAL));await rmdir(workspace);
    sync.push(await ops.syncDirectory(base));
    return {...r,status:'installed_layout_verified',hostExecution:'not_run',publication:'atomic_rename',publicationMechanism:publication.mechanism,atomic:true,exclusivity:publication.exclusivity,durability:{contentSynced:true,...summarize(sync)}};
  }catch(e){
    // Never leave an unverified skill visible: move it back into the private workspace first.
    if(published){try{await rename(dest,staged);}catch{}}
    await rm(workspace,{recursive:true,force:true});
    throw e;
  }
}
// Crash recovery for interrupted installs. A workspace is rolled forward only
// when the slot is vacant and the staged copy is exactly the trusted source
// release; otherwise it is discarded, but only if it holds nothing except the
// journal and files named by the release manifest.
export async function recoverHostInstall(host,project,{source=packageRoot,execute=false,ops:injected}={}){
  const plan=hostPlan(host);
  if(typeof project!=='string'||!isAbsolute(project)||typeof source!=='string'||!isAbsolute(source)||typeof execute!=='boolean')throw bad();
  const ops={...defaultOps,...(injected??{})};
  await checkedDir(project);await checkedDir(source);
  const base=await realpath(project),src=await realpath(source);
  const dest=join(base,...plan.relativeDirectory.split('/'));
  if(within(src,base)||within(src,dest)||within(dest,src))throw bad();
  const expected=await verifyPackage(src);
  const manifestPaths=new Set((await readFile(join(src,'MANIFEST.sha256'),'utf8')).trimEnd().split('\n').map(x=>x.slice(66)));
  const workspaces=(await readdir(base)).filter(n=>WORKSPACE.test(n)).sort();
  const actions=[];let slotTaken=!await absent(dest);
  for(const name of workspaces){
    const workspace=join(base,name);
    const st=await lstat(workspace);if(!st.isDirectory()||st.isSymbolicLink()){actions.push({workspace:name,action:'left_unrecognised'});continue;}
    const journal=await readJournal(workspace);
    if(journal&&journal.host!==host){actions.push({workspace:name,action:'left_other_host'});continue;}
    // Inventory: only the journal and files named by the trusted release manifest,
    // or by this workspace's own journal (a different release staged by this tool), may be present.
    const allowed=new Set([...manifestPaths,'MANIFEST.sha256']);
    if(journal&&Array.isArray(journal.paths)&&journal.paths.length<=100000&&journal.paths.every(safeRelative))for(const p of journal.paths)allowed.add(p);
    let foreign=false;
    const walk=async(dir,rel)=>{for(const e of await readdir(dir,{withFileTypes:true})){const p=rel?rel+'/'+e.name:e.name;
      if(e.isSymbolicLink()){foreign=true;continue;}
      if(!rel&&(e.name===JOURNAL||e.name===JOURNAL+'.tmp')&&e.isFile())continue;
      if(!rel&&e.name===STAGED&&e.isDirectory()){await walk(join(dir,e.name),STAGED);continue;}
      if(rel&&e.isDirectory()){await walk(join(dir,e.name),p);continue;}
      if(rel&&e.isFile()&&allowed.has(p.slice(STAGED.length+1)))continue;
      foreign=true;}};
    await walk(workspace,'');
    if(foreign){actions.push({workspace:name,action:'left_foreign_content'});continue;}
    let complete=false;
    try{const v=await verifyPackage(join(workspace,STAGED));complete=v.manifestSha256===expected.manifestSha256&&v.files===expected.files&&journal?.manifestSha256===expected.manifestSha256;}catch{complete=false;}
    // Our own claim from an interrupted publication: an empty slot directory while the journal says publishing.
    const ownClaim=slotTaken&&journal?.phase==='publishing'&&await isEmptyDirectory(dest);
    const action=(!slotTaken||ownClaim)&&complete?'roll_forward':'discard';
    if(execute){
      // rmdir removes only an empty directory, so nothing else can be lost here.
      if(ownClaim){await rmdir(dest);slotTaken=false;}
      if(action==='roll_forward'){
        await ensureParents(base,plan.relativeDirectory.split('/').slice(0,-1),ops,null);
        await publish(join(workspace,STAGED),dest,ops);slotTaken=true;
        await ops.syncDirectory(dirname(dest));
        const r=await checkLayout(host,base);
        if(r.integrity.manifestSha256!==expected.manifestSha256||r.integrity.files!==expected.files)throw bad();
      }
      await rm(workspace,{recursive:true,force:true});
      await ops.syncDirectory(base);
    }
    actions.push({workspace:name,action:execute?(action==='roll_forward'?'rolled_forward':'discarded'):'planned_'+action,...(ownClaim?{claim:execute?'removed_empty_claim':'empty_claim_found'}:{})});
  }
  return {...plan,status:execute?'install_recovery_done':'install_recovery_planned',slot:slotTaken?'occupied':'vacant',manifestSha256:expected.manifestSha256,workspaces:actions,hostExecution:'not_run',network:'not_used'};
}
if(isMainModule(import.meta.url)){
  try{const args=process.argv.slice(2);
    if(args[0]==='--recover'){const [,host,project,flag,...rest]=args;if(rest.length||!project||(flag!==undefined&&flag!=='--execute'))throw bad();
      console.log(JSON.stringify(await recoverHostInstall(host,project,{execute:flag==='--execute'}),null,2));}
    else{const [host,project,flag,...rest]=args;if(rest.length||!project||(flag!==undefined&&flag!=='--execute'))throw bad();
      console.log(JSON.stringify(await installHost(host,project,{execute:flag==='--execute'}),null,2));}
  }catch{console.log(JSON.stringify({status:'error',error:'host_install_failed'}));process.exitCode=1;}
}
