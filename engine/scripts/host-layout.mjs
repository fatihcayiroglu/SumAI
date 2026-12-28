// Read-only project skill layout check; never launches agents, copies files or uses credentials.
import {lstat,readFile,realpath} from 'node:fs/promises';
import {resolve,join,isAbsolute,relative,sep} from 'node:path';
import {fileURLToPath,pathToFileURL} from 'node:url';
import {verifyPackage} from './integrity.mjs';
import {isMainModule} from './main-module.mjs';
const hosts=new Map([['claude-code','.claude/skills/sumai-agent'],['codex','.agents/skills/sumai-agent'],['cursor','.cursor/skills/sumai-agent']]);
const bad=()=>new Error('host_layout_invalid');
const sourceRoot=fileURLToPath(new URL('../',import.meta.url));
export function hostPlan(host){
  if(!hosts.has(host))throw bad();
  return {status:'planned_not_installed',host,relativeDirectory:hosts.get(host),entry:'SKILL.md',hostExecution:'not_run',network:'not_used'};
}
export async function checkLayout(host,project){
  const plan=hostPlan(host);if(typeof project!=='string'||!isAbsolute(project))throw bad();
  let root=resolve(project);
  // Caller must choose a stable trusted project and its ancestors; no untrusted concurrent writes.
  for(const part of ['',...plan.relativeDirectory.split('/')]){
    if(part)root=join(root,part);
    const st=await lstat(root);if(!st.isDirectory()||st.isSymbolicLink())throw bad();
  }
  const integrity=await verifyPackage(root);
  const skill=await readFile(join(root,'SKILL.md'),'utf8');
  if(!/^---\r?\nname: sumai-agent\r?\ndescription: [^\r\n]+\r?\n---\r?\n/.test(skill))throw bad();
  return {...plan,status:'layout_verified',integrity};
}
// Exact release comparison, distinct from the layout-only programmatic check.
export async function checkInstalledRelease(host,project,source=sourceRoot){
  if(typeof source!=='string'||!isAbsolute(source))throw bad();
  const plan=hostPlan(host);
  if(typeof project!=='string'||!isAbsolute(project))throw bad();
  // An installed copy is not an independent trusted reference to itself.
  const src=await realpath(source),dest=await realpath(join(project,...plan.relativeDirectory.split('/')));
  const within=(a,b)=>{const r=relative(a,b);return r===''||(!isAbsolute(r)&&r!=='..'&&!r.startsWith('..'+sep));};
  if(within(src,dest)||within(dest,src))throw bad();
  const expected=await verifyPackage(source);
  const installed=await checkLayout(host,project);
  if(expected.manifestSha256!==installed.integrity.manifestSha256||expected.files!==installed.integrity.files)throw bad();
  return installed;
}
if(isMainModule(import.meta.url)){
  try{const [mode,host,root,...rest]=process.argv.slice(2);if(rest.length)throw bad();
    const result=mode==='--plan'&&root===undefined?hostPlan(host):mode==='--check'&&root!==undefined?await checkInstalledRelease(host,root):(()=>{throw bad();})();
    console.log(JSON.stringify(result,null,2));
  }catch{console.log(JSON.stringify({status:'error',error:'host_layout_invalid'}));process.exitCode=1;}
}
