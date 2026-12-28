// Offline exact package inventory; checks integrity, not publisher authenticity.
import {readFile,opendir,lstat} from 'node:fs/promises';
import {resolve,join} from 'node:path';
import {fileURLToPath,pathToFileURL} from 'node:url';
import {createHash} from 'node:crypto';
import {isMainModule} from './main-module.mjs';
const manifestName='MANIFEST.sha256';
const maxPayloadBytes=50_000_000; // Expanded payload, independent of archive compression.
export const safePath=p=>typeof p==='string'&&p.length<=240&&/^[A-Za-z0-9_.-]+(?:\/[A-Za-z0-9_.-]+)*$/.test(p)&&p.split('/').every(x=>x.length<=255&&x!=='.'&&x!=='..'&&!x.endsWith('.')&&!/^(?:con|prn|aux|nul|com[1-9]|lpt[1-9])(?:\.|$)/i.test(x));
const bad=()=>new Error('package_integrity_failed');
// Reject case-folded collisions at every path prefix, including file/directory conflicts.
export function validatePortablePaths(paths){
  const seen=new Map(), leaves=new Set(), dirs=new Set();
  for(const p of paths){
    if(!safePath(p)||leaves.has(p)||dirs.has(p))throw bad();
    const parts=p.split('/');
    for(let i=1;i<=parts.length;i++){
      const prefix=parts.slice(0,i).join('/'), key=prefix.toLowerCase();
      if(seen.has(key)&&seen.get(key)!==prefix)throw bad();seen.set(key,prefix);
      if(i<parts.length){if(leaves.has(prefix))throw bad();dirs.add(prefix);}
    }leaves.add(p);
  }
}

async function inventory(root,relative='',depth=0,state={files:[],dirs:[],count:0}){
  if(depth>8)throw bad();
  const dir=await opendir(join(root,relative));
  for await(const entry of dir){
    if(++state.count>600)throw bad(); // RC87: 300 files, 600 entries (was 200/400)
    const p=relative?relative+'/'+entry.name:entry.name;
    if(!safePath(p)||entry.isSymbolicLink())throw bad();
    if(entry.isDirectory()){state.dirs.push(p);await inventory(root,p,depth+1,state);}
    else if(entry.isFile()){state.files.push(p);if(state.files.length>300)throw bad();}else throw bad();
  }return state;
}
export async function verifyPackage(root){
  const st=await lstat(root);if(!st.isDirectory()||st.isSymbolicLink())throw bad();
  const inv=await inventory(root),files=inv.files.sort();validatePortablePaths(files);if(!files.includes(manifestName))throw bad();
  const manifestPath=join(root,manifestName),manifestStat=await lstat(manifestPath);
  // Every file must have independent storage, including the manifest itself.
  if(!manifestStat.isFile()||manifestStat.isSymbolicLink()||manifestStat.nlink!==1||manifestStat.size>32768)throw bad();
  const raw=await readFile(manifestPath,'utf8');if(!raw.endsWith('\n'))throw bad();const expected=new Map();
  for(const line of raw.slice(0,-1).split('\n')){const m=/^([a-f0-9]{64})  (.+)$/.exec(line);if(!m||!safePath(m[2])||m[2]===manifestName||expected.has(m[2]))throw bad();expected.set(m[2],m[1]);}
  validatePortablePaths([manifestName,...expected.keys()]);
  const expectedDirs=new Set();for(const p of expected.keys()){const parts=p.split('/');for(let i=1;i<parts.length;i++)expectedDirs.add(parts.slice(0,i).join('/'));}
  if(inv.dirs.length!==expectedDirs.size||inv.dirs.some(d=>!expectedDirs.has(d)))throw bad();
  const payload=files.filter(x=>x!==manifestName);if(payload.length!==expected.size||payload.length===0||!payload.includes('SKILL.md'))throw bad();
  // Bound aggregate expanded size before reading or hashing any payload.
  let total=0;
  for(const p of payload){const st=await lstat(join(root,p));if(!expected.has(p)||!st.isFile()||st.isSymbolicLink()||st.nlink!==1||st.size>8_000_000)throw bad();total+=st.size;if(total>maxPayloadBytes)throw bad();}
  for(const p of payload){const hash=createHash('sha256').update(await readFile(join(root,p))).digest('hex');if(hash!==expected.get(p))throw bad();}
  return {status:'integrity_ok',files:payload.length,manifestSha256:createHash('sha256').update(raw,'utf8').digest('hex'),disclaimer:'Unsigned checksum manifest; no authenticity guarantee. Verify against a separately trusted release digest. Run in a stable trusted directory.'};
}
if(isMainModule(import.meta.url)){try{if(process.argv.length!==2)throw bad();console.log(JSON.stringify(await verifyPackage(resolve(fileURLToPath(new URL('..',import.meta.url)))),null,2));}catch{console.log(JSON.stringify({status:'error',error:'package_integrity_failed'}));process.exitCode=1;}}
