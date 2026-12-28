// Read downloaded, unsigned offline CI reports. No writes, network, or subprocesses.
import {lstat,opendir} from 'node:fs/promises';
import {createReadStream} from 'node:fs';
import {join,resolve} from 'node:path';
import {fileURLToPath,pathToFileURL} from 'node:url';
import {readInputBytes} from './input-body.mjs';
import {parseStrictJson} from './strict-json.mjs';
import {verifyPackage} from './integrity.mjs';
import {validateEvidenceMatrix,matrixPlatforms,matrixRuntimes} from './evidence-matrix.mjs';
import {isMainModule} from './main-module.mjs';
const bad=()=>new Error('evidence_collection_failed');
export const reportByteLimit=100_000;
const environments=matrixPlatforms.flatMap(platform=>matrixRuntimes.map(node=>({platform,node,name:`${platform}-${node}`})));
const names=['preflight.json','memory.json'];
// Require stable, trusted directory ancestry. These checks are not race-free sandboxing.
async function exactDirectory(path,expected,kind){
  const st=await lstat(path);if(!st.isDirectory()||st.isSymbolicLink())throw bad();
  const remaining=new Set(expected);
  const dir=await opendir(path);
  for await(const entry of dir){
    if(!remaining.delete(entry.name)||entry.isSymbolicLink()||!(kind==='directory'?entry.isDirectory():entry.isFile()))throw bad();
  }
  if(remaining.size)throw bad();
}
async function readReport(path){
  const st=await lstat(path);if(!st.isFile()||st.isSymbolicLink()||st.size<1||st.size>reportByteLimit)throw bad();
  const bytes=await readInputBytes(createReadStream(path,{highWaterMark:16384}),reportByteLimit,bad);
  return parseStrictJson(new TextDecoder('utf-8',{fatal:true}).decode(bytes),{exactNumbers:true});
}
export async function collectEvidence(directory,integrity){
  try{
    if(typeof directory!=='string'||!directory.trim())throw bad();
    const root=resolve(directory);
    await exactDirectory(root,environments.map(e=>e.name),'directory');
    const pairs=[];
    for(const e of environments){
      const folder=join(root,e.name);
      await exactDirectory(folder,names,'file');
      const preflight=await readReport(join(folder,names[0]));
      const memory=await readReport(join(folder,names[1]));
      // Match the actual reports to their folder, not merely the matrix as a set.
      if(preflight?.environment?.platform!==e.platform||preflight.environment.node!==e.node||memory?.platform!==e.platform||memory.runtime!=='v'+e.node)throw bad();
      pairs.push({preflight,memory});
    }
    return validateEvidenceMatrix(pairs,integrity);
  }catch{throw bad();}
}
if(isMainModule(import.meta.url)){
  try{
    if(process.argv.length!==3)throw bad();
    const integrity=await verifyPackage(fileURLToPath(new URL('../',import.meta.url)));
    console.log(JSON.stringify(await collectEvidence(process.argv[2],integrity),null,2));
  }catch{console.log(JSON.stringify({status:'error',error:'evidence_collection_failed'}));process.exitCode=1;}
}
