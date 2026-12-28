// Exclusive, atomic publication of a directory into a slot that must not exist.
//
// Node.js exposes no no-replace rename (renameat2 RENAME_NOREPLACE, renamex_np
// RENAME_EXCL), so the guarantee is built from what each platform does provide:
// - Windows: rename() of a directory never replaces an existing target (the
//   underlying MoveFileEx refuses a directory target), so the rename itself is
//   atomic and exclusive: exclusivity 'guaranteed'.
// - POSIX: rename() replaces an existing *empty* directory, never a non-empty
//   one or a file. The slot is first claimed with mkdir(), which is atomic and
//   fails on any existing entry; the rename then replaces only that claim. An
//   existing destination is therefore never touched. Only a process that deletes
//   the claim during the window could see its own new, necessarily empty,
//   directory replaced: exclusivity 'claimed'. No data can be replaced.
// Durability is separate and reported by the caller.
import {mkdir,rmdir,rename,lstat,readdir} from 'node:fs/promises';
const pause=ms=>new Promise(r=>setTimeout(r,ms));
const occupied=()=>Object.assign(new Error('destination_exists'),{code:'destination_exists'});
async function present(p,o){try{await o.lstat(p);return true;}catch(e){if(e?.code==='ENOENT')return false;throw e;}}
export const directoryPublication=platform=>platform==='win32'?{mechanism:'rename_noreplace',atomic:true,exclusivity:'guaranteed'}:{mechanism:'claim_then_rename',atomic:true,exclusivity:'claimed'};
export async function publishDirectory(from,to,{ops={},platform=process.platform,onClaim}={}){
  if(typeof from!=='string'||typeof to!=='string'||!from||!to)throw Object.assign(new Error('invalid_publication_path'),{code:'invalid_publication_path'});
  const o={mkdir,rmdir,rename,lstat,readdir,pause,...ops};
  if(platform==='win32'){
    for(let attempt=0;;attempt++){
      if(await present(to,o))throw occupied();
      try{await o.rename(from,to);return directoryPublication(platform);}
      catch(e){
        // A refused rename onto a target that now exists is the no-replace guarantee at work.
        if(await present(to,o))throw occupied();
        // Indexers and antivirus can briefly hold new files open; retry while the slot stays vacant.
        if(attempt<5&&['EPERM','EACCES','EBUSY'].includes(e?.code))await o.pause(25*(attempt+1));
        else throw e;
      }
    }
  }
  try{await o.mkdir(to);}catch(e){if(e?.code==='EEXIST')throw occupied();throw e;}
  const claim=await o.lstat(to);
  const ours=async()=>{try{const s=await o.lstat(to);return s.isDirectory()&&!s.isSymbolicLink()&&s.ino===claim.ino&&s.dev===claim.dev;}catch{return false;}};
  try{
    if(onClaim)await onClaim();
    if(!await ours()||(await o.readdir(to)).length)throw occupied();
    for(let attempt=0;;attempt++){
      try{await o.rename(from,to);break;}
      catch(e){if(attempt<5&&['EPERM','EACCES','EBUSY'].includes(e?.code)&&await ours()){await o.pause(25*(attempt+1));continue;}throw e;}
    }
  }catch(e){
    // Release the claim only while it is still our own empty directory; rmdir refuses anything else.
    if(await ours()){try{await o.rmdir(to);}catch{}}
    throw e;
  }
  return directoryPublication(platform);
}
// A crash between claim and rename leaves the claim: an empty directory.
export async function isEmptyDirectory(path){
  try{const s=await lstat(path);if(!s.isDirectory()||s.isSymbolicLink())return false;return (await readdir(path)).length===0;}catch{return false;}
}
