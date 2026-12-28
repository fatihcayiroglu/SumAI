// Decide whether a module is the process entry point. Node resolves the main
// module through symlinks (macOS temp dirs live under /var -> /private/var), so
// a plain URL comparison with process.argv[1] silently skipped main() and
// exited 0 with no output. Compare canonical paths instead.
import {realpathSync} from 'node:fs';
import {fileURLToPath,pathToFileURL} from 'node:url';
export function isMainModule(url,argv1=process.argv[1]){
  if(typeof url!=='string'||typeof argv1!=='string'||!argv1)return false;
  if(url===pathToFileURL(argv1).href)return true;
  try{return realpathSync(fileURLToPath(url))===realpathSync(argv1);}catch{return false;}
}
