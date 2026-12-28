// Local support diagnostic. Never launches a host, reads a prompt, or calls a provider.
import {fileURLToPath,pathToFileURL} from 'node:url';
import {verifyPackage} from './integrity.mjs';
import {doctor} from './doctor.mjs';
import {release} from './release-info.mjs';
const root=fileURLToPath(new URL('../',import.meta.url));
import {matrixPlatforms,matrixRuntimes} from './evidence-matrix.mjs';
import {isMainModule} from './main-module.mjs';
export async function supportReport(env=process.env){
  const integrity=await verifyPackage(root);
  const node=process.versions.node, platform=process.platform, arch=process.arch;
  const {runtimeSupported,providers}=doctor(env,node);
  return {status:'local_diagnostic_complete',version:release.version,
    integrity:{status:integrity.status,files:integrity.files,manifestSha256:integrity.manifestSha256},
    environment:{platform,arch,node,runtimeSupported,pinnedMatrixEnvironment:matrixRuntimes.includes(node)&&matrixPlatforms.includes(platform)&&['x64','arm64'].includes(arch)},
    providers:providers.map(({provider,credential,model,endpoint,legacyTargetId,legacyReady})=>({provider,credential,model,...(endpoint===undefined?{}:{endpoint}),legacyTargetId,legacyReady})),
    checks:{regression:'not_run',memory:'not_run',liveProviders:'not_run',agentHosts:'not_run',marketplace:'not_verified'},
    disclaimer:'Local configuration shape and unsigned package integrity only. No network, prompts, credential values, model IDs, endpoint URLs or local paths included. Review before sharing. Not proof of authenticity, connectivity or commercial approval.'};
}
if(isMainModule(import.meta.url)){
  try{if(process.argv.length!==2)throw new Error();const r=await supportReport();console.log(JSON.stringify(r,null,2));if(!r.environment.runtimeSupported)process.exitCode=1;}
  catch{console.log(JSON.stringify({status:'error',error:'support_diagnostic_failed'}));process.exitCode=1;}
}
