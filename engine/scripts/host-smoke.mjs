// Execute only the offline CLI plans in an installed copy of this trusted release.
import {spawnSync} from 'node:child_process';
import {join} from 'node:path';
import {fileURLToPath,pathToFileURL} from 'node:url';
import {checkInstalledRelease} from './host-layout.mjs';
import {parseStrictJson} from './strict-json.mjs';
import {release} from './release-info.mjs';
import {isMainModule} from './main-module.mjs';
const source=fileURLToPath(new URL('../',import.meta.url));
const bad=()=>new Error('host_smoke_failed');
const allowedEnv=['PATH','Path','SystemRoot','WINDIR','TEMP','TMP','TMPDIR','HOME','USERPROFILE','COMSPEC'];
const fixtureModel='sumai-offline-fixture';
function run(root,script,args=[],input){
  const env=Object.fromEntries(allowedEnv.filter(k=>typeof process.env[k]==='string').map(k=>[k,process.env[k]]));
  const result=spawnSync(process.execPath,[join(root,'scripts',script),...args],{cwd:root,env,input,encoding:'utf8',timeout:15000,maxBuffer:256000,shell:false,windowsHide:true});
  if(result.status!==0||result.error||typeof result.stdout!=='string')throw bad();
  try{return parseStrictJson(result.stdout);}catch{throw bad();}
}
export async function hostSmoke(host,project){
  // Stable trusted source and destination required. Matching unsigned manifests are not authentication.
  const installed=await checkInstalledRelease(host,project,source);
  const root=join(project,...installed.relativeDirectory.split('/'));
  const request=run(root,'quickstart.mjs',['--local',fixtureModel]);
  if(request.allowCloud!==false||request.maxCloudCalls!==0||request.targets?.length!==1||request.targets[0].provider!=='ollama'||request.targets[0].model!==fixtureModel)throw bad();
  const planned=run(root,'race.mjs',['--plan'],JSON.stringify(request));
  const acceptance=run(root,'acceptance.mjs',['--plan'],JSON.stringify({provider:'ollama',model:fixtureModel}));
  for(const p of [planned,acceptance])if(p.status!=='planned'||p.plannedCloudCalls!==0||p.targets?.length!==1||p.targets[0].provider!=='ollama'||p.targets[0].model!==fixtureModel)throw bad();
  if(acceptance.execution!=='not_run')throw bad();
  return {status:'installed_cli_smoke_pass',version:release.version,host,manifestSha256:installed.integrity.manifestSha256,environment:{platform:process.platform,arch:process.arch,node:process.versions.node},checks:{layout:'pass',quickstart:'pass',racePlan:'pass',acceptancePlan:'pass'},hostExecution:'not_run',liveProviders:'not_run',network:'not_used_by_planned_commands',disclaimer:'Trusted extracted code only; installed CLI plans, not actual agent discovery, invocation, live inference or publisher authentication.'};
}
if(isMainModule(import.meta.url)){try{if(process.argv.length!==4)throw bad();console.log(JSON.stringify(await hostSmoke(process.argv[2],process.argv[3]),null,2));}catch{console.log(JSON.stringify({status:'error',error:'host_smoke_failed'}));process.exitCode=1;}}
