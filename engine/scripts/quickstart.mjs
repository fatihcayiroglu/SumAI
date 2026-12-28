// Generate a local-only smoke request. No installation, network, files or secret output.
import {pathToFileURL} from 'node:url';
import {plan} from './race.mjs';
import {isMainModule} from './main-module.mjs';
export function localSmoke(model,env=process.env){
  const request={prompt:'Return only the number 42.',targets:[{id:'local',provider:'ollama',model}],allowCloud:false,maxTokens:64,maxCloudCalls:0,maxTotalCalls:1,maxTotalOutputTokens:64,timeoutMs:30000,check:{kind:'number',expected:42}};
  plan(request,env);return request;
}
if(isMainModule(import.meta.url)){
  try{if(process.argv.length!==4||process.argv[2]!=='--local')throw new Error();console.log(JSON.stringify(localSmoke(process.argv[3]),null,2));}
  catch{console.log(JSON.stringify({status:'error',error:'invalid_local_setup'}));process.exitCode=1;}
}
