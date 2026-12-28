// Local-only transports for verified loopback interfaces. Explicit fixed endpoint
// and a fresh direct HTTP agent. No arbitrary loopback URL is accepted.
// This cannot establish what software owns the loopback listener or what it does upstream.
import {request,Agent} from 'node:http';
import {transportBody} from './transport-body.mjs';
export const OLLAMA_URL='http://127.0.0.1:11434/api/chat';
export const LMSTUDIO_URL='http://127.0.0.1:1234/v1/chat/completions';
export const LLAMACPP_URL='http://127.0.0.1:8080/v1/chat/completions';
export const VLLM_URL='http://127.0.0.1:8000/v1/chat/completions';
const allowed=new Set([OLLAMA_URL,LMSTUDIO_URL,LLAMACPP_URL,VLLM_URL]);
export function localEndpointAllowed(url){return typeof url==='string'&&allowed.has(url);}
const reject=()=>Object.assign(new Error('unsafe_local_response'),{code:'unsafe_local_response'});
export async function localFetch(url,options,{send=request}={}){
  if(!localEndpointAllowed(url))throw reject();
  options.signal?.throwIfAborted();
  // Do not inherit global HTTP agents, fetch dispatchers, or proxy configuration.
  const agent=new Agent({keepAlive:false,maxSockets:1});
  try{return await new Promise((resolve,rejectPromise)=>{
    const req=send(new URL(url),{method:'POST',joinDuplicateHeaders:true,headers:{...options.headers,'Accept-Encoding':'identity'},agent,family:4,signal:options.signal},incoming=>{
      incoming.once('close',()=>agent.destroy());
      const status=incoming.statusCode;
      if(!Number.isInteger(status)||status<200||status>599||status>=300&&status<400||incoming.headers['content-encoding']&&incoming.headers['content-encoding']!=='identity'){
        incoming.destroy();rejectPromise(reject());return;
      }
      try{
        const headers=new Headers();for(const [k,v] of Object.entries(incoming.headers))if(v!==undefined)headers.set(k,Array.isArray(v)?v.join(', '):v);
        resolve({ok:status>=200&&status<300,status,headers,body:transportBody(incoming)});
      }catch{incoming.destroy();rejectPromise(reject());}
    });
    req.once('error',e=>{agent.destroy();rejectPromise(e);});req.end(options.body);
  });}catch(e){agent.destroy();throw e;}
}
