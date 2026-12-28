// Built-in providers: explicit HTTPS destination and independent direct TLS agent.
// OS DNS, CA trust and egress policy still apply. No automatic proxy or redirects.
import {request,Agent} from 'node:https';
import {transportBody} from './transport-body.mjs';
const reject=()=>Object.assign(new Error('unsafe_cloud_response'),{code:'unsafe_cloud_response'});
const endpoints=Object.freeze({
  openai:'https://api.openai.com/v1/chat/completions',
  anthropic:'https://api.anthropic.com/v1/messages',
  deepseek:'https://api.deepseek.com/chat/completions',
  groq:'https://api.groq.com/openai/v1/chat/completions',
  mistral:'https://api.mistral.ai/v1/chat/completions',
  xai:'https://api.x.ai/v1/chat/completions',
  openrouter:'https://openrouter.ai/api/v1/chat/completions'
});
export function cloudEndpointAllowed(provider,url){
  if(typeof url!=='string')return false;
  if(provider==='gemini')return /^https:\/\/generativelanguage\.googleapis\.com\/v1beta\/models\/[a-zA-Z0-9][a-zA-Z0-9_.-]{0,127}:generateContent$/.test(url)&&!url.includes('..');
  return Object.hasOwn(endpoints,provider)&&url===endpoints[provider];
}
export async function cloudFetch(provider,url,options,{send=request}={}){
  if(!cloudEndpointAllowed(provider,url))throw reject();
  options.signal?.throwIfAborted();
  const agent=new Agent({keepAlive:false,maxSockets:1});
  try{return await new Promise((resolve,rejectPromise)=>{
    const req=send(new URL(url),{method:'POST',joinDuplicateHeaders:true,headers:{...options.headers,'Accept-Encoding':'identity'},agent,rejectUnauthorized:true,minVersion:'TLSv1.2',signal:options.signal},incoming=>{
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
