// Custom endpoints use direct TLS and a single validated DNS resolution.
// Intentionally IPv4-only; this is not a substitute for OS egress policy.
import {lookup} from 'node:dns/promises';
import {isIPv4} from 'node:net';
import {request} from 'node:https';
import {transportBody} from './transport-body.mjs';
import {customEndpoint} from './custom.mjs';
const reject=()=>Object.assign(new Error('unsafe_custom_address'),{code:'unsafe_custom_address'});
export function isPublicIPv4(address){
  if(!isIPv4(address))return false;
  const [a,b,c]=address.split('.').map(Number);
  return !(a===0||a===10||a===127||a>=224||a===100&&b>=64&&b<=127||a===169&&b===254||a===172&&b>=16&&b<=31||a===192&&(b===168||b===0&&(c===0||c===2)||b===88&&c===99)||a===198&&(b===18||b===19||b===51&&c===100)||a===203&&b===0&&c===113);
}
export async function resolvePublicIPv4(host,resolve=lookup,signal){
  signal?.throwIfAborted();
  // The resolver is not cancellable; bound the caller's wait and do not connect after abort.
  let abort;
  try{
    const pending=resolve(host,{family:4,all:true});
    const addresses=signal?await Promise.race([pending,new Promise((_,r)=>{abort=()=>r(signal.reason);signal.addEventListener('abort',abort,{once:true});if(signal.aborted)abort();})]):await pending;
    signal?.throwIfAborted();
    if(!Array.isArray(addresses)||addresses.length<1||addresses.length>64||addresses.some(x=>x?.family!==4||!isPublicIPv4(x.address)))throw reject();
    return addresses[0].address;
  }finally{if(abort)signal.removeEventListener('abort',abort);}
}
export async function customFetch(url,options,{resolve=lookup,send=request}={}){
  // Check the original string, not just the normalized URL. WHATWG URL parsing
  // can silently remove an explicit default port, whitespace or dot segments.
  let endpoint;
  try{
    if(typeof url!=='string'||url.length>512)throw reject();
    endpoint=new URL(url);
    customEndpoint({SUMAI_CUSTOM_ENDPOINT:url,SUMAI_CUSTOM_TRUSTED_HOST:endpoint.hostname});
  }catch{throw reject();}
  const address=await resolvePublicIPv4(endpoint.hostname,resolve,options.signal);
  options.signal?.throwIfAborted();
  return new Promise((res,rej)=>{
    // The hostname stays intact for TLS certificate checks and SNI; lookup never re-resolves it.
    const req=send(endpoint,{method:'POST',joinDuplicateHeaders:true,headers:{...options.headers,'Accept-Encoding':'identity'},agent:false,family:4,autoSelectFamily:false,rejectUnauthorized:true,minVersion:'TLSv1.2',signal:options.signal,lookup:(hostname,opts,callback)=>{
      if(hostname!==endpoint.hostname)return callback(reject());
      if(opts?.all)return callback(null,[{address,family:4}]);
      callback(null,address,4);
    }},incoming=>{
      const status=incoming.statusCode;
      if(!Number.isInteger(status)||status<200||status>599||status>=300&&status<400){incoming.destroy();rej(reject());return;}
      if(incoming.headers['content-encoding']&&incoming.headers['content-encoding']!=='identity'){incoming.destroy();rej(reject());return;}
      try{
        const headers=new Headers();for(const [k,v] of Object.entries(incoming.headers))if(v!==undefined)headers.set(k,Array.isArray(v)?v.join(', '):v);
        res({ok:status>=200&&status<300,status,headers,body:transportBody(incoming)});
      }catch{incoming.destroy();rej(reject());}
    });
    req.once('error',rej);req.end(options.body);
  });
}
