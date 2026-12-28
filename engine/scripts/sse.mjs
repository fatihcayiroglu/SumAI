// Strict provider stream parser with bounded buffering and protocol-specific termination.
import {parseStrictJson} from './strict-json.mjs';

const fail=code=>Object.assign(new Error(code),{code});
const PROTOCOLS=new Set(['openai','compatible','anthropic','gemini','ollama']);
const DEFAULT_MAX_BYTES=2*1024*1024;
const DEFAULT_MAX_EVENT_BYTES=256*1024;
const DEFAULT_MAX_EVENTS=1000;

function limit(value,min,max,name){
  if(!Number.isSafeInteger(value)||value<min||value>max)throw fail('invalid_'+name);
  return value;
}
function options(opts={}){
  if(!opts||typeof opts!=='object'||Array.isArray(opts))throw fail('invalid_stream_options');
  const protocol=opts.protocol;
  if(!PROTOCOLS.has(protocol))throw fail('invalid_protocol');
  return {
    protocol,
    maxBytes:limit(opts.maxBytes??DEFAULT_MAX_BYTES,1,64*1024*1024,'max_bytes'),
    maxEventBytes:limit(opts.maxEventBytes??DEFAULT_MAX_EVENT_BYTES,1,16*1024*1024,'max_event_bytes'),
    maxEvents:limit(opts.maxEvents??DEFAULT_MAX_EVENTS,1,100000,'max_events'),
    signal:opts.signal??null
  };
}
function isBytes(x){return x instanceof Uint8Array;}
function toBytes(chunk){
  if(typeof chunk==='string')return Buffer.from(chunk,'utf8');
  // Copy: retained chunks must not alias producer buffers that may be reused.
  if(isBytes(chunk))return Buffer.from(chunk);
  throw fail('invalid_stream_chunk');
}
function looksIncompleteUtf8(bytes){
  let i=bytes.length-1;
  while(i>=0&&(bytes[i]&0xC0)===0x80)i--;
  if(i<0)return true;
  const lead=bytes[i];
  const need=lead>=0xF0?4:lead>=0xE0?3:lead>=0xC2?2:1;
  return need>1&&bytes.length-i<need;
}
function decodeUtf8(bytes){
  try{return new TextDecoder('utf-8',{fatal:true}).decode(bytes);}
  catch{throw fail(looksIncompleteUtf8(bytes)?'incomplete_utf8':'invalid_utf8');}
}
async function collect(body,{maxBytes,signal}){
  if(signal?.aborted)throw fail('cancelled');
  const chunks=[];let total=0;
  const add=chunk=>{
    const bytes=toBytes(chunk);
    total+=bytes.length;
    if(total>maxBytes)throw fail('stream_too_large');
    chunks.push(bytes);
  };
  if(typeof body==='string'||isBytes(body))add(body);
  else if(body&&typeof body[Symbol.asyncIterator]==='function'){
    // Abort must settle even while a read is pending; then release the source.
    const iterator=body[Symbol.asyncIterator]();
    let onAbort;const aborted=new Promise((_,reject)=>{onAbort=()=>reject(fail('cancelled'));});aborted.catch(()=>{});
    signal?.addEventListener('abort',onAbort,{once:true});
    try{
      while(true){
        if(signal?.aborted)throw fail('cancelled');
        const step=await Promise.race([iterator.next(),aborted]);
        if(signal?.aborted)throw fail('cancelled');
        if(!step||typeof step!=='object')throw fail('invalid_stream');
        if(step.done)break;
        add(step.value);
      }
    }catch(e){try{void Promise.resolve(iterator.return?.()).catch(()=>{});}catch{/* Best effort source release. */}throw e;}
    finally{signal?.removeEventListener('abort',onAbort);}
  }else throw fail('invalid_stream');
  if(total===0)throw fail('empty_stream');
  return Buffer.concat(chunks,total);
}
function parseSseEvents(text,{maxEventBytes,maxEvents}){
  const lines=text.split(/\r\n|\r|\n/);
  const events=[];let data=[],eventName=null,eventBytes=0;
  const dispatch=()=>{
    if(data.length===0&&eventName===null)return;
    if(data.length===0)throw fail('missing_event_data');
    if(events.length>=maxEvents)throw fail('too_many_events');
    events.push({event:eventName,data:data.join('\n')});
    data=[];eventName=null;eventBytes=0;
  };
  for(const line of lines){
    if(line===''){dispatch();continue;}
    if(line.startsWith(':'))continue;
    const colon=line.indexOf(':');
    const field=colon<0?line:line.slice(0,colon);
    let value=colon<0?'':line.slice(colon+1);
    if(value.startsWith(' '))value=value.slice(1);
    if(field==='data'){
      eventBytes+=Buffer.byteLength(value,'utf8')+(data.length?1:0);
      if(eventBytes>maxEventBytes)throw fail('event_too_large');
      data.push(value);
    }else if(field==='event')eventName=value;
    else if(field==='id'||field==='retry')continue;
    else throw fail('malformed_sse_field');
  }
  if(data.length!==0||eventName!==null)throw fail('truncated_sse_event');
  return events;
}
function parseJsonData(data){
  try{const value=parseStrictJson(data);if(!value||typeof value!=='object'||Array.isArray(value))throw 0;return value;}
  catch{throw fail('invalid_event_json');}
}
function parseOpenAiCompatible(events){
  const out=[];let terminated=false,eventCount=0;
  for(const item of events){
    if(item.data==='[DONE]'){
      if(terminated)throw fail('duplicate_termination');
      terminated=true;eventCount++;continue;
    }
    if(terminated)throw fail('trailing_content');
    out.push(parseJsonData(item.data));
  }
  if(!terminated)throw fail('missing_termination');
  return out;
}
function parseAnthropic(events){
  const out=[];let terminated=false;
  for(const item of events){
    if(terminated)throw fail(item.event==='message_stop'?'duplicate_termination':'trailing_content');
    const value=parseJsonData(item.data);
    if(item.event&&value.type&&item.event!==value.type)throw fail('event_type_mismatch');
    if(item.event==='message_stop'||value.type==='message_stop'){
      if(terminated)throw fail('duplicate_termination');
      terminated=true;out.push(value);continue;
    }
    out.push(value);
  }
  if(!terminated)throw fail('missing_termination');
  return out;
}
function geminiFinished(value){
  return Array.isArray(value.candidates)&&value.candidates.some(c=>c&&typeof c==='object'&&typeof c.finishReason==='string'&&c.finishReason&&c.finishReason!=='FINISH_REASON_UNSPECIFIED');
}
function parseGemini(events){
  const out=[];let terminated=false;
  for(const item of events){
    if(terminated)throw fail(geminiFinished(parseJsonData(item.data))?'duplicate_termination':'trailing_content');
    const value=parseJsonData(item.data);
    if(geminiFinished(value))terminated=true;
    out.push(value);
  }
  if(!terminated)throw fail('missing_termination');
  return out;
}
function parseOllama(text,{maxEventBytes,maxEvents}){
  const out=[];let terminated=false,eventCount=0;
  for(const line of text.split(/\r\n|\r|\n/)){
    if(line.trim()==='')continue;
    if(Buffer.byteLength(line,'utf8')>maxEventBytes)throw fail('event_too_large');
    if(++eventCount>maxEvents)throw fail('too_many_events');
    if(terminated)throw fail('trailing_content');
    let value;
    try{value=parseStrictJson(line);if(!value||typeof value!=='object'||Array.isArray(value))throw 0;}
    catch{throw fail('invalid_event_json');}
    if(value.done===true){terminated=true;out.push(value);continue;}
    if(value.done!==undefined&&value.done!==false)throw fail('invalid_event_json');
    out.push(value);
  }
  if(!terminated)throw fail('missing_termination');
  return out;
}
export function parseProviderBytes(bytes,rawOptions={}){
  const opts=options(rawOptions);
  if(!isBytes(bytes))throw fail('invalid_stream');
  if(signalAborted(opts.signal))throw fail('cancelled');
  if(bytes.length===0)throw fail('empty_stream');
  if(bytes.length>opts.maxBytes)throw fail('stream_too_large');
  const text=decodeUtf8(bytes);
  return finalize(text,opts,bytes.length);
}
function signalAborted(signal){return Boolean(signal&&signal.aborted);}
function finalize(text,opts,byteLength){
  if(opts.protocol==='ollama'){
    const events=parseOllama(text,opts);
    return {protocol:opts.protocol,terminated:true,bytes:byteLength,eventCount:events.length,events};
  }
  const raw=parseSseEvents(text,opts);
  const events=opts.protocol==='anthropic'?parseAnthropic(raw):opts.protocol==='gemini'?parseGemini(raw):parseOpenAiCompatible(raw);
  return {protocol:opts.protocol,terminated:true,bytes:byteLength,eventCount:raw.length,events};
}
export async function parseProviderStream(body,rawOptions={}){
  const opts=options(rawOptions);
  const bytes=await collect(body,opts);
  return parseProviderBytes(bytes,rawOptions);
}

