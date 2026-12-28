// Bound retained response storage independently of stream fragmentation.
// Zero-filled backing storage; the returned view is limited to received bytes.
const fail=code=>Object.assign(new Error(code),{code});
export const MAX_RESPONSE_BYTES=2_000_000;
export async function readResponseBytes(response,signal){
  if(!response.body)throw fail('empty_body');
  const reader=response.body.getReader();
  let buffer=Buffer.alloc(0),used=0,reads=0,emptyReads=0;
  const cancel=()=>{void reader.cancel().catch(()=>{});};
  try{
    signal?.throwIfAborted();
    signal?.addEventListener('abort',cancel,{once:true});
    while(true){
      // Yield before reading the next chunk, never while holding an uncopied producer buffer.
      if(reads>0&&reads%256===0){await new Promise(resolve=>setImmediate(resolve));signal?.throwIfAborted();}
      const {done,value}=await reader.read();
      signal?.throwIfAborted();
      if(done)break;
      if(!(value instanceof Uint8Array))throw fail('invalid_json');
      reads++;
      // A source that repeatedly emits no bytes makes no progress.
      if(value.byteLength===0){if(++emptyReads>1024)throw fail('invalid_json');continue;}
      emptyReads=0;
      const next=used+value.byteLength;
      if(next>MAX_RESPONSE_BYTES)throw fail('response_too_large');
      if(next>buffer.length){
        const grown=Buffer.alloc(Math.min(MAX_RESPONSE_BYTES,Math.max(4096,buffer.length*2,next)));
        buffer.copy(grown,0,0,used);
        buffer=grown;
      }
      buffer.set(value,used);
      used=next;
    }
    return buffer.subarray(0,used);
  }catch(e){cancel();throw e;}
  finally{signal?.removeEventListener('abort',cancel);reader.releaseLock();}
}
