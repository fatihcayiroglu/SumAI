// Bound retained input storage independently of stdin fragmentation.
// The caller supplies its existing byte limit and public overflow error.
export async function readInputBytes(stream,maxBytes,overflow){
  if(!Number.isSafeInteger(maxBytes)||maxBytes<1||typeof overflow!=='function')throw new TypeError('invalid_input_reader');
  let buffer=Buffer.alloc(0),used=0;
  for await(const chunk of stream){
    if(!(chunk instanceof Uint8Array))throw new TypeError('invalid_input_chunk');
    const next=used+chunk.byteLength;
    if(next>maxBytes)throw overflow();
    if(next>buffer.length){
      const grown=Buffer.alloc(Math.min(maxBytes,Math.max(4096,buffer.length*2,next)));
      buffer.copy(grown,0,0,used);buffer=grown;
    }
    buffer.set(chunk,used);used=next;
  }
  return buffer.subarray(0,used);
}
