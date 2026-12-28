// Do not turn getters or inherited fields into approval-bearing data during cloning.
export function explicitlyTrue(object,key){
  const d=Object.getOwnPropertyDescriptor(object,key);
  return !!d&&d.enumerable&&Object.hasOwn(d,'value')&&d.value===true;
}
export function snapshotRequest(input,code){
  const invalid=()=>{throw Object.assign(new Error(code),{code});};
  const active=new Set();let visited=0;
  function copy(value,depth){
    if(++visited>100000||depth>64)invalid();
    if(value===null||['string','number','boolean','undefined'].includes(typeof value))return value;
    if(typeof value!=='object'||active.has(value))invalid();
    const array=Array.isArray(value),proto=Object.getPrototypeOf(value);
    if(array?proto!==Array.prototype:proto!==Object.prototype&&proto!==null)invalid();
    if(array&&value.length>100000)invalid();
    active.add(value);
    const out=array?new Array(value.length):Object.create(null);
    for(const key of Reflect.ownKeys(value)){
      if(array&&key==='length')continue;
      const d=Object.getOwnPropertyDescriptor(value,key);
      if(typeof key!=='string'||!d||!d.enumerable||!Object.hasOwn(d,'value'))invalid();
      if(array&&(!/^(0|[1-9][0-9]*)$/.test(key)||Number(key)>=value.length))invalid();
      Object.defineProperty(out,key,{value:copy(d.value,depth+1),enumerable:true,writable:true,configurable:true});
    }
    active.delete(value);return out;
  }
  return copy(input,0);
}

// Snapshot each declared root field without invoking accessors; retain public field errors.
export function snapshotFields(input,codes,invalid,unknown=invalid){
  const reject=code=>{throw Object.assign(new Error(code),{code});};
  if(!input||typeof input!=='object'||Array.isArray(input))reject(invalid);
  const proto=Object.getPrototypeOf(input);
  if(proto!==Object.prototype&&proto!==null){
    for(const key of Object.keys(codes))if(!Object.hasOwn(input,key)&&key in input)reject(codes[key]);
    reject(invalid);
  }
  const out=Object.create(null);
  for(const key of Reflect.ownKeys(input)){
    if(typeof key!=='string'||!Object.hasOwn(codes,key))reject(unknown);
    const d=Object.getOwnPropertyDescriptor(input,key);
    if(!d||!d.enumerable||!Object.hasOwn(d,'value'))reject(codes[key]);
    out[key]=snapshotRequest(d.value,codes[key]);
  }
  return out;
}

// Environment is a configuration trust boundary: copy own enumerable data only.
// Never invoke getters or observe inherited/prototype-polluted properties.
export function snapshotEnv(env){
  const out=Object.create(null);
  if(!env||typeof env!=='object')return out;
  for(const key of Object.keys(env)){
    const d=Object.getOwnPropertyDescriptor(env,key);
    if(d&&d.enumerable&&Object.hasOwn(d,'value'))out[key]=d.value;
  }
  return out;
}