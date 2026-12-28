// Read only declared metric fields; do not invoke ordinary accessors or inspect
// discarded prompt/answer data. Same-process hostile proxies are not isolated.
export function metricFields(value,keys,fail,{exact=false}={}){
  if(!value||typeof value!=='object'||Array.isArray(value))throw fail();
  const proto=Object.getPrototypeOf(value);
  if(proto!==Object.prototype&&proto!==null)throw fail();
  if(exact&&Reflect.ownKeys(value).some(k=>!keys.includes(k)))throw fail();
  const out={};
  for(const key of keys){
    const d=Object.getOwnPropertyDescriptor(value,key);
    if(!d){if(key in value)throw fail();continue;}
    if(!d.enumerable||!Object.hasOwn(d,'value'))throw fail();
    out[key]=d.value;
  }
  return out;
}
export function metricArray(value,min,max,fail){
  if(!Array.isArray(value)||Object.getPrototypeOf(value)!==Array.prototype||value.length<min||value.length>max)throw fail();
  const out=[];
  if(Reflect.ownKeys(value).length!==value.length+1)throw fail();
  for(let i=0;i<value.length;i++){
    const d=Object.getOwnPropertyDescriptor(value,String(i));
    if(!d||!d.enumerable||!Object.hasOwn(d,'value'))throw fail();
    out.push(d.value);
  }
  return out;
}
export function metricRun(value,fail){
  const {results}=metricFields(value,['results'],fail);
  return {results:metricArray(results,1,6,fail).map(value=>{
    const r=metricFields(value,['provider','model','status'],fail);
    if(r.status!=='not_called')Object.assign(r,metricFields(value,['latencyMs'],fail));
    if(r.status==='ok'){
      Object.assign(r,metricFields(value,['finish','verification'],fail));
      if(r.verification!=null)r.verification=metricFields(r.verification,['kind','passed'],fail);
    }
    return r;
  })};
}
