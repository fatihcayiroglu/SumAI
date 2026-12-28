// Safe JSON Schema subset for deterministic response checks (RC87). Pure and bounded:
// no $ref, no remote schemas, no regular expressions (pattern/format are refused rather
// than run, so no backtracking cost), and validation only descends where the schema itself
// describes structure, so its work is bounded by schema size times data size.
const fail=()=>Object.assign(new Error('invalid_check'),{code:'invalid_check'});
const object=x=>x!==null&&typeof x==='object'&&!Array.isArray(x);
const TYPES=['string','number','integer','boolean','null','object','array'];
const KEYWORDS=['type','properties','required','additionalProperties','items','minItems','maxItems','enum','const','minimum','maximum','minLength','maxLength'];
const primitive=x=>x===null||typeof x==='string'&&x.length<=1000||typeof x==='boolean'||typeof x==='number'&&Number.isFinite(x);
const count=n=>Number.isSafeInteger(n)&&n>=0&&n<=1000000;
export function validateSchema(schema){
  let nodes=0;
  const walk=(s,depth)=>{
    if(++nodes>500||depth>16||!object(s)||Object.keys(s).some(k=>!KEYWORDS.includes(k)))throw fail();
    const out={};
    if(s.type!==undefined){
      const t=Array.isArray(s.type)?s.type:[s.type];
      if(t.length<1||t.length>TYPES.length||t.some(x=>!TYPES.includes(x))||new Set(t).size!==t.length)throw fail();
      out.type=t;
    }
    if(s.properties!==undefined){
      if(!object(s.properties)||Object.keys(s.properties).length>100)throw fail();
      out.properties=Object.fromEntries(Object.entries(s.properties).map(([k,v])=>[k,walk(v,depth+1)]));
    }
    if(s.required!==undefined){
      if(!Array.isArray(s.required)||s.required.length>100||s.required.some(k=>typeof k!=='string')||new Set(s.required).size!==s.required.length)throw fail();
      out.required=[...s.required];
    }
    if(s.additionalProperties!==undefined){if(typeof s.additionalProperties!=='boolean')throw fail();out.additionalProperties=s.additionalProperties;}
    if(s.items!==undefined)out.items=walk(s.items,depth+1);
    for(const k of ['minItems','maxItems','minLength','maxLength'])if(s[k]!==undefined){if(!count(s[k]))throw fail();out[k]=s[k];}
    for(const k of ['minimum','maximum'])if(s[k]!==undefined){if(typeof s[k]!=='number'||!Number.isFinite(s[k]))throw fail();out[k]=s[k];}
    if(s.enum!==undefined){if(!Array.isArray(s.enum)||s.enum.length<1||s.enum.length>100||!s.enum.every(primitive))throw fail();out.enum=[...s.enum];}
    if(s.const!==undefined){if(!primitive(s.const))throw fail();out.const=s.const;}
    return out;
  };
  return walk(schema,0);
}
const typeOf=v=>v===null?'null':Array.isArray(v)?'array':typeof v;
function length(s){let n=0;for(const _ of s)n++;return n;}
// Returns null when valid, or the JSON path and keyword of the first violation.
export function checkSchema(value,schema){
  const at=(path,keyword)=>({path,keyword});
  const walk=(v,s,path)=>{
    const t=typeOf(v);
    if(s.type&&!s.type.some(x=>x===t||x==='integer'&&t==='number'&&Number.isInteger(v)||x==='number'&&t==='number'))return at(path,'type');
    if(s.const!==undefined&&v!==s.const)return at(path,'const');
    if(s.enum&&!s.enum.some(e=>e===v))return at(path,'enum');
    if(t==='number'){if(s.minimum!==undefined&&v<s.minimum)return at(path,'minimum');if(s.maximum!==undefined&&v>s.maximum)return at(path,'maximum');}
    if(t==='string'){const n=length(v);if(s.minLength!==undefined&&n<s.minLength)return at(path,'minLength');if(s.maxLength!==undefined&&n>s.maxLength)return at(path,'maxLength');}
    if(t==='array'){
      if(s.minItems!==undefined&&v.length<s.minItems)return at(path,'minItems');
      if(s.maxItems!==undefined&&v.length>s.maxItems)return at(path,'maxItems');
      if(s.items)for(let i=0;i<v.length;i++){const e=walk(v[i],s.items,path+'['+i+']');if(e)return e;}
    }
    if(t==='object'){
      for(const k of s.required??[])if(!Object.hasOwn(v,k))return at(path+'.'+k,'required');
      for(const k of Object.keys(v)){
        if(s.properties&&Object.hasOwn(s.properties,k)){const e=walk(v[k],s.properties[k],path+'.'+k);if(e)return e;}
        else if(s.additionalProperties===false)return at(path+'.'+k,'additionalProperties');
      }
    }
    return null;
  };
  return walk(value,schema,'$');
}
