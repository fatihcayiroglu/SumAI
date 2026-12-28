import {snapshotFields,snapshotEnv} from './request-data.mjs';
import {hasDenseEntries} from './dense-array.mjs';
import {readInputBytes} from './input-body.mjs';
import {cloudFetch} from './cloud-network.mjs';
import {localFetch} from './local-network.mjs';
import {PROVIDERS as PROVIDER_CATALOG,isLocalProvider} from './providers.mjs';
import {readResponseBytes} from './response-body.mjs';
import {containsCredential} from './credentials.mjs';
import {sumCosts,usageCosts} from './estimate.mjs';
import {isComplete,isTruncated} from './completion.mjs';
import {parseStrictJson} from './strict-json.mjs';
import {performance} from 'node:perf_hooks';
import {customEndpoint} from './custom.mjs';
import {customFetch} from './network.mjs';
import {pathToFileURL} from 'node:url';
import {validateCheck, verify, similarityMatrix, characterCount} from './verify.mjs';
import {route} from './route.mjs';
import {packContext,assumedPromptTokens} from './context-budget.mjs';
import {validateLimits,breaker} from './policy.mjs';
import {validateRecovery,recoveryGate} from './recovery.mjs';
import {reviewPacket,failureCategory,retryAfterSeconds} from './review.mjs';
import {validateRetry,plannedAttempts,executeWithRetry,sleep as abortableSleep} from './resilience.mjs';
import {isMainModule} from './main-module.mjs';
import {validatePrivacyPolicy,admitTargets} from './privacy-policy.mjs';
import {validatePricingOptions,lookupPrice,categoryCost,PRICING_DISCLAIMER} from './pricing.mjs';

// Executable transports come from the single capability catalog. Agensi is omitted
// until an officially documented connector is available; it can still participate
// in capability-aware target selection, never in an invented HTTP call.
const PROVIDERS = Object.freeze(Object.fromEntries(Object.values(PROVIDER_CATALOG)
  .filter(p=>p.mode!=='agensi')
  .map(p=>[p.id,{
    ...(p.endpoint!==null?{url:p.endpoint}:{}),
    ...(p.keyEnv?{key:p.keyEnv}:{}),
    ...(p.modelEnv?{model:p.modelEnv}:{}),
    kind:p.kind
  }])));
const LOCAL_IDS=new Set(Object.keys(PROVIDER_CATALOG).filter(isLocalProvider));
const fail=(code)=>Object.assign(new Error(code),{code});
const int=(n,min,max)=>Number.isInteger(n)&&n>=min&&n<=max;
const ownData=d=>d!==undefined&&d.enumerable&&Object.hasOwn(d,'value');
export function validate(input, env=process.env, {now=Date.now}={}) {
  env=snapshotEnv(env);
  input=snapshotFields(input,{prompt:'invalid_prompt',targets:'invalid_providers',providers:'invalid_providers',allowCloud:'cloud_consent_required',maxTokens:'invalid_limits',timeoutMs:'invalid_limits',check:'invalid_check',mode:'invalid_mode',maxCloudCalls:'cloud_call_limit',estimatedBudgetUsd:'invalid_budget',rates:'invalid_rates',routing:'invalid_routing',maxConcurrency:'invalid_concurrency',maxTotalCalls:'invalid_total_limits',maxTotalOutputTokens:'invalid_total_limits',circuitBreaker:'invalid_circuit_breaker',recovery:'invalid_recovery',retry:'invalid_retry',privacy:'invalid_privacy_policy',pricing:'invalid_pricing',context:'invalid_context_budget'},'invalid_input','unknown_input_field');
  if(!input || typeof input!=='object' || Array.isArray(input)) throw fail('invalid_input');
  if(Object.keys(input).some(k=>!['prompt','targets','providers','allowCloud','maxTokens','timeoutMs','check','mode','maxCloudCalls','estimatedBudgetUsd','rates','routing','maxConcurrency','maxTotalCalls','maxTotalOutputTokens','circuitBreaker','recovery','retry','privacy','pricing','context'].includes(k)))throw fail('unknown_input_field');
  if(typeof input.prompt!=='string'||!input.prompt.trim()||input.prompt.length>24000) throw fail('invalid_prompt');
  const multi=Object.hasOwn(input,'targets');
  if(multi&&Object.hasOwn(input,'providers')) throw fail('ambiguous_targets');
  const validId=x=>typeof x==='string'&&/^[a-z][a-z0-9_-]{0,39}$/.test(x);
  const validProvider=x=>typeof x==='string'&&Object.hasOwn(PROVIDERS,x);
  const targets=multi?input.targets:Array.isArray(input.providers)&&input.providers.length<=6&&hasDenseEntries(input.providers)?input.providers.map(provider=>({id:provider,provider})):null;
  if(!Array.isArray(targets)||targets.length<1||targets.length>6||!hasDenseEntries(targets)||targets.some(t=>!t||typeof t!=='object'||Array.isArray(t)||Object.keys(t).some(k=>!['id','provider','model'].includes(k))||!validId(t.id)||!validProvider(t.provider)||(multi&&typeof t.model!=='string'))||new Set(targets.map(t=>t.id)).size!==targets.length) throw fail('invalid_providers');
  const cloudConsent=Object.getOwnPropertyDescriptor(input,'allowCloud');
  if(targets.some(t=>!LOCAL_IDS.has(t.provider))&&(!ownData(cloudConsent)||cloudConsent.value!==true)) throw fail('cloud_consent_required');
  const maxTokens=(input.maxTokens===undefined?512:input.maxTokens), timeoutMs=(input.timeoutMs===undefined?30000:input.timeoutMs);
  if(!int(maxTokens,1,2048)||!int(timeoutMs,100,120000)) throw fail('invalid_limits');
  const retry=validateRetry(input.retry,targets.length);
  const limits=validateLimits(input,plannedAttempts(targets.length,retry),maxTokens);
  const check=validateCheck(input.check);
  const configs=targets.map(t=>{
    const id=t.provider,p=PROVIDERS[id], model=multi?t.model:env[p.model];
    if(typeof model!=='string'||! /^[a-zA-Z0-9][a-zA-Z0-9_.:/-]{0,127}$/.test(model)||model.includes('..')) throw fail('missing_or_invalid_model_'+id);
    if(p.kind==='gemini'&& !/^[a-zA-Z0-9][a-zA-Z0-9_.-]{0,127}$/.test(model)) throw fail('invalid_gemini_model');
    const key=p.key?env[p.key]:undefined;
    if(p.key&&(!key||typeof key!=='string'||key.length>8192||/[^\x21-\x7e]/.test(key))) throw fail('missing_or_invalid_key_'+id);
    return {...p,...(id==='custom'?{url:customEndpoint(env)}:{}),id,targetId:t.id,model,key};
  });
  // Include unused known provider credentials: a local or different cloud target must not receive them.
  const knownKeys=Object.values(PROVIDERS).map(p=>p.key&&env[p.key]).filter(k=>typeof k==='string'&&k.length>0);
  if(containsCredential(input.prompt,knownKeys)||knownKeys.some(key=>configs.flatMap(q=>[q.model,q.targetId,...(q.id==='custom'?[q.url]:[])]).some(v=>v.includes(key))))throw fail('credential_in_input');
  if(check?.kind==='exact-text'&&check.accepted.some(answer=>containsCredential(answer,knownKeys)))throw fail('credential_in_input');
  if(configs.some(p=>p.id==='custom'&&Object.entries(PROVIDERS).some(([id,q])=>id!=='custom'&&q.key&&env[q.key]===p.key)))throw fail('custom_key_reuse');
  if(new Set(configs.map(p=>JSON.stringify([p.id,p.model]))).size!==configs.length) throw fail('duplicate_model');
  // RC87: privacy admission covers every approved target before routing, so fallback order,
  // retries and recovery can only ever reach admitted targets.
  const nowMs=input.privacy!==undefined||input.pricing!==undefined||input.routing?.evidenceTimeline!==undefined||input.routing?.performancePolicy!==undefined||input.recovery!==undefined?now():null;
  const privacy=admitTargets(validatePrivacyPolicy(input.privacy),configs.map(p=>({targetId:p.targetId,provider:p.id})),nowMs);
  const mode=(input.mode===undefined?'parallel':input.mode);
  if(!['parallel','fallback'].includes(mode)) throw fail('invalid_mode');
  const cloudTargets=configs.filter(p=>p.key).length;
  const retryFactor=retry?.maxAttempts??1;
  const cloudCount=cloudTargets*retryFactor;
  const maxCloudCalls=(input.maxCloudCalls===undefined?cloudTargets:input.maxCloudCalls);
  if(!int(maxCloudCalls,0,6)||cloudCount>maxCloudCalls) throw fail('cloud_call_limit');
  // Buyer-supplied price estimates only; no claim of a provider-enforced dollar cap.
  const budget=input.estimatedBudgetUsd;
  if(budget!==undefined && (typeof budget!=='number'||!Number.isFinite(budget)||budget<0||budget>1000)) throw fail('invalid_budget');
  // RC87: a versioned offline price catalog is an alternative to per-request rates, never both.
  if(input.pricing!==undefined&&input.rates!==undefined)throw fail('ambiguous_pricing');
  const pricing=validatePricingOptions(input.pricing,Object.keys(PROVIDERS));
  const priceEntries={},pricingTargets=[];
  if(pricing){
    for(const p of configs){
      if(!p.key)continue;
      const found=lookupPrice(pricing,p.id,p.model,nowMs);
      if(found.status==='invalid_future_retrieval')throw fail('invalid_pricing_catalog');
      if(found.status==='stale'&&pricing.onStale==='refuse')throw Object.assign(fail('pricing_stale'),{targetId:p.targetId});
      if(found.status==='priced')priceEntries[p.targetId]=found.entry;
      pricingTargets.push({targetId:p.targetId,status:found.status,...(found.entry?{effectiveFrom:found.entry.effectiveFrom,retrievedAt:found.entry.retrievedAt,source:{...found.entry.source}}:{})});
    }
  }
  const suppliedRates=pricing?Object.fromEntries(Object.entries(priceEntries).map(([id,e])=>[id,{inputUsdPerMillion:e.rates.inputUsdPerMillion,outputUsdPerMillion:e.rates.outputUsdPerMillion}])):(input.rates===undefined?{}:input.rates);
  if(!suppliedRates||typeof suppliedRates!=='object'||Array.isArray(suppliedRates)) throw fail('invalid_rates');
  const validRate=x=>typeof x==='number'&&Number.isFinite(x)&&x>=0&&x<=100000;
  const fields=['inputUsdPerMillion','outputUsdPerMillion'];
  const entries=[];
  // Validate and snapshot the same explicit own data fields used by both cost paths.
  for(const id of Reflect.ownKeys(suppliedRates)) {
    const entry=Object.getOwnPropertyDescriptor(suppliedRates,id);
    if(typeof id!=='string'||!configs.some(p=>p.targetId===id&&p.key)||!ownData(entry))throw fail('invalid_rates');
    const rate=entry.value;
    if(!rate||typeof rate!=='object'||Array.isArray(rate)||Reflect.ownKeys(rate).length!==fields.length)throw fail('invalid_rates');
    const descriptors=Object.getOwnPropertyDescriptors(rate);
    if(fields.some(k=>!Object.hasOwn(descriptors,k)||!ownData(descriptors[k])||!validRate(descriptors[k].value)))throw fail('invalid_rates');
    entries.push([id,Object.fromEntries(fields.map(k=>[k,descriptors[k].value]))]);
  }
  const rates=Object.fromEntries(entries);
  const packed=input.context===undefined?null:packContext(input.prompt,input.context,configs,maxTokens,knownKeys);
  const effectivePrompt=packed?packed.prompt:input.prompt;
  const assumedInputTokens=assumedPromptTokens(effectivePrompt);
  const cost=p=>p.key?(Object.hasOwn(rates,p.targetId)?usageCosts(assumedInputTokens,maxTokens,rates[p.targetId]):null):[];
  const costs=configs.map(cost);
  const plannedCosts=costs.map(terms=>terms===null?null:terms.map(term=>({n:term.n*BigInt(retryFactor),scale:term.scale})));
  const estimates=configs.map((p,i)=>({provider:p.id,targetId:p.targetId,model:p.model,estimatedUsd:costs[i]===null?null:sumCosts(costs[i]).value,...(retry?{maxAttempts:retryFactor,worstCaseUsd:plannedCosts[i]===null?null:sumCosts(plannedCosts[i]).value}:{})}));
  const amounts=plannedCosts.some(x=>x===null)?null:plannedCosts.flat();
  const total=amounts===null?null:sumCosts(amounts,budget);
  const plannedUsd=total?.value??null;
  if(budget!==undefined&&(total===null||total.exceeds)) throw fail(plannedUsd===null?'missing_price_estimate':'estimated_budget_exceeded');
  const routing=route(configs,costs,input.routing,{prompt:effectivePrompt,mode,check,retry,nowMs,knownKeys});
  const recovery=validateRecovery(input.recovery,configs,nowMs);
  const maxConcurrency=(input.maxConcurrency===undefined?configs.length:input.maxConcurrency);
  if(!int(maxConcurrency,1,6))throw fail('invalid_concurrency');
  const pricingSummary=pricing?{catalogVersion:pricing.catalog.catalogVersion,maxAgeDays:pricing.maxAgeDays,onStale:pricing.onStale,targets:pricingTargets,disclaimer:PRICING_DISCLAIMER}:null;
  return {prompt:effectivePrompt,contextSummary:packed?.summary??null,configs:routing.ordered,maxTokens,timeoutMs,mode,assumedInputTokens,estimates,plannedUsd,amounts,rates,cloudCount,check,routingPolicy:routing.policy,task:routing.task,routingSession:routing.session??null,routingDecision:routing.decision??null,cascadeAllowed:routing.cascadeAllowed??null,maxConcurrency,limits,knownKeys,recovery,retry,privacy,pricing:pricingSummary,priceEntries};
}
function request(p,prompt,maxTokens){
  const headers={'Content-Type':'application/json'};
  let url=p.url, body;
  const messages=[{role:'user',content:prompt}];
  if(p.kind==='gemini'){
    url+=encodeURIComponent(p.model)+':generateContent'; headers['x-goog-api-key']=p.key;
    body={contents:[{role:'user',parts:[{text:prompt}]}],generationConfig:{maxOutputTokens:maxTokens}};
  }else if(p.kind==='anthropic'){
    headers['x-api-key']=p.key; headers['anthropic-version']='2023-06-01'; body={model:p.model,messages,max_tokens:maxTokens};
  }else if(p.kind==='ollama'){
    body={model:p.model,messages,stream:false,options:{num_predict:maxTokens}};
  }else{
    if(p.key)headers.Authorization='Bearer '+p.key;
    body={model:p.model,messages,[p.kind==='openai'?'max_completion_tokens':'max_tokens']:maxTokens};
  }
  return {url,headers,body};
}
// The requests ask for one assistant response. Reject ambiguous or contradictory envelopes.
const record=x=>x!==null&&typeof x==='object'&&!Array.isArray(x);
function validateEnvelope(p,d){
  const bad=()=>{throw fail('invalid_response_shape');};
  const role=(m,expected)=>{if(m?.role!==undefined&&m.role!==expected)bad();};
  const tools=m=>{if(m?.tool_calls!==undefined&&m.tool_calls!==null&&!Array.isArray(m.tool_calls))bad();};
  if(p.kind==='gemini'){
    if(d.candidates!==undefined&&(!Array.isArray(d.candidates)||d.candidates.length>1))bad();
    const c=d.candidates?.[0];if(c!==undefined&&!record(c))bad();
    if(c?.content!==undefined&&!record(c.content))bad();
    role(c?.content,'model');
    if(c?.content?.parts!==undefined&&(!Array.isArray(c.content.parts)||c.content.parts.some(x=>!record(x)||x.text!==undefined&&typeof x.text!=='string'||x.thought!==undefined&&typeof x.thought!=='boolean')))bad();
  }else if(p.kind==='anthropic'){
    role(d,'assistant');
    if(d.content!==undefined&&(!Array.isArray(d.content)||d.content.some(x=>!record(x)||typeof x.type!=='string'||x.type==='text'&&typeof x.text!=='string')))bad();
  }else if(p.kind==='ollama'){
    if(d.message!==undefined&&!record(d.message))bad();role(d.message,'assistant');tools(d.message);
  }else{
    if(d.choices!==undefined&&(!Array.isArray(d.choices)||d.choices.length>1))bad();
    const c=d.choices?.[0];if(c!==undefined&&!record(c))bad();
    if(c?.message!==undefined&&!record(c.message))bad();role(c?.message,'assistant');tools(c?.message);
  }
}
// Normalize completion only against the protocol actually used. Never interpret a tool request as a finished text answer.
function extract(p,d){
  if(p.kind==='gemini'){
    const c=d?.candidates?.[0],parts=c?.content?.parts;
    const blocked=Boolean(d?.promptFeedback?.blockReason&&d.promptFeedback.blockReason!=='BLOCK_REASON_UNSPECIFIED');
    const tool=Array.isArray(parts)&&parts.some(x=>x?.functionCall||x?.functionResponse||x?.executableCode||x?.codeExecutionResult);
    return {text:Array.isArray(parts)?parts.filter(x=>x&&!x.thought&&typeof x.text==='string').map(x=>x.text).join('\n'):undefined,finish:blocked?'blocked':tool?'tool_calls':c?.finishReason,usage:d?.usageMetadata};
  }
  if(p.kind==='anthropic'){
    const parts=d?.content,tool=Array.isArray(parts)&&parts.some(x=>['tool_use','server_tool_use'].includes(x?.type));
    return {text:Array.isArray(parts)?parts.filter(x=>x?.type==='text'&&typeof x.text==='string').map(x=>x.text).join('\n'):undefined,finish:tool?'tool_calls':d?.stop_reason,usage:d?.usage};
  }
  if(p.kind==='ollama')return {text:d?.message?.content,finish:d?.done!==true?'incomplete':d?.message?.tool_calls?.length?'tool_calls':d?.done_reason,usage:{input_tokens:d?.prompt_eval_count,output_tokens:d?.eval_count}};
  const c=d?.choices?.[0],m=c?.message;
  return {text:m?.content,finish:m?.tool_calls?.length||m?.function_call?'tool_calls':m?.refusal?'refusal':c?.finish_reason,usage:d?.usage};
}
const count=n=>Number.isSafeInteger(n)&&n>=0?n:null;
// Only known two-rate text accounting is eligible for an observed estimate.
// Missing optional detail is supported; explicit malformed or nonzero unsupported detail is not.
function knownDetails(value,allowed){
  return value===undefined||record(value)&&Object.entries(value).every(([k,v])=>allowed.includes(k)?count(v)!==null:v===0);
}
function textModalities(value,limit){
  if(value===undefined)return true;
  return Array.isArray(value)&&value.every(x=>record(x)&&x.modality==='TEXT'&&count(x.tokenCount)!==null&&Object.keys(x).every(k=>['modality','tokenCount'].includes(k)))&&value.length<=1&&limit!==null&&value.reduce((a,x)=>a+x.tokenCount,0)<=limit;
}
function safeUsage(u,kind){
  if(kind==='gemini'){
    const inputTokens=count(u?.promptTokenCount),candidateTokens=count(u?.candidatesTokenCount),thoughtTokens=u?.thoughtsTokenCount===undefined?0:count(u.thoughtsTokenCount);
    const toolTokens=u?.toolUsePromptTokenCount===undefined?0:count(u.toolUsePromptTokenCount);
    const cachedTokens=u?.cachedContentTokenCount===undefined?0:count(u.cachedContentTokenCount);
    const outputTokens=candidateTokens!==null&&thoughtTokens!==null?count(candidateTokens+thoughtTokens):null;
    const total=count(u?.totalTokenCount);
    // Unknown or unexplained token categories must not produce an apparently complete cost estimate.
    const accounted=inputTokens!==null&&outputTokens!==null&&toolTokens===0&&cachedTokens===0&&(u?.totalTokenCount===undefined||(total!==null&&total===inputTokens+outputTokens))&&textModalities(u?.promptTokensDetails,inputTokens)&&textModalities(u?.candidatesTokensDetails,candidateTokens)&&textModalities(u?.cacheTokensDetails,0)&&textModalities(u?.toolUsePromptTokensDetails,0);
    // RC87: cached prompt tokens are a priced subset of promptTokenCount; tool-use prompt
    // tokens and non-text modalities stay unsupported.
    const categorized=inputTokens!==null&&outputTokens!==null&&toolTokens===0&&cachedTokens!==null&&cachedTokens<=inputTokens&&(u?.totalTokenCount===undefined||(total!==null&&total===inputTokens+outputTokens))&&textModalities(u?.promptTokensDetails,inputTokens)&&textModalities(u?.candidatesTokensDetails,candidateTokens)&&textModalities(u?.cacheTokensDetails,cachedTokens)&&textModalities(u?.toolUsePromptTokensDetails,0);
    return {inputTokens,outputTokens,candidateTokens,thoughtTokens,accountingComplete:accounted,categories:categorized?{uncachedInput:inputTokens-cachedTokens,cachedInput:cachedTokens,cacheWrite:0,output:outputTokens}:null,reasoningTokens:thoughtTokens};
  }
  if(kind==='anthropic'){
    const inputTokens=count(u?.input_tokens),outputTokens=count(u?.output_tokens);
    const cacheCreationTokens=u?.cache_creation_input_tokens===undefined?0:count(u.cache_creation_input_tokens);
    const cacheReadTokens=u?.cache_read_input_tokens===undefined?0:count(u.cache_read_input_tokens);
    // Cache classes have distinct prices, not represented by the two-rate estimate.
    const accountingComplete=inputTokens!==null&&outputTokens!==null&&cacheCreationTokens===0&&cacheReadTokens===0&&(u?.server_tool_use===undefined||u.server_tool_use===null||record(u.server_tool_use)&&Object.values(u.server_tool_use).every(v=>v===0))&&knownDetails(u?.cache_creation,[]);
    // RC87: cache reads and 5-minute cache writes are priced categories; 1-hour cache writes
    // and server tool use have other prices and stay unsupported.
    const creation=u?.cache_creation;
    const fiveMinuteOnly=creation===undefined||record(creation)&&Object.entries(creation).every(([k,v])=>k==='ephemeral_5m_input_tokens'?count(v)!==null:v===0)&&(creation.ephemeral_5m_input_tokens===undefined||creation.ephemeral_5m_input_tokens===cacheCreationTokens);
    const categorized=inputTokens!==null&&outputTokens!==null&&cacheCreationTokens!==null&&cacheReadTokens!==null&&(u?.server_tool_use===undefined||u.server_tool_use===null||record(u.server_tool_use)&&Object.values(u.server_tool_use).every(v=>v===0))&&fiveMinuteOnly;
    return {inputTokens,outputTokens,cacheCreationTokens,cacheReadTokens,accountingComplete,categories:categorized?{uncachedInput:inputTokens,cachedInput:cacheReadTokens,cacheWrite:cacheCreationTokens,output:outputTokens}:null,reasoningTokens:null};
  }
  const inputTokens=count(kind==='ollama'?u?.input_tokens:u?.prompt_tokens),outputTokens=count(kind==='ollama'?u?.output_tokens:u?.completion_tokens);
  const total=count(u?.total_tokens);
  const cachedTokens=u?.prompt_tokens_details?.cached_tokens===undefined?0:count(u.prompt_tokens_details.cached_tokens);
  const consistent=inputTokens!==null&&outputTokens!==null&&(u?.total_tokens===undefined||(total!==null&&total===inputTokens+outputTokens))&&knownDetails(u?.prompt_tokens_details,['cached_tokens'])&&knownDetails(u?.completion_tokens_details,['reasoning_tokens'])&&(u?.completion_tokens_details?.reasoning_tokens===undefined||count(u.completion_tokens_details.reasoning_tokens)!==null&&outputTokens!==null&&u.completion_tokens_details.reasoning_tokens<=outputTokens);
  const accountingComplete=consistent&&cachedTokens===0;
  // RC87: OpenAI-style cached_tokens are a priced subset of prompt_tokens. A vendor-specific
  // cache-hit field without the standard detail is not interpreted.
  const vendorCache=['prompt_cache_hit_tokens','prompt_cache_miss_tokens'].some(k=>u?.[k]!==undefined&&u[k]!==0);
  const categories=consistent&&cachedTokens!==null&&cachedTokens<=inputTokens&&!vendorCache?{uncachedInput:inputTokens-cachedTokens,cachedInput:cachedTokens,cacheWrite:0,output:outputTokens}:null;
  const reasoningTokens=u?.completion_tokens_details?.reasoning_tokens===undefined?null:count(u.completion_tokens_details.reasoning_tokens);
  return {inputTokens,outputTokens,accountingComplete,categories,reasoningTokens};
}
const FINISH_REASONS={gemini:['STOP','MAX_TOKENS'],anthropic:['end_turn','stop_sequence','max_tokens'],ollama:['stop','length'],openai:['stop','length'],compatible:['stop','length']};
async function limitedJson(res,signal){
  const bytes=await readResponseBytes(res,signal);
  try{return parseStrictJson(new TextDecoder('utf-8',{fatal:true}).decode(bytes));}catch{throw fail('invalid_json');}
}
async function call(p,config,fetcher,{timeoutMs=config.timeoutMs,signal:external}={}){
  const start=performance.now();const elapsed=()=>Math.round(performance.now()-start);
  // A referenced deadline covers even injected transports that ignore abort.
  const controller=new AbortController(),signal=controller.signal;
  const timer=setTimeout(()=>controller.abort(new DOMException('Request deadline exceeded','TimeoutError')),timeoutMs);
  const onExternal=()=>controller.abort(external.reason??new DOMException('Request cancelled','AbortError'));
  if(external){if(external.aborted)onExternal();else external.addEventListener('abort',onExternal,{once:true});}
  let abort, retryHint=null,retryAfterStatus='absent',httpError=null;
  const deadline=new Promise((_,reject)=>{abort=()=>reject(signal.reason);signal.addEventListener('abort',abort,{once:true});});
  void deadline.catch(()=>{}); // Also handle abort before the transport race is created.
  // Timer callbacks may be delayed by synchronous work or a flood of microtasks.
  const checkDeadline=()=>{
    if(!signal.aborted&&performance.now()-start>=timeoutMs)controller.abort(new DOMException('Request deadline exceeded','TimeoutError'));
    signal.throwIfAborted();
  };
  const dispose=r=>{try{void r?.body?.cancel().catch(()=>{});}catch{/* Best effort for external transports. */}};
  try{
    checkDeadline();
    const {url,headers,body}=request(p,config.prompt,config.maxTokens);
    const transport=fetcher===fetch?(p.id==='custom'?customFetch:LOCAL_IDS.has(p.id)?localFetch:(url,options)=>cloudFetch(p.id,url,options)):fetcher;
    const pending=Promise.resolve(transport(url,{method:'POST',headers,body:JSON.stringify(body),signal,redirect:'error'}));
    // A late response from a noncooperative transport must not be exposed.
    void pending.then(r=>{if(signal.aborted)dispose(r);},()=>{});
    const r=await Promise.race([pending,deadline]);
    try{checkDeadline();}catch(e){dispose(r);throw e;}
    let status,ok;
    try{status=r.status;ok=r.ok;}catch{dispose(r);throw fail('invalid_response_shape');}
    if(!Number.isInteger(status)||status<200||status>599||ok!==(status<300)){dispose(r);throw fail('invalid_response_shape');}
    if(!ok){
      // Only an actual consistent HTTP response can establish its status or hint.
      httpError='http_'+status;
      try{
        const raw=r.headers.get('retry-after');
        retryHint=retryAfterSeconds(raw);
        retryAfterStatus=raw===null?'absent':retryHint===null?'unusable':'valid';
      }catch{retryAfterStatus='unusable';}
      finally{dispose(r);}
      checkDeadline();
      throw fail(httpError);
    }
    const data=await limitedJson(r,signal);
    checkDeadline();
    if(!data||typeof data!=='object'||Array.isArray(data)||Object.hasOwn(data,'error'))throw fail('invalid_json');
    validateEnvelope(p,data);
    const result=extract(p,data);
    if(typeof result.text!=='string'||!result.text.trim())throw fail('no_text_response');
    if(result.text.length>100000)throw fail('response_too_large');
    // Reject responses echoing a configured credential rather than exposing it to the agent.
    if(containsCredential(result.text,config.knownKeys)||config.knownKeys.some(key=>typeof result.finish==='string'&&result.finish.includes(key)))throw fail('credential_echo');
    const usage=safeUsage(result.usage,p.kind);
    if(usage.outputTokens!==null&&usage.outputTokens>config.maxTokens)throw fail('reported_output_limit_exceeded');
    const finish=FINISH_REASONS[p.kind].includes(result.finish)||['tool_calls','refusal','blocked','incomplete'].includes(result.finish)?result.finish:null;
    checkDeadline();
    return {provider:p.id,targetId:p.targetId,model:p.model,status:'ok',latencyMs:elapsed(),text:result.text,finish,usage};
  }catch(e){
    // Avoid coercion, exception getters and arbitrary transport-supplied report data.
    let code;try{const d=e==null?null:Object.getOwnPropertyDescriptor(e,'code');if(d&&Object.hasOwn(d,'value')&&typeof d.value==='string')code=d.value;}catch{/* Untrusted exception metadata. */}
    // Recheck elapsed time even if the timer has not yet had an opportunity to run.
    try{checkDeadline();}catch{/* Classification below uses the signal. */}
    const error=signal.aborted?(external?.aborted?'cancelled':'timeout'):httpError??(code&&/^(response_too_large|invalid_json|invalid_response_shape|reported_output_limit_exceeded|empty_body|no_text_response|credential_echo|unsafe_custom_address|unsafe_local_response|unsafe_cloud_response)$/.test(code)?code:'request_failed');
    return {provider:p.id,targetId:p.targetId,model:p.model,status:'error',latencyMs:elapsed(),error,errorCategory:failureCategory(error),retryAfterSeconds:error.startsWith('http_')?retryHint:null,...(error.startsWith('http_')?{retryAfterStatus}:{})};
  }
  finally{clearTimeout(timer);signal.removeEventListener('abort',abort);external?.removeEventListener('abort',onExternal);}
}
function compare(results){
  const candidates=results.filter(r=>r.status==='ok');
  // Structural diagnostics are not factual correctness or semantic agreement scores.
  const completed=candidates.map(isComplete),matrix=similarityMatrix(candidates,completed);
  // Group complete candidates once by full trimmed text. No hash approximation,
  // no comparison for incomplete candidates, and no data retained after this run.
  const groups=new Map(),labels=candidates.map((_,i)=>`C${i+1}`);
  const memberships=candidates.map((r,i)=>{
    if(!completed[i])return [];
    const key=r.text.trim();
    let group=groups.get(key);
    if(!group){group=[];groups.set(key,group);}
    group.push(labels[i]);return group;
  });
  return candidates.map((r,i)=>({candidateId:labels[i],provider:r.provider,targetId:r.targetId,model:r.model,verification:r.verification,lexicalSimilarity:matrix[i],completion:completed[i]?'complete':isTruncated(r)?'truncated':'unknown',characters:characterCount(r.text),latencyMs:r.latencyMs,exactMatchWith:memberships[i].filter(label=>label!==labels[i])}));
}
// A passed numeric or text reference is independent of the candidate votes, not
// proof that the caller's reference is correct. Failed identical complete answers
// are reported separately, without promoting them to a provisional winner.
function referenceAgreement(results,check){
  const complete=results.filter(isComplete),failed=complete.filter(r=>r.verification?.passed===false);
  const groups=new Map();
  for(const r of failed){const text=r.text.trim();if(!groups.has(text))groups.set(text,[]);groups.get(text).push(r.targetId);}
  const shared=[...groups.values()].filter(ids=>ids.length>=2);
  return {kind:check.kind,completeResponses:complete.length,totalTargets:results.length,
    fullCoverage:complete.length===results.length,
    referenceMismatchCount:failed.length,sharedIncorrectGroups:shared,
    incorrectMajorityAmongComplete:shared.some(g=>g.length>complete.length/2),
    incorrectUnanimityAmongComplete:shared.some(g=>g.length===complete.length),
    disclaimer:'Matches or mismatches supplied reference only; exact trimmed agreement is not semantic or factual verification.'};
}
export async function race(input,{env=process.env,fetcher=fetch,random=Math.random,now=Date.now,validationNow=now,sleepFn=abortableSleep,signal}={}){
  const config=validate(input,env,{now:validationNow});
  let results=[];
  const circuit=breaker(config.limits.circuitThreshold);
  const recovery=recoveryGate(config.recovery);
  const run=async p=>{
    if(signal?.aborted)return {provider:p.id,targetId:p.targetId,model:p.model,status:'not_called',reason:'cancelled'};
    if(circuit.blocked(p.id))return {provider:p.id,targetId:p.targetId,model:p.model,status:'not_called',reason:'circuit_open'};
    const reason=recovery.admit(p.id);if(reason)return {provider:p.id,targetId:p.targetId,model:p.model,status:'not_called',reason};
    let r;
    const hold=config.recovery.some(e=>e.provider===p.id);
    if(config.retry&&!hold){
      const started=performance.now(),deadlineAt=started+config.timeoutMs;
      // Record each attempt before backoff or another queued dispatch. An open circuit wins over retries.
      const execution=await executeWithRetry({policy:config.retry,deadlineAt,now:()=>performance.now(),random,sleepFn,signal,canAttempt:()=>!circuit.blocked(p.id),attempt:async(n,{remainingMs})=>{
        const result=await call(p,config,fetcher,{timeoutMs:Math.min(config.timeoutMs,remainingMs),signal});
        circuit.record(result);return result;
      }});
      if(!execution.result)return {provider:p.id,targetId:p.targetId,model:p.model,status:'not_called',reason:execution.reason??'cancelled',attempts:execution.attempts};
      r={...execution.result,attempts:execution.attempts,latencyMs:Math.round(performance.now()-started)};
      if(execution.totalDelayMs)r.retryDelaysMs=execution.totalDelayMs;
    }else{r=await call(p,config,fetcher,{signal});circuit.record(r);}
    if(r.status==='ok')r.verification=verify(r.text,config.check);return r;
  };
  const eligible=r=>isComplete(r)&&(!config.check||r.verification?.passed===true);
  if(config.mode==='parallel') {
    results=new Array(config.configs.length);let next=0;
    const worker=async()=>{while(next<config.configs.length){const i=next++;results[i]=await run(config.configs[i]);}};
    await Promise.all(Array.from({length:Math.min(config.maxConcurrency,config.configs.length)},worker));
  }
  else {
    let completed=false;
    for(const p of config.configs){
      if(config.cascadeAllowed&&!config.cascadeAllowed.includes(p.targetId)){results.push({provider:p.id,targetId:p.targetId,model:p.model,status:'not_called',reason:'cascade_not_permitted'});continue;}
      if(completed){results.push({provider:p.id,targetId:p.targetId,model:p.model,status:'not_called',reason:'fallback_complete'});continue;}
      const r=await run(p);results.push(r);completed=eligible(r);
    }
  }
  const successful=results.filter(x=>x.status==='ok');
  const complete=successful.filter(eligible);
  const pool=complete;
  const provisional=pool.slice().sort((a,b)=>a.latencyMs-b.latencyMs)[0];
  const attempted=results.filter(r=>r.status!=='not_called');
  const cloudAttempted=attempted.filter(r=>!LOCAL_IDS.has(r.provider));
  const attemptedCloudCalls=cloudAttempted.reduce((total,r)=>total+(Number.isSafeInteger(r.attempts)&&r.attempts>0?r.attempts:1),0);
  const observedCategories=[];
  const observed=cloudAttempted.map(r=>{
    // RC87: with a price catalog, every reported token category is priced or the estimate is unknown.
    if(config.pricing){
      const entry=Object.hasOwn(config.priceEntries,r.targetId)?config.priceEntries[r.targetId]:null;
      if(r.status!=='ok'||(r.attempts??1)!==1||!entry){observedCategories.push({targetId:r.targetId,estimatedUsd:null,reason:r.status!=='ok'?'failed_request_billing_unknown':(r.attempts??1)!==1?'retried_request_billing_unknown':'unpriced_target'});return null;}
      const c=categoryCost(r.usage.categories,entry.rates);
      observedCategories.push({targetId:r.targetId,categories:r.usage.categories,reasoningTokens:r.usage.reasoningTokens??null,estimatedUsd:c.terms===null?null:sumCosts(c.terms).value,...(c.reason?{reason:c.reason,...(c.category?{category:c.category}:{})}:{})});
      return c.terms;
    }
    const rate=Object.hasOwn(config.rates,r.targetId)?config.rates[r.targetId]:null;
    // Earlier failed retry attempts have unknown billing, never an implicit zero.
    return r.status==='ok'&&(r.attempts??1)===1&&rate&&r.usage.inputTokens!==null&&r.usage.outputTokens!==null&&r.usage.accountingComplete!==false?usageCosts(r.usage.inputTokens,r.usage.outputTokens,rate):null;
  });
  return {limits:config.limits,...(config.contextSummary?{context:config.contextSummary}:{}),recovery:recovery.snapshot(),circuit:{scope:'single_run',states:circuit.snapshot()},routing:{policy:config.routingPolicy,task:config.task,orderedTargetIds:config.configs.map(p=>p.targetId),maxConcurrency:config.mode==='fallback'?1:config.maxConcurrency,...(config.routingDecision?{decision:config.routingDecision}:{})},selectionStatus:provisional?'provisional_complete':'no_complete_candidate',status:successful.length===0?'failed':successful.length<attempted.length?'partial':'ok',mode:config.mode,comparison:successful.filter(isComplete).length>=2?'available':'insufficient_candidates',selectionPolicy:config.check?'fastest complete response passing the requested limited check; not a truth score':'fastest complete response (provisional; not a quality or truth score)',verificationStatus:config.check?(complete.length?'passed':'no_complete_verified_candidate'):'not_requested',provisionalTargetId:provisional?.targetId??null,provisionalModel:provisional?.model??null,provisionalProvider:provisional?.provider??null,diagnostics:compare(results),...(['number','exact-text'].includes(config.check?.kind)?{referenceAgreement:referenceAgreement(results,config.check)}:{}),review:reviewPacket(results,config.check),...(config.retry?{retry:config.retry}:{}),budget:{plannedCloudCalls:config.cloudCount,attemptedCloudCalls,assumedInputTokens:config.assumedInputTokens,plannedEstimatedUsd:config.plannedUsd,perProviderEstimates:config.estimates,observedEstimatedUsd:observed.some(x=>x===null)?null:sumCosts(observed.flat()).value,disclaimer:'User-supplied rates and approximate token assumptions; not a hard monetary cap or verified invoice. Failed requests may be billed.',...(config.pricing?{pricing:config.pricing,observedByTarget:observedCategories}:{})},...(config.privacy?{privacy:config.privacy}:{}),...(config.routingSession?{session:config.routingSession}:{}),results};
}
export function planDetails(input,env=process.env,options={}){
  const c=validate(input,env,options);
  return {amounts:c.amounts,planned:{status:'planned',limits:c.limits,...(c.contextSummary?{context:c.contextSummary}:{}),recovery:c.recovery,mode:c.mode,...(c.retry?{retry:c.retry,plannedAttempts:plannedAttempts(c.configs.length,c.retry)}:{}),routing:{policy:c.routingPolicy,task:c.task,maxConcurrency:c.mode==='fallback'?1:c.maxConcurrency,...(c.routingDecision?{decision:c.routingDecision}:{})},targets:c.configs.map(p=>({targetId:p.targetId,provider:p.id,model:p.model,estimatedUsd:c.estimates.find(e=>e.targetId===p.targetId).estimatedUsd})),maxTokens:c.maxTokens,timeoutMs:c.timeoutMs,...(c.check?.kind==='exact-text'?{referenceCheck:{kind:'exact-text',acceptedCount:c.check.accepted.length,transfer:'local_check_only'}}:{}),plannedCloudCalls:c.cloudCount,plannedEstimatedUsd:c.plannedUsd,...(c.pricing?{pricing:c.pricing}:{}),...(c.privacy?{privacy:c.privacy}:{}),...(c.routingSession?{session:c.routingSession}:{}),disclaimer:'No requests sent. Estimated cost only; not a guaranteed bill.'}};
}
export function plan(input,env=process.env,options={}){return planDetails(input,env,options).planned;}
export function resultExitCode(out){return out.status==='failed'||out.selectionStatus==='no_complete_candidate'?2:0;}
async function main(){
  try{const inputBytes=await readInputBytes(process.stdin,128000,()=>fail('input_too_large'));let input;try{input=parseStrictJson(new TextDecoder('utf-8',{fatal:true}).decode(inputBytes),{exactNumbers:true});}catch{throw fail('invalid_json_input');}if(process.argv.length>3||(process.argv.length===3&&process.argv[2]!=='--plan'))throw fail('invalid_cli_option');const out=process.argv[2]==='--plan'?plan(input):await race(input);console.log(JSON.stringify(out,null,2));process.exitCode=resultExitCode(out);}
  catch(e){console.log(JSON.stringify({status:'error',error:e?.code&&/^[a-z_]+$/.test(e.code)?e.code:'unexpected_error'}));process.exitCode=1;}
}
if(isMainModule(import.meta.url))await main();
