// Payment-provider abstraction and verified webhook handling (sandbox/mock boundary).
// No live provider APIs, credentials or real transactions live here. Real providers must be
// injected as adapters after country eligibility, fees, payouts and tax are professionally verified.
import {createHmac,timingSafeEqual} from 'node:crypto';
import {parseStrictJson} from './strict-json.mjs';
import {PLANS,FOUNDER_LIFETIME_LIMIT} from './plans.mjs';
const fail=code=>Object.assign(new Error(code),{code});
const HEX=/^[0-9a-f]{64}$/;
export const WEBHOOK_EVENT_TYPES=Object.freeze(['checkout.completed','subscription.renewed','subscription.cancelled','payment.refunded','payment.chargeback']);

function parseSignatureHeader(header){
  if(typeof header!=='string'||header.length>512)throw fail('invalid_webhook_signature');
  const parts=header.split(',').map(s=>s.trim()).filter(Boolean);
  let timestamp=null,signature=null;
  for(const part of parts){
    const index=part.indexOf('=');
    if(index<1)throw fail('invalid_webhook_signature');
    const key=part.slice(0,index),value=part.slice(index+1);
    if(key==='t'){if(timestamp!==null||!/^\d{1,15}$/.test(value))throw fail('invalid_webhook_signature');timestamp=Number(value);}
    else if(key==='v1'){if(signature!==null||!HEX.test(value))throw fail('invalid_webhook_signature');signature=value;}
  }
  if(timestamp===null||signature===null)throw fail('invalid_webhook_signature');
  return {timestamp,signature};
}
export function verifyWebhookSignature(rawBody,signatureHeader,secret,{nowMs=Date.now(),toleranceSeconds=300}={}){
  if(typeof rawBody!=='string'||typeof secret!=='string'||secret.length<16||secret.length>4096)throw fail('invalid_webhook_signature');
  if(!Number.isSafeInteger(nowMs)||nowMs<0||!Number.isSafeInteger(toleranceSeconds)||toleranceSeconds<0||toleranceSeconds>3600)throw fail('invalid_webhook_signature');
  const {timestamp,signature}=parseSignatureHeader(signatureHeader);
  const ageSeconds=Math.abs(Math.floor(nowMs/1000)-timestamp);
  if(ageSeconds>toleranceSeconds)throw fail('stale_webhook');
  const expected=createHmac('sha256',secret).update(timestamp+'.'+rawBody,'utf8').digest('hex');
  const a=Buffer.from(signature,'hex'),b=Buffer.from(expected,'hex');
  if(a.length!==b.length||!timingSafeEqual(a,b))throw fail('invalid_webhook_signature');
  return true;
}
export function signWebhookPayload(rawBody,timestamp,secret){
  if(typeof rawBody!=='string'||!Number.isSafeInteger(timestamp)||timestamp<0||typeof secret!=='string'||secret.length<16)throw fail('invalid_webhook_signature');
  const signature=createHmac('sha256',secret).update(timestamp+'.'+rawBody,'utf8').digest('hex');
  return `t=${timestamp},v1=${signature}`;
}
export function createMemoryEventStore(){
  const seen=new Set();
  return Object.freeze({
    has:eventId=>typeof eventId==='string'&&seen.has(eventId),
    mark:eventId=>{if(typeof eventId!=='string'||!eventId)throw fail('invalid_webhook_event');seen.add(eventId);}
  });
}
function validateEvent(event){
  if(event===null||typeof event!=='object'||Array.isArray(event))throw fail('invalid_webhook_event');
  const keys=Reflect.ownKeys(event);
  if(keys.some(k=>typeof k!=='string'||!['id','type','data'].includes(k))||keys.length!==3)throw fail('invalid_webhook_event');
  if(typeof event.id!=='string'||!event.id||event.id.length>128)throw fail('invalid_webhook_event');
  if(!WEBHOOK_EVENT_TYPES.includes(event.type))throw fail('unsupported_webhook_event');
  const data=event.data;
  if(data===null||typeof data!=='object'||Array.isArray(data))throw fail('invalid_webhook_event');
  const allowed=['licenseId','plan','expiresAt','customerId','reason'];
  const dataKeys=Reflect.ownKeys(data);
  if(dataKeys.some(k=>typeof k!=='string'||!allowed.includes(k)))throw fail('invalid_webhook_event');
  if(typeof data.licenseId!=='string'||!data.licenseId||data.licenseId.length>128)throw fail('invalid_webhook_event');
  if(event.type==='checkout.completed'||event.type==='subscription.renewed'){
    if(typeof data.plan!=='string'||!Object.hasOwn(PLANS,data.plan))throw fail('invalid_webhook_event');
    if(!Number.isSafeInteger(data.expiresAt)||data.expiresAt<0)throw fail('invalid_webhook_event');
  }
  return event;
}
// Verify, deduplicate and translate a webhook into an entitlement action. Replays are no-ops.
export function processWebhookEvent({rawBody,signatureHeader,secret,store,nowMs=Date.now(),toleranceSeconds=300}={}){
  verifyWebhookSignature(rawBody,signatureHeader,secret,{nowMs,toleranceSeconds});
  let raw;
  try{raw=parseStrictJson(rawBody);}catch{throw fail('invalid_webhook_event');}
  const event=validateEvent(raw);
  if(!store||typeof store.has!=='function'||typeof store.mark!=='function')throw fail('invalid_event_store');
  if(store.has(event.id))return Object.freeze({status:'duplicate',eventId:event.id});
  let action;
  if(event.type==='checkout.completed'||event.type==='subscription.renewed'){
    action={action:'grant',licenseId:event.data.licenseId,plan:event.data.plan,expiresAt:event.data.expiresAt};
  }else if(event.type==='subscription.cancelled'){
    action={action:'revoke_at_period_end',licenseId:event.data.licenseId,expiresAt:event.data.expiresAt??null};
  }else{
    action={action:'revoke',licenseId:event.data.licenseId,reason:event.type,refund:event.type==='payment.refunded',chargeback:event.type==='payment.chargeback'};
  }
  store.mark(event.id);
  return Object.freeze({status:'processed',eventId:event.id,type:event.type,...action});
}
// Founder Lifetime slots must be claimed from the authoritative commercial backend.
// A local counter is never accepted as authority.
export async function claimFounderEntitlement(backend,{customerId}={}){
  if(!backend||typeof backend.claimFounderSlot!=='function')throw fail('founder_backend_required');
  if(typeof customerId!=='string'||!customerId||customerId.length>128)throw fail('invalid_customer');
  const result=await backend.claimFounderSlot({customerId,limit:FOUNDER_LIFETIME_LIMIT});
  if(result===null||typeof result!=='object'||typeof result.granted!=='boolean'||!(result.slot===null||Number.isSafeInteger(result.slot)))throw fail('invalid_founder_response');
  if(result.granted&&!(Number.isSafeInteger(result.slot)&&result.slot>=1&&result.slot<=FOUNDER_LIFETIME_LIMIT))throw fail('invalid_founder_response');
  if(result.granted)return Object.freeze({granted:true,slot:result.slot,plan:'founder_lifetime',limit:FOUNDER_LIFETIME_LIMIT});
  return Object.freeze({granted:false,reason:typeof result.reason==='string'?result.reason:'sold_out',limit:FOUNDER_LIFETIME_LIMIT});
}
// Provider abstraction: real adapters are injected only after commercial verification.
export function createPaymentGateway({provider,adapter,webhookSecret,store}={}){
  if(typeof provider!=='string'||!provider||provider.length>64)throw fail('invalid_payment_provider');
  if(typeof webhookSecret!=='string'||webhookSecret.length<16)throw fail('invalid_webhook_secret');
  if(!adapter||typeof adapter.createCheckout!=='function')throw fail('payment_adapter_unavailable');
  if(!store||typeof store.has!=='function'||typeof store.mark!=='function')throw fail('invalid_event_store');
  return Object.freeze({
    provider,
    async createCheckout(request){
      if(adapter.testMode!==true)throw fail('live_payment_not_authorized');
      const session=await adapter.createCheckout(request);
      if(!session||typeof session.url!=='string'||typeof session.id!=='string')throw fail('invalid_checkout_session');
      return session;
    },
    handleWebhook({rawBody,signatureHeader,nowMs=Date.now(),toleranceSeconds=300}={}){
      return processWebhookEvent({rawBody,signatureHeader,secret:webhookSecret,store,nowMs,toleranceSeconds});
    }
  });
}

