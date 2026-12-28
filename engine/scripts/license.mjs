// Ed25519-signed entitlement verification. Only public keys are configured here;
// production private keys live exclusively in the commercial backend and are never distributed.
// Client-side licensing is not tamper-proof DRM: it gates features for honest users and
// supports offline verification, revocation lists and key rotation.
import {createPrivateKey,createPublicKey,sign,verify} from 'node:crypto';
import {parseStrictJson} from './strict-json.mjs';
import {getPlan,PLANS} from './plans.mjs';

export const ENTITLEMENT_SCHEMA_VERSION=1;
export const ENTITLEMENT_ALG='Ed25519';
const KEY_ID=/^[A-Za-z0-9._-]{1,64}$/;
const LICENSE_ID=/^[A-Za-z0-9][A-Za-z0-9._:-]{0,127}$/;
const DEVICE_ID=/^[A-Za-z0-9][A-Za-z0-9._:-]{7,127}$/;
const B64URL=/^[A-Za-z0-9_-]+$/;
const PAYLOAD_KEYS=['schemaVersion','licenseId','plan','issuedAt','expiresAt','keyId','deviceId','issuer'];
const ENVELOPE_KEYS=['schemaVersion','alg','keyId','payload','signature'];
const fail=code=>Object.assign(new Error(code),{code});
const isSafeTime=v=>Number.isSafeInteger(v)&&v>=0;

function ownData(obj,key){
  if(obj===null||typeof obj!=='object')return undefined;
  const d=Object.getOwnPropertyDescriptor(obj,key);
  if(!d||!Object.hasOwn(d,'value')||d.get||d.set)return undefined;
  return d.value;
}
function inspectPlain(obj,allowedKeys){
  if(obj===null||typeof obj!=='object'||Array.isArray(obj))return false;
  const proto=Object.getPrototypeOf(obj);
  if(proto!==Object.prototype&&proto!==null)return false;
  const keys=Reflect.ownKeys(obj);
  for(const key of keys){
    if(typeof key!=='string'||!allowedKeys.includes(key))return false;
    const d=Object.getOwnPropertyDescriptor(obj,key);
    if(!d||!Object.hasOwn(d,'value')||d.get||d.set||d.enumerable!==true)return false;
  }
  return true;
}
function validatePayload(p){
  if(!inspectPlain(p,PAYLOAD_KEYS))return 'invalid_payload';
  const schemaVersion=ownData(p,'schemaVersion');
  const licenseId=ownData(p,'licenseId');
  const plan=ownData(p,'plan');
  const issuedAt=ownData(p,'issuedAt');
  const expiresAt=ownData(p,'expiresAt');
  const keyId=ownData(p,'keyId');
  const deviceId=ownData(p,'deviceId');
  const issuer=ownData(p,'issuer');
  if(schemaVersion!==ENTITLEMENT_SCHEMA_VERSION)return 'unsupported_schema';
  if(typeof licenseId!=='string'||!LICENSE_ID.test(licenseId))return 'invalid_license_id';
  if(typeof plan!=='string'||!Object.hasOwn(PLANS,plan))return 'invalid_plan';
  if(!isSafeTime(issuedAt))return 'invalid_issued_at';
  if(typeof keyId!=='string'||!KEY_ID.test(keyId))return 'invalid_key_id';
  if(deviceId!==null&&deviceId!==undefined&&(typeof deviceId!=='string'||!DEVICE_ID.test(deviceId)))return 'invalid_device_id';
  if(issuer!==undefined&&(typeof issuer!=='string'||issuer.length<1||issuer.length>128))return 'invalid_issuer';
  const billing=PLANS[plan].billing;
  if(billing==='one_time'){
    if(expiresAt!==null)return 'invalid_expiry';
  }else{
    if(!isSafeTime(expiresAt)||expiresAt<=issuedAt)return 'invalid_expiry';
  }
  return null;
}
function normalizePayload(p){
  const out={schemaVersion:p.schemaVersion,licenseId:p.licenseId,plan:p.plan,issuedAt:p.issuedAt,expiresAt:p.expiresAt,keyId:p.keyId,deviceId:ownData(p,'deviceId')??null};
  const issuer=ownData(p,'issuer');
  if(issuer!==undefined)out.issuer=issuer;
  return out;
}
function decodeBase64Url(text,maxBytes){
  if(typeof text!=='string'||!B64URL.test(text))return null;
  try{
    const buf=Buffer.from(text,'base64url');
    if(buf.length===0||buf.length>maxBytes)return null;
    if(buf.toString('base64url')!==text)return null;
    return buf;
  }catch{return null;}
}
function toKeyObject(material,kind){
  try{
    if(material&&typeof material==='object'&&typeof material.asymmetricKeyType==='string'&&material.type===kind)return material;
    return kind==='public'?createPublicKey(material):createPrivateKey(material);
  }catch{return null;}
}

// Sign an entitlement for fixtures, tests or an isolated signing service.
export function signEntitlement(payload,privateKey,keyId){
  const normalized=normalizePayload(payload);
  normalized.keyId=keyId;
  const invalid=validatePayload(normalized);
  if(invalid)throw fail(invalid);
  if(typeof keyId!=='string'||!KEY_ID.test(keyId))throw fail('invalid_key_id');
  const key=toKeyObject(privateKey,'private');
  if(!key||key.asymmetricKeyType!=='ed25519')throw fail('invalid_private_key');
  const payloadBytes=Buffer.from(JSON.stringify(normalized),'utf8');
  const signature=sign(null,payloadBytes,key).toString('base64url');
  return Object.freeze({schemaVersion:ENTITLEMENT_SCHEMA_VERSION,alg:ENTITLEMENT_ALG,keyId,payload:payloadBytes.toString('base64url'),signature});
}
export function publicKeyFromPrivate(privateKey){
  const key=toKeyObject(privateKey,'private');
  if(!key||key.asymmetricKeyType!=='ed25519')throw fail('invalid_private_key');
  return createPublicKey(key);
}

// Verify an untrusted envelope. Never throws for hostile input; returns a result object.
export function verifyEntitlement(envelope,options={}){
  const result=(reason,extra={})=>({valid:false,status:'invalid',reason,...extra});
  try{
    if(!inspectPlain(options,['publicKeys','nowMs','graceMs','deviceId','revoked','maxClockSkewMs']))return result('invalid_options');
    if(!inspectPlain(envelope,ENVELOPE_KEYS))return result('malformed_envelope');
    if(ownData(envelope,'schemaVersion')!==ENTITLEMENT_SCHEMA_VERSION)return result('unsupported_schema');
    if(ownData(envelope,'alg')!==ENTITLEMENT_ALG)return result('unsupported_algorithm');
    const envelopeKeyId=ownData(envelope,'keyId');
    if(typeof envelopeKeyId!=='string'||!KEY_ID.test(envelopeKeyId))return result('invalid_key_id');
    const payloadBytes=decodeBase64Url(ownData(envelope,'payload'),16384);
    const signatureBytes=decodeBase64Url(ownData(envelope,'signature'),256);
    if(!payloadBytes||!signatureBytes||signatureBytes.length!==64)return result('malformed_envelope');
    let text;
    try{text=new TextDecoder('utf-8',{fatal:true}).decode(payloadBytes);}catch{return result('malformed_payload');}
    let payload;
    try{payload=parseStrictJson(text);}catch{return result('malformed_payload');}
    const invalid=validatePayload(payload);
    if(invalid)return result(invalid);
    if(ownData(payload,'keyId')!==envelopeKeyId)return result('key_id_mismatch');
    const publicKeys=ownData(options,'publicKeys');
    let material=null;
    if(publicKeys instanceof Map){if(publicKeys.has(envelopeKeyId))material=publicKeys.get(envelopeKeyId);}
    else if(publicKeys&&typeof publicKeys==='object'){
      const d=Object.getOwnPropertyDescriptor(publicKeys,envelopeKeyId);
      if(d&&Object.hasOwn(d,'value')&&!d.get&&!d.set)material=d.value;
    }
    if(material===null||material===undefined)return result('unknown_key');
    const key=toKeyObject(material,'public');
    if(!key||key.asymmetricKeyType!=='ed25519')return result('invalid_public_key');
    let signatureOk=false;
    try{signatureOk=verify(null,payloadBytes,key,signatureBytes);}catch{signatureOk=false;}
    if(!signatureOk)return result('bad_signature');

    const licenseId=ownData(payload,'licenseId');
    const revoked=ownData(options,'revoked');
    if(typeof revoked==='function'){
      let flagged=true;
      try{flagged=revoked(licenseId)===true;}catch{flagged=true;}
      if(flagged)return result('revoked',{licenseId,keyId:envelopeKeyId});
    }else if(revoked instanceof Set){
      if(revoked.has(licenseId))return result('revoked',{licenseId,keyId:envelopeKeyId});
    }else if(Array.isArray(revoked)){
      if(revoked.some(id=>id===licenseId))return result('revoked',{licenseId,keyId:envelopeKeyId});
    }else if(revoked!==undefined&&revoked!==null)return result('invalid_options');

    const nowMs=ownData(options,'nowMs')??Date.now();
    const graceMs=ownData(options,'graceMs')??7*24*60*60*1000;
    if(!Number.isSafeInteger(nowMs)||nowMs<0)return result('invalid_time');
    if(!Number.isSafeInteger(graceMs)||graceMs<0||graceMs>365*24*60*60*1000)return result('invalid_grace');
    // A clock earlier than the signed issue time means a rolled-back or wrong clock: no
    // entitlement state (active or grace) can be established from it, so fail closed.
    const maxClockSkewMs=ownData(options,'maxClockSkewMs')??5*60*1000;
    if(!Number.isSafeInteger(maxClockSkewMs)||maxClockSkewMs<0||maxClockSkewMs>24*60*60*1000)return result('invalid_clock_skew');
    if(nowMs+maxClockSkewMs<ownData(payload,'issuedAt'))return result('clock_before_issue',{licenseId,keyId:envelopeKeyId});
    const plan=getPlan(ownData(payload,'plan'));
    const expiresAt=ownData(payload,'expiresAt');
    const boundDevice=ownData(payload,'deviceId');
    if(boundDevice!==null){
      const supplied=ownData(options,'deviceId');
      if(typeof supplied!=='string'||supplied!==boundDevice)return result('device_mismatch',{licenseId,keyId:envelopeKeyId,plan:plan.id});
    }
    const base={licenseId,keyId:envelopeKeyId,plan:{id:plan.id,label:plan.label,billing:plan.billing},features:{...plan.features},issuedAt:ownData(payload,'issuedAt'),expiresAt,deviceId:boundDevice};
    if(expiresAt===null)return {valid:true,status:'active',...base};
    if(nowMs<expiresAt)return {valid:true,status:'active',...base};
    if(nowMs<=expiresAt+graceMs)return {valid:true,status:'grace',graceUntilMs:expiresAt+graceMs,...base};
    return {valid:false,status:'expired',reason:'expired',...base};
  }catch{return result('verification_error');}
}

