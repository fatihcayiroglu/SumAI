import test from 'node:test';
import assert from 'node:assert/strict';
import {assessRetention} from '../scripts/memory-gate.mjs';
const samples=()=>Array.from({length:11},(_,i)=>({round:i*100,heapUsed:100,arrayBuffers:100,external:100,rss:100}));
test('retention rejects getters without executing them',()=>{const s=samples();let calls=0;Object.defineProperty(s[0],'heapUsed',{enumerable:true,get(){calls++;return 100;}});assert.throws(()=>assessRetention(s));assert.equal(calls,0);});
test('retention rejects inherited measurements',()=>{const s=samples();s[0]=Object.create(s[0]);assert.throws(()=>assessRetention(s));});
test('retention rejects hidden array fields',()=>{const s=samples();Object.defineProperty(s,'hidden',{value:1});assert.throws(()=>assessRetention(s));});
