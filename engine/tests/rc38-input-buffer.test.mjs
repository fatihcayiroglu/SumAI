import test from 'node:test';
import assert from 'node:assert/strict';
import {spawnSync} from 'node:child_process';
import {fileURLToPath} from 'node:url';
import {readInputBytes} from '../scripts/input-body.mjs';
const overflow=()=>new Error('fixture_limit');
const read=(chunks,limit=128000)=>readInputBytes(chunks,limit,overflow);
test('empty input retains zero bytes',async()=>assert.equal((await read([])).length,0));
test('one hundred thousand single-byte fragments preserve exact bytes',async()=>{
  const bytes=Buffer.from(Array.from({length:100000},(_,i)=>i%251));
  function* fragments(){for(let i=0;i<bytes.length;i++)yield bytes.subarray(i,i+1);}
  const out=await read(fragments(),100000);assert.deepEqual(out,bytes);assert.ok(out.buffer.byteLength<=100000);
});
test('reused producer buffer is copied before the next read',async()=>{
  function* fragments(){const b=Buffer.alloc(1);for(const n of [1,2,3]){b[0]=n;yield b;}}
  assert.deepEqual(await read(fragments()),Buffer.from([1,2,3]));
});
test('nonzero-offset byte views preserve only received bytes',async()=>assert.deepEqual(await read([new Uint8Array([1,2,3,4]).subarray(1,3),Buffer.alloc(0)]),Buffer.from([2,3])));
test('exact byte boundary accepted without exposing spare bytes',async()=>{const out=await read([Buffer.from('abc'),Buffer.from('de')],5);assert.equal(out.toString(),'abcde');assert.equal(out.buffer.byteLength,5);});
test('overflow stops producer and runs cleanup',async()=>{let closed=false;let count=0;async function* source(){try{for(const b of ['abc','de','f']){count++;yield Buffer.from(b);}}finally{closed=true;}}await assert.rejects(read(source(),4),/fixture_limit/);assert.equal(count,2);assert.equal(closed,true);});
test('oversized initial chunk rejected',async()=>assert.rejects(read([Buffer.alloc(6)],5),/fixture_limit/));
test('non-byte chunk rejected',async()=>assert.rejects(read(['text']),/invalid_input_chunk/));
test('source error propagates',async()=>{async function* source(){yield Buffer.from('x');throw new Error('fixture_source');}await assert.rejects(read(source()),/fixture_source/);});
test('UTF-8 multibyte sequences survive fragment boundaries',async()=>{const b=Buffer.from('Türkçe: ğüşöçıİ 🐺');const out=await read([...b].map(x=>Buffer.from([x])));assert.equal(new TextDecoder('utf-8',{fatal:true}).decode(out),b.toString());});
const run=(name,input,args=['--plan'])=>spawnSync(process.execPath,[fileURLToPath(new URL('../scripts/'+name+'.mjs',import.meta.url)),...args],{input,encoding:'utf8',timeout:10000});
test('race CLI retains input size failure code',()=>{const r=run('race',Buffer.alloc(128001,32));assert.equal(r.status,1,r.stdout);assert.equal(JSON.parse(r.stdout).error,'input_too_large');});
test('acceptance CLI retains input size failure code',()=>{const r=run('acceptance',Buffer.alloc(16385,32));assert.equal(r.status,1,r.stdout);assert.equal(JSON.parse(r.stdout).error,'input_too_large');});
test('race CLI retains fatal UTF-8 validation',()=>{const r=run('race',Buffer.from([0xc3,0x28]));assert.equal(r.status,1,r.stdout);assert.equal(JSON.parse(r.stdout).error,'invalid_json_input');});
test('history CLI retains fatal UTF-8 validation and generic error',()=>{const r=run('history',Buffer.from([0xc3,0x28]),[]);assert.equal(r.status,1,r.stdout);assert.equal(JSON.parse(r.stdout).error,'history_operation_failed');});
