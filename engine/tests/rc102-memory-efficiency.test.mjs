import test from 'node:test';
import assert from 'node:assert/strict';
import {parseStrictJson} from '../scripts/strict-json.mjs';
import {similarityMatrix,characterCount} from '../scripts/verify.mjs';
import {reviewPacket} from '../scripts/review.mjs';
import {race} from '../scripts/race.mjs';
import {assessExtendedRetention,assessRetention,extendedPolicy,policy,memoryGateOptions,memoryGate} from '../scripts/memory-gate.mjs';

// Independent reference: same documented prefix, Unicode normalization, token occurrence
// cutoff and ordering as the former diagnostics. No wall-clock timing assertions.
const refTokens=s=>new Set((s.slice(0,24000).normalize('NFKC').toLowerCase().match(/[\p{L}\p{N}]+/gu)||[]).slice(0,4000));
function matrixReference(texts,included=texts.map(()=>true)){
  return texts.map((s,i)=>included[i]?texts.flatMap((t,j)=>{
    if(i===j||!included[j])return [];
    const a=refTokens(s),b=refTokens(t),union=new Set([...a,...b]).size;
    return [{candidateId:'C'+(j+1),tokenJaccard:union?Math.round([...a].filter(v=>b.has(v)).length/union*1000)/1000:null}];
  }):[]);
}
function rng(seed){
  return ()=>{seed=(Math.imul(seed,1664525)+1013904223)>>>0;return seed;};
}
const words=['a','ß','Ａ','🦊','𐍈','e\u0301','日本語','שלום','\uD800','\uDC00','"','\\','\n','\u2028','\u2029','١٢٣','!','\t','\uFDFA','\u0000',' '];
function randomText(next,size){
  let out='';
  for(let i=0;i<size;i++)out+=words[next()%words.length];
  return out;
}
test('large JSON string with quote/backslash runs scans through the closing quote',()=>{
  const value={text:('a"\\\\\"\\\"\n\r\t\u2028🦊').repeat(50000),nested:[{x:1,y:2}]};
  const raw=JSON.stringify(value);
  assert.deepEqual(parseStrictJson(raw),value);
});
for(const slashCount of [0,1,2,3,8,9,64,65]){
  test('escaped quote parity and following duplicate key: '+slashCount,()=>{
    const fragment=JSON.stringify('prefix'+'\\'.repeat(slashCount)+'"suffix'+'\\'.repeat(slashCount));
    assert.deepEqual(parseStrictJson('{"value":'+fragment+',"later":true}'),{value:JSON.parse(fragment),later:true});
    assert.throws(()=>parseStrictJson('{"value":'+fragment+',"\\u0076alue":true}'),/duplicate_json_key/);
  });
}
test('nested escaped duplicate after a long quoted JSON-looking string remains rejected',()=>{
  const body=JSON.stringify('{"x":2,"x":3} \\ "'.repeat(5000));
  assert.throws(()=>parseStrictJson('{"text":'+body+',"nested":[{"a":1,"\\u0061":2}]}'),/duplicate_json_key/);
});
test('keys with literal Unicode, escaped Unicode and backslashes remain equivalent',()=>{
  assert.throws(()=>parseStrictJson('{"🦊":1,"\\ud83e\\udd8a":2}'),/duplicate_json_key/);
  assert.throws(()=>parseStrictJson('{"\\\\":1,"\\u005c":2}'),/duplicate_json_key/);
});
test('numbers inside strings never trigger exact-number validation',()=>{
  const raw=JSON.stringify({answer:'1e999 9007199254740993 "2e-500" '.repeat(1000),actual:1});
  assert.deepEqual(parseStrictJson(raw,{exactNumbers:true}),JSON.parse(raw));
  assert.throws(()=>parseStrictJson(raw.slice(0,-1)+',"bad":9007199254740993}',{exactNumbers:true}),/inexact_json_number/);
});
test('random valid JSON strings and escaped keys round-trip with strict mode',()=>{
  const next=rng(102);
  for(let i=0;i<200;i++){
    const value={outer:[{[randomText(next,20)]:randomText(next,i%70),second:i}],empty:'',fraction:i/8};
    const raw=JSON.stringify(value);
    assert.deepEqual(parseStrictJson(raw,{exactNumbers:true}),JSON.parse(raw));
  }
});
test('random duplicate keys after escaped strings cannot hide from strict parser',()=>{
  const next=rng(982);
  for(let i=0;i<100;i++){
    const key=JSON.stringify(randomText(next,20));
    const raw='{"list":[{'+key+':'+JSON.stringify(randomText(next,100))+','+key+':null}]}';
    assert.throws(()=>parseStrictJson(raw),/duplicate_json_key/);
  }
});
test('invalid strings still fail native syntax before scanning',()=>{
  for(const raw of ['{"a":"unterminated}','{"a":"bad\\q"}','{"a":"\\u012"}','{"a":1,}'])assert.throws(()=>parseStrictJson(raw),SyntaxError);
});
test('random Unicode code-point counts include malformed surrogate units exactly',()=>{
  const next=rng(307);
  for(let i=0;i<400;i++){
    const s=randomText(next,i%200);
    assert.equal(characterCount(s),[...s].length);
  }
});
test('large BMP-only answer length stays exact across mixed scripts',()=>{
  const s='Türkiye 日本語 नमस्ते שלום العربية１２３'.repeat(2500);
  assert.equal(characterCount(s),s.length);
});
test('surrogate pairs and lone units at each edge remain exact',()=>{
  for(const s of ['\uD800','\uDC00','\uD800\uD800\uDC00','\uDC00\uD800\uDC00','\uD800\uDC00\uDC00','abc\uD800','\uD800abc','a🦊b\uD800\uDC00\uD800']){
    assert.equal(characterCount(s),[...s].length);
  }
});
test('random mixed-language similarity and arbitrary completion masks match independent reference',()=>{
  const next=rng(177);
  for(let i=0;i<120;i++){
    const texts=Array.from({length:6},(_,j)=>randomText(next,20+j*17));
    texts[3]=texts[0];
    const mask=Array.from({length:6},()=>next()%3!==0);
    assert.deepEqual(similarityMatrix(texts.map(text=>({text})),mask),matrixReference(texts,mask));
  }
});
test('identical zero-token prefixes keep null similarity rather than one',()=>{
  const texts=['🦊!!!','🦊!!!','hello'];
  assert.deepEqual(similarityMatrix(texts.map(text=>({text}))),matrixReference(texts));
});
test('first 4000 occurrences remain a cutoff even when every token repeats',()=>{
  const texts=['a '.repeat(4000)+'hidden','hidden','a','a '.repeat(3999)+'visible'];
  const m=similarityMatrix(texts.map(text=>({text})));
  assert.deepEqual(m,matrixReference(texts));assert.equal(m[0][0].tokenJaccard,0);
});
test('truncated prefix may end on half a surrogate and preserves normalization boundary',()=>{
  const texts=['a'.repeat(23999)+'🦊suffix','a'.repeat(23999)+'🦊different','a'.repeat(23999)+'Ａ','Ａ'];
  assert.deepEqual(similarityMatrix(texts.map(text=>({text}))),matrixReference(texts));
});
test('NFKC expansion and case handling preserve occurrence cutoff',()=>{
  const texts=['\uFDFA '.repeat(6000)+'hidden','صلى الله عليه وسلم','ＳＵＭＡＩ','sumai'];
  assert.deepEqual(similarityMatrix(texts.map(text=>({text}))),matrixReference(texts));
});
test('excluded rows never read their response text and preserve label positions',()=>{
  const candidates=[{text:'alpha'},{get text(){assert.fail('excluded tokenization');}},{text:'alpha'}];
  assert.deepEqual(similarityMatrix(candidates,[true,false,true]),[[{candidateId:'C3',tokenJaccard:1}],[],[{candidateId:'C1',tokenJaccard:1}]]);
});
test('a new comparison cannot reuse stale data from an earlier invocation',()=>{
  const candidates=[{text:'alpha'},{text:'alpha'}];
  assert.equal(similarityMatrix(candidates)[0][0].tokenJaccard,1);
  candidates[1].text='beta';
  assert.equal(similarityMatrix(candidates)[0][0].tokenJaccard,0);
});
test('race separates same prefixes, long exact matches, failed and truncated candidates',async()=>{
  const prefix='alpha '.repeat(4000),texts=[prefix+'one',' '+prefix+'one ',prefix+'two',prefix+'one','error','🦊'];
  const targets=texts.map((_,i)=>({id:'m'+i,provider:'ollama',model:'fixture-'+i}));
  const out=await race({prompt:'test',targets},{env:{},fetcher:async(_u,o)=>{
    const i=Number(JSON.parse(o.body).model.slice(-1));
    if(i===4)return new Response('discard',{status:503});
    return Response.json({message:{content:texts[i]},done:true,done_reason:i===3?'length':'stop'});
  }});
  const successful=texts.filter((_,i)=>i!==4),mask=[true,true,true,false,true];
  assert.deepEqual(out.diagnostics.map(x=>x.lexicalSimilarity),matrixReference(successful,mask));
  assert.deepEqual(out.diagnostics.map(x=>x.exactMatchWith),[['C2'],['C1'],[],[],[]]);
  assert.deepEqual(out.diagnostics.map(x=>x.characters),successful.map(s=>[...s].length));
  assert.deepEqual(out.diagnostics.map(x=>x.candidateId),['C1','C2','C3','C4','C5']);
  assert.equal(out.diagnostics[3].completion,'truncated');
});
test('review groups use full trimmed text and retain first-seen order',()=>{
  const texts=[' first ','second','first',' first','second ','third','first'];
  const rows=texts.map((text,i)=>({text,status:'ok',provider:'ollama',finish:i===6?'length':'stop',targetId:'a'+i,model:'m'+i}));
  const r=reviewPacket(rows,null,false);
  assert.deepEqual(r.exactAgreementGroups,[['R1','R3','R4'],['R2','R5'],['R6']]);
  assert.deepEqual(r.candidates.map(c=>c.text),texts.slice(0,6));
});
test('review never promotes a reference mismatch even if many agree exactly',()=>{
  const rows=[true,false,false].map((passed,i)=>({text:'42',status:'ok',provider:'ollama',finish:'stop',targetId:'a'+i,model:'m'+i,verification:{passed}}));
  assert.deepEqual(reviewPacket(rows,{kind:'number'},false).exactAgreementGroups,[['R1']]);
});
const samples=()=>Array.from({length:11},(_,i)=>({round:i*extendedPolicy.interval,heapUsed:10000000,arrayBuffers:100000,external:1000000,rss:100000000+i*1000000}));
test('extended schedule keeps existing memory thresholds and reports distinct RSS windows',()=>{
  const s=samples(),r=assessExtendedRetention(s);
  assert.equal(r.status,'retention_gate_pass');
  assert.equal(extendedPolicy.rounds,2000);assert.equal(policy.rounds,1000);
  assert.deepEqual(r.rssInformational,{earlyMedian:103000000,lateMedian:109000000,maxSample:110000000,middleMedian:106000000,earlyToLateDelta:6000000,middleToLateDelta:3000000,lastSamples:[108000000,109000000,110000000],lastSpan:2000000});
  assert.throws(()=>assessRetention(s),/invalid_sample/);
});
for(const [field,threshold] of [['heapUsed',policy.heapGrowthBytes],['external',policy.externalGrowthBytes],['arrayBuffers',policy.arrayBufferGrowthBytes]]){
  test('extended retention applies original exact boundary to '+field,()=>{
    const s=samples();
    for(const row of s.slice(8))row[field]+=threshold;
    assert.equal(assessExtendedRetention(s).status,'retention_gate_pass');
    for(const row of s.slice(8))row[field]++;
    assert.equal(assessExtendedRetention(s).status,'retention_gate_fail');
  });
}
test('RSS growth remains informational, not proof of memory plateau',()=>{
  const s=samples();s[9].rss=900000000;
  const r=assessExtendedRetention(s);
  assert.equal(r.status,'retention_gate_pass');assert.equal(r.rssInformational.maxSample,900000000);
  assert.equal(r.rssInformational.lastSpan,792000000);
});
test('extended assessment refuses incomplete and inconsistent schedules',()=>{
  const s=samples();s[10].round=1900;
  assert.throws(()=>assessExtendedRetention(s),/invalid_sample/);
  assert.throws(()=>assessExtendedRetention(s.slice(0,10)),/invalid_sample_count/);
});
test('extended diagnostic CLI is explicit, bounded and distinct from default',()=>{
  assert.deepEqual(memoryGateOptions([]),{nativeDiagnostic:false,extendedDiagnostic:false});
  assert.deepEqual(memoryGateOptions(['--native-diagnostic']),{nativeDiagnostic:true,extendedDiagnostic:false});
  assert.deepEqual(memoryGateOptions(['--extended-native-diagnostic']),{nativeDiagnostic:true,extendedDiagnostic:true});
  assert.deepEqual(memoryGateOptions(['--extended-fetch-diagnostic']),{nativeDiagnostic:false,extendedDiagnostic:true});
  for(const args of [['--extended'],['--native-diagnostic','--extended-fetch-diagnostic'],['--rounds','1000000']])assert.throws(()=>memoryGateOptions(args),/invalid_option/);
});
test('diagnostic API rejects truthy non-boolean mode rather than starting network work',async()=>{
  await assert.rejects(memoryGate({nativeDiagnostic:'yes'}),/invalid_option/);
  await assert.rejects(memoryGate({extendedDiagnostic:1}),/invalid_option/);
});
