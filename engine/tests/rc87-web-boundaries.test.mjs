// RC87: the portable core that a future SumAI Web build may reuse must stay free of Node-only
// APIs. This test pins the boundary documented in references/web-integration-boundaries.md.
import test from 'node:test';
import assert from 'node:assert/strict';
import {readFileSync} from 'node:fs';
import {fileURLToPath} from 'node:url';
import {join} from 'node:path';
const dir=fileURLToPath(new URL('../scripts/',import.meta.url));
export const PORTABLE_CORE=['completion','cost-policy','credentials','dense-array','estimate','metrics-data','plans','policy','pricing','privacy-policy','providers','recovery','release-info','request-data','resilience','schema-check','strict-json'];
const source=name=>readFileSync(join(dir,name+'.mjs'),'utf8');
const imports=text=>[...text.matchAll(/(?:^|[\s;])(?:import|export)\s[^'"]*?from\s*['"]([^'"]+)['"]|import\(\s*['"]([^'"]+)['"]\s*\)|^import\s*['"]([^'"]+)['"]/gm)].map(m=>m[1]??m[2]??m[3]);

test('portable core modules import only other portable core modules',()=>{
  for(const name of PORTABLE_CORE){
    for(const spec of imports(source(name))){
      assert.ok(spec.startsWith('./')&&spec.endsWith('.mjs'),`${name} imports non-local ${spec}`);
      assert.ok(PORTABLE_CORE.includes(spec.slice(2,-4)),`${name} imports ${spec}, which is outside the portable core`);
    }
  }
});
test('portable core modules avoid Node-only globals and dynamic code loading',()=>{
  for(const name of PORTABLE_CORE){
    const text=source(name);
    for(const banned of [/\bBuffer\b/,/\bprocess\./,/\brequire\(/,/\bimport\(/,/\b__dirname\b/,/\bnode:/])assert.ok(!banned.test(text),`${name} uses ${banned}`);
  }
});
test('the boundary document lists exactly the portable core',()=>{
  const doc=readFileSync(fileURLToPath(new URL('../references/web-integration-boundaries.md',import.meta.url)),'utf8');
  const section=doc.slice(doc.indexOf('## Portable core'),doc.indexOf('## Node-bound'));
  assert.ok(section.length>0);
  const listed=[...section.matchAll(/^- `scripts\/([a-z-]+)\.mjs`/gm)].map(m=>m[1]);
  assert.deepEqual([...new Set(listed)].sort(),[...PORTABLE_CORE].sort());
});
