import test from 'node:test';
import assert from 'node:assert/strict';
import {testSummary} from '../scripts/preflight.mjs';
const summary='# tests 342\n# suites 0\n# pass 342\n# fail 0\n# cancelled 0\n# skipped 0\n# todo 0\n';
test('preflight recognizes full passing TAP summary',()=>assert.equal(testSummary({status:0,stdout:summary}).pass,342));
test('preflight supports Windows CRLF',()=>assert.equal(testSummary({status:0,stdout:summary.replaceAll('\n','\r\n')}).tests,342));
for(const [label,status,stdout] of [['nonzero exit',1,summary],['skip',0,summary.replace('# skipped 0','# skipped 1')],['cancelled',0,summary.replace('# cancelled 0','# cancelled 1')],['todo',0,summary.replace('# todo 0','# todo 1')],['missing summary',0,'ok'],['duplicate summary',0,summary+summary],['missing tests',0,summary.replaceAll('342','1')],['wrong pass count',0,summary.replace('# pass 342','# pass 329')]])test('preflight fails closed on '+label,()=>assert.throws(()=>testSummary({status,stdout})));
