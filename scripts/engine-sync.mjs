// @ts-check
// Copies the RC-frozen SumAI Agent package into engine/ byte for byte and pins it.
// The web app never edits engine/: improvements go to the Agent repository first and
// arrive here through this script, so Agent and Web cannot drift into two engines.
//
//   node scripts/engine-sync.mjs <path-to-agent-checkout>
import {cpSync, rmSync, writeFileSync, existsSync} from 'node:fs';
import {join, resolve} from 'node:path';
import {execFileSync} from 'node:child_process';
import {fileURLToPath, pathToFileURL} from 'node:url';

const root = fileURLToPath(new URL('..', import.meta.url));
const source = process.argv[2];
if (!source) {
  console.error('usage: node scripts/engine-sync.mjs <agent-checkout>');
  process.exit(1);
}
const checkout = resolve(source);
const pkg = join(checkout, 'package');
if (!existsSync(join(pkg, 'MANIFEST.sha256'))) throw new Error('agent package not found in checkout');
const git = (/** @type {string[]} */ ...args) => execFileSync('git', ['-C', checkout, ...args], {encoding: 'utf8'}).trim();
if (git('status', '--porcelain', '--', 'package')) throw new Error('agent package has uncommitted changes');

const {verifyPackage} = await import(pathToFileURL(join(pkg, 'scripts/integrity.mjs')).href);
const verified = await verifyPackage(pkg);
const target = join(root, 'engine');
rmSync(target, {recursive: true, force: true});
cpSync(pkg, target, {recursive: true});
const {release} = await import(pathToFileURL(join(target, 'scripts/release-info.mjs')).href);
const lock = {
  schemaVersion: 1,
  repository: 'https://github.com/fatihcayiroglu/SumAI-Agent-CI-rc12-test',
  branch: 'sumai-agent-rc103-quality-cost-routing',
  commit: git('rev-parse', 'HEAD'),
  version: release.version,
  files: verified.files,
  manifestSha256: verified.manifestSha256,
};
writeFileSync(join(root, 'engine.lock.json'), JSON.stringify(lock, null, 2) + '\n');
console.log(JSON.stringify(lock, null, 2));
