// @ts-check
// Fails when engine/ differs from the pinned Agent release in any byte.
import {readFileSync} from 'node:fs';
import {fileURLToPath} from 'node:url';
import {verifyPackage} from '../engine/scripts/integrity.mjs';
import {release} from '../engine/scripts/release-info.mjs';

const lock = JSON.parse(readFileSync(new URL('../engine.lock.json', import.meta.url), 'utf8'));
const actual = await verifyPackage(fileURLToPath(new URL('../engine', import.meta.url)));
if (actual.manifestSha256 !== lock.manifestSha256 || actual.files !== lock.files || release.version !== lock.version) {
  console.error('engine/ does not match engine.lock.json');
  process.exit(1);
}
console.log(`engine ${lock.version} @ ${lock.commit.slice(0, 7)}: ${actual.files} files verified`);
