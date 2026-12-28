// @ts-check
// Production build: bundles the page's modules into dist/ with content-hashed names.
import {build} from 'esbuild';
import {copyFileSync, mkdirSync, readFileSync, readdirSync, rmSync, writeFileSync} from 'node:fs';
import {basename, join} from 'node:path';
import {fileURLToPath} from 'node:url';

const root = fileURLToPath(new URL('..', import.meta.url)), from = join(root, 'public'), out = join(root, 'dist');
rmSync(out, {recursive: true, force: true});
mkdirSync(out, {recursive: true});
const {metafile, warnings} = await build({
  entryPoints: {app: join(from, 'js/app.js'), boot: join(from, 'js/boot.js'), style: join(from, 'css/app.css')},
  bundle: true, minify: true, format: 'esm', target: ['es2022'], entryNames: '[name]-[hash]', outdir: out, metafile: true, logLevel: 'warning', legalComments: 'none',
});
if (warnings.length) throw new Error('build produced warnings');
const names = Object.keys(metafile.outputs).map(p => basename(p));
const asset = (/** @type {string} */ prefix) => names.find(n => n.startsWith(prefix + '-')) ?? (() => { throw new Error('missing asset ' + prefix); })();
let html = readFileSync(join(from, 'index.html'), 'utf8');
for (const [source, prefix] of [['css/app.css', 'style'], ['js/boot.js', 'boot'], ['js/app.js', 'app']]) {
  if (html.split(`"${source}"`).length !== 2) throw new Error('index.html must reference ' + source + ' once');
  html = html.replace(`"${source}"`, `"${asset(prefix)}"`);
}
writeFileSync(join(out, 'index.html'), html);
copyFileSync(join(from, 'favicon.svg'), join(out, 'favicon.svg'));

// Nothing that looks like a provider key or the name of a server secret may ship to browsers.
// The one AIza… value allowed is the public Firebase web identifier from firebase-config.js.
const publicId = /apiKey: '([^']+)'/.exec(readFileSync(join(from, 'js/firebase-config.js'), 'utf8'))?.[1] ?? '';
const secret = /sk-[A-Za-z0-9_-]{16,}|AIza[A-Za-z0-9_-]{30,}|gsk_[A-Za-z0-9]{20,}|xai-[A-Za-z0-9]{20,}|-----BEGIN|[A-Z]+_API_KEY|SUMAI_VAULT_KEY/g;
for (const name of readdirSync(out)) {
  const text = readFileSync(join(out, name), 'utf8'), hit = (text.match(secret) ?? []).find(m => m !== publicId);
  if (hit) throw new Error(`secret-like text in ${name}`);
}
console.log(names.map(n => `${n} ${readFileSync(join(out, n)).length} bytes`).join('\n'));
