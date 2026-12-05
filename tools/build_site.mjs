import fs from 'node:fs/promises';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

const root = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '..');
const output = path.join(root, 'dist');
const runtimeSource = path.join(root, 'node_modules', 'onnxruntime-web', 'dist');
const runtimeOutput = path.join(output, 'vendor', 'onnxruntime');

const skipped = new Set([
  '.git', '.vercel', 'node_modules', 'dist',
  '.venv-include-export', '.venv', 'tools', 'api'
]);

await fs.rm(output, { recursive: true, force: true });
await fs.mkdir(output, { recursive: true });

// Copy the site's static content while leaving Vercel API functions in the
// project-root /api directory so Vercel can continue deploying /api/ask.js.
for (const entry of await fs.readdir(root, { withFileTypes: true })) {
  if (skipped.has(entry.name) || entry.name === 'package.json' || entry.name === 'package-lock.json' || entry.name === 'vercel.json') continue;
  const source = path.join(root, entry.name);
  const destination = path.join(output, entry.name);
  if (entry.isDirectory()) {
    await fs.cp(source, destination, { recursive: true });
  } else if (entry.isFile()) {
    await fs.copyFile(source, destination);
  }
}

// Ship the classic browser build locally (same origin) instead of importing
// ONNX Runtime dynamically from third-party CDNs on the phone.
const runtimeScript = path.join(runtimeSource, 'ort.min.js');
try {
  await fs.access(runtimeScript);
} catch {
  throw new Error('onnxruntime-web is not installed. Run npm install before npm run build.');
}
await fs.mkdir(runtimeOutput, { recursive: true });
await fs.copyFile(runtimeScript, path.join(runtimeOutput, 'ort.min.js'));

// Copy every runtime WASM loader/binary so both the WASM CPU fallback and
// WebGPU's JSEP support can resolve their assets from the same-origin folder.
const runtimeFiles = await fs.readdir(runtimeSource);
const copied = [];
for (const name of runtimeFiles) {
  if (!name.startsWith('ort-wasm')) continue;
  if (!/\.(?:wasm|mjs|js)$/.test(name)) continue;
  await fs.copyFile(path.join(runtimeSource, name), path.join(runtimeOutput, name));
  copied.push(name);
}
if (!copied.some((name) => name.endsWith('.wasm'))) {
  throw new Error('No ONNX Runtime WASM binaries were found in the installed npm package.');
}

console.log(`Bridge site built in ${path.relative(root, output)}.`);
console.log(`Self-hosted ONNX Runtime: ${copied.length + 1} files copied to /vendor/onnxruntime/.`);
console.log('Keep the existing project-root api/ directory; Vercel deploys its serverless functions separately.');
