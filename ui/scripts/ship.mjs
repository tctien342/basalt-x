#!/usr/bin/env node
// ship.mjs — copies the ui/dist build into ../serve/web ADDITIVELY.
//
// Every file dist/ contains overwrites its serve/web/ counterpart; legacy
// serve/web files dist/ does not contain are never touched or deleted (they
// go away only at the cutover task). The bridge handler (serve/handler.py)
// serves serve/web/ under /web/ plus the page URLs, and the git-archive
// release flow ships it unchanged — that is the whole deploy contract
// (DESIGN.md §2, plan Global Constraints).
//
// Usage: npm run build && node scripts/ship.mjs
import { cp, mkdir, readdir, stat } from "node:fs/promises";
import path from "node:path";
import { fileURLToPath } from "node:url";

const uiRoot = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "..");
const dist = path.join(uiRoot, "dist");
const dest = path.resolve(uiRoot, "..", "serve", "web");

async function* walk(dir, prefix = "") {
  for (const entry of await readdir(dir, { withFileTypes: true })) {
    const rel = prefix ? `${prefix}/${entry.name}` : entry.name;
    const abs = path.join(dir, entry.name);
    if (entry.isDirectory()) yield* walk(abs, rel);
    else if (entry.isFile()) yield { rel, abs };
  }
}

try {
  await stat(dist);
} catch {
  console.error("ship: ui/dist missing — run `npm run build` first.");
  process.exit(1);
}

let count = 0;
for await (const file of walk(dist)) {
  const target = path.join(dest, file.rel);
  await mkdir(path.dirname(target), { recursive: true });
  await cp(file.abs, target);
  count += 1;
}
console.log(`ship: ${count} files ${dist} -> ${dest} (additive; legacy files kept)`);