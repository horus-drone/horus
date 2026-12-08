import assert from "node:assert/strict";
import { readFileSync, readdirSync } from "node:fs";
import { join } from "node:path";
import { test } from "node:test";
import { fileURLToPath } from "node:url";

const srcDir = fileURLToPath(new URL("../src/", import.meta.url));
const tokens = readFileSync(join(srcDir, "styles/tokens.css"), "utf8");

const componentFiles = readdirSync(srcDir, { recursive: true, withFileTypes: true })
  .filter((entry) => entry.isFile() && entry.name.endsWith(".tsx"))
  .map((entry) => join(entry.parentPath, entry.name));
const components = new Map(componentFiles.map((path) => [path, readFileSync(path, "utf8")]));

test("tokens.css is the single source for the semantic radius scale", () => {
  for (const level of ["mark", "chip", "control", "card", "panel", "sheet", "full"]) {
    assert.match(tokens, new RegExp(`--radius-${level}:`), `missing --radius-${level}`);
  }
  for (const level of ["mark", "chip", "control", "card", "panel", "sheet"]) {
    assert.match(tokens, new RegExp(`--horus-base-${level}:`), `missing base token for ${level}`);
  }
  assert.doesNotMatch(tokens, /--radius-(xs|sm|md|lg|xl|2xl|3xl):/, "legacy t-shirt scale is still defined");
});

test("continuous corners are opt-in with a tuned scale and circular fallback", () => {
  assert.match(tokens, /@supports \(corner-shape: squircle\)/);
  assert.match(tokens, /corner-shape: squircle/);
  assert.match(tokens, /--horus-corner-scale: 1\.84/);
  assert.match(tokens, /\.rounded-full\s*\{[^}]*corner-shape: round/, "capsules must stay round");
});

test("concentric inset groups share one helper", () => {
  assert.match(tokens, /--horus-gap-inset: 5px/);
  assert.match(tokens, /--horus-gap-strip: 6px/);
  assert.match(tokens, /\.horus-toolbar \{/);
  assert.match(tokens, /\.horus-strip \{/);
  assert.match(tokens, /max\(/, "inner radius must be clamped by the concentric formula");
  for (const name of ["SegmentedControl.tsx", "TacticalMap.tsx", "VisualStage.tsx", "FlightSettingsPanel.tsx"]) {
    const source = [...components.entries()].find(([path]) => path.endsWith(name))?.[1] ?? "";
    assert.ok(source.includes("horus-toolbar"), `${name} should use horus-toolbar`);
  }
  const lightbox = [...components.values()].find((source) => source.includes("horus-strip")) ?? "";
  assert.ok(lightbox.includes("horus-strip"), "media strip should use horus-strip");
});

test("components use only semantic radius utilities and no arbitrary values", () => {
  const allowed = new Set([
    "rounded-mark",
    "rounded-chip",
    "rounded-control",
    "rounded-card",
    "rounded-panel",
    "rounded-sheet",
    "rounded-t-sheet",
    "rounded-tl-mark",
    "rounded-tr-mark",
    "rounded-bl-mark",
    "rounded-br-mark",
    "rounded-full",
  ]);
  for (const [path, source] of components) {
    assert.doesNotMatch(source, /\brounded-(xs|sm|md|lg|xl|2xl|3xl)\b/, `${path} uses a legacy radius`);
    assert.doesNotMatch(source, /\brounded(?!-)/, `${path} uses a bare rounded`);
    assert.doesNotMatch(source, /\brounded-\[/, `${path} uses an arbitrary radius`);
    assert.doesNotMatch(source, /\bshadow-\[/, `${path} uses an arbitrary shadow`);
    assert.doesNotMatch(source, /\bdrop-shadow-\[/, `${path} uses an arbitrary drop shadow`);
    assert.doesNotMatch(source, /\bborder-\[/, `${path} uses an arbitrary border width`);
    for (const match of source.matchAll(/\brounded(?:-[a-z0-9]+)+\b/g)) {
      assert.ok(allowed.has(match[0]), `${path} uses unexpected ${match[0]}`);
    }
  }
});

test("custom shadows used by components are defined in tokens.css", () => {
  const builtin = new Set(["xs", "sm", "md", "lg", "xl", "2xl", "none"]);
  for (const [path, source] of components) {
    for (const match of source.matchAll(/(?<![\w-])shadow-([a-z][a-z0-9-]*)/g)) {
      if (builtin.has(match[1])) continue;
      assert.ok(tokens.includes(`--shadow-${match[1]}:`), `${path} uses undefined shadow token ${match[1]}`);
    }
    if (source.includes("drop-shadow-fps")) {
      assert.ok(tokens.includes("--drop-shadow-fps:"), "drop-shadow-fps token missing");
    }
  }
});

test("focus ring size and offset come from shared tokens", () => {
  assert.match(tokens, /--horus-focus-width: 2px/);
  assert.match(tokens, /outline: var\(--horus-focus-width\) solid/);
  assert.doesNotMatch(tokens, /outline-offset: 3px/, "switch-specific focus offset should be gone");
});
