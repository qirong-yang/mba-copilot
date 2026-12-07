// Render the real folder component and exercise its summary callback without adding a
// browser/testing dependency. JSX is compiled with the project's existing TypeScript.
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { createRequire } from 'node:module';
import { dirname, resolve } from 'node:path';
import test from 'node:test';
import { fileURLToPath } from 'node:url';
import React from 'react';
import { renderToStaticMarkup } from 'react-dom/server';
import jsxRuntime from 'react/jsx-runtime';
import ts from 'typescript';

const root = fileURLToPath(new URL('../', import.meta.url));
const requirePackage = createRequire(import.meta.url);

function renderTree(overrides = {}) {
  const buttons = [];
  const requestedFolders = [];
  const modules = new Map();
  const runtime = { ...jsxRuntime };
  for (const method of ['jsx', 'jsxs']) {
    runtime[method] = (type, props, ...rest) => {
      if (type === 'button' && props['aria-label']?.startsWith('Generate Summary for ')) buttons.push(props);
      return jsxRuntime[method](type, props, ...rest);
    };
  }
  function load(filename) {
    if (modules.has(filename)) return modules.get(filename);
    const output = ts.transpileModule(readFileSync(filename, 'utf8'), {
      compilerOptions: { jsx: ts.JsxEmit.ReactJSX, module: ts.ModuleKind.CommonJS, esModuleInterop: true },
    }).outputText;
    const compiledModule = { exports: {} };
    modules.set(filename, compiledModule.exports);
    const require = (name) => {
      if (name === 'react/jsx-runtime') return runtime;
      if (name.startsWith('@/')) return load(resolve(root, `${name.slice(2)}.ts`));
      if (name.startsWith('.')) return load(resolve(dirname(filename), `${name}.ts`));
      return requirePackage(name);
    };
    new Function('require', 'module', 'exports', output)(require, compiledModule, compiledModule.exports);
    modules.set(filename, compiledModule.exports);
    return compiledModule.exports;
  }
  const DocumentTree = load(resolve(root, 'app/components/DocumentTree.tsx')).default;
  const html = renderToStaticMarkup(React.createElement(DocumentTree, {
    documents: [{ id: 'doc', filename: 'Strategy/Case.txt', chunks: 2, uploaded_at: 'today' }],
    selectedIds: [], folders: [], working: null,
    onSelectionChange() {}, onDelete() {}, onFoldersChange() {}, onMove() {}, onWorkingChange() {},
    onGenerateSummary: (folder) => requestedFolders.push(folder), ...overrides,
  }));
  return { html, buttons, requestedFolders };
}

test('a collapsed folder has a visible labeled Generate Summary button wired to that folder', () => {
  const { html, buttons, requestedFolders } = renderTree();
  assert.equal(buttons.length, 1);
  assert.match(html, /Generate Summary<\/button>/);
  assert.equal(buttons[0].disabled, false);
  assert.ok(!buttons[0].className.includes('opacity-0'));
  assert.ok(!buttons[0].className.includes('group-hover:'));
  buttons[0].onClick();
  assert.deepEqual(requestedFolders, ['Strategy']);
  assert.doesNotMatch(html, /Mind Map/);
  assert.match(html, /New folder/);
  assert.match(html, /Rename folder/);
  assert.match(html, /Delete folder/);
});

test('the summary control remains visible for empty folders and explains why it is disabled', () => {
  const { html, buttons } = renderTree({ documents: [], folders: ['Empty'] });
  assert.match(html, /Generate Summary<\/button>/);
  assert.equal(buttons[0].disabled, true);
  assert.match(buttons[0].title, /Upload or move documents/);
});
