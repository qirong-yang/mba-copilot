import assert from 'node:assert/strict';
import test from 'node:test';
import { withUploadStorageCheck } from './diagnostics.ts';

test('storage health comes from the upload server, not Python’s separate local settings', () => {
  const backend = { ok: false, checks: [
    { name: 'OpenAI API key', ok: true, detail: 'Set.' },
    { name: 'Pinecone index', ok: true, detail: 'Ready.' },
    { name: 'Vercel Blob storage', ok: false, detail: 'Python has no Blob credential.' },
  ] };
  const result = withUploadStorageCheck(backend, true);
  assert.equal(result.ok, true);
  assert.equal(result.checks.filter((check) => check.name === 'Vercel Blob storage').length, 1);
  assert.equal(backend.checks[2].ok, false);
});

test('a configured upload server never hides an AI or Pinecone problem', () => {
  const backend = { ok: false, checks: [{ name: 'Pinecone index', ok: false, detail: 'Wrong dimension.' }] };
  const result = withUploadStorageCheck(backend, true);
  assert.equal(result.ok, false);
  assert.deepEqual(result.checks[0], backend.checks[0]);
});

test('missing upload settings still produce a clear warning independently of folder summaries', () => {
  const result = withUploadStorageCheck({ ok: true, checks: [] }, false);
  assert.equal(result.ok, false);
  assert.equal(result.checks[0].name, 'Vercel Blob storage');
  assert.match(result.checks[0].detail, /local server/);
  assert.match(result.checks[0].detail, /folder summaries remain available/);
});
