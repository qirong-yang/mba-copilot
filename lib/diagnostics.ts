import type { DiagnosticsResult } from '../app/types.ts';

/** Blob uploads run in Next.js, whose local settings can differ from Python's.
 * Replace only that check; retain every AI/index failure from the backend.
 */
export function withUploadStorageCheck(result: DiagnosticsResult, configured: boolean): DiagnosticsResult {
  const checks = result.checks.filter((check) => check.name !== 'Vercel Blob storage');
  checks.push({
    name: 'Vercel Blob storage',
    ok: configured,
    detail: configured
      ? 'Configured in the upload server.'
      : 'The upload server has no connected Blob store settings. Connect a Private store in your Vercel project’s Storage tab. For a local preview, restart the local server after configuring storage. This affects large-file uploads; existing documents and folder summaries remain available.',
  });
  return { ...result, checks, ok: checks.every((check) => check.ok) };
}
