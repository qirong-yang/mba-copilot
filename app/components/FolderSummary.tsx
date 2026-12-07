'use client';

import { BookOpen, FileText, Loader2, RefreshCw, X } from 'lucide-react';
import { useCallback, useEffect, useId, useRef, useState } from 'react';
import { folderFingerprint, type FolderSummaryProgress, type SummaryItem } from '@/lib/folder-summary';
import type { Document } from '../types';

interface Props {
  folder: string;
  documents: Document[];
  onClose: () => void;
}

interface Source {
  id: string;
  filename: string;
  passage: number;
  text: string;
}

class SummaryError extends Error {
  status: number;
  constructor(message: string, status: number) { super(message); this.status = status; }
}

function pause(signal: AbortSignal): Promise<void> {
  return new Promise((resolve, reject) => {
    if (signal.aborted) { reject(new DOMException('Aborted', 'AbortError')); return; }
    const abort = () => { clearTimeout(timer); reject(new DOMException('Aborted', 'AbortError')); };
    const timer = setTimeout(() => { signal.removeEventListener('abort', abort); resolve(); }, 1500);
    signal.addEventListener('abort', abort, { once: true });
  });
}

async function api<T>(path: string, body: unknown, signal: AbortSignal): Promise<T> {
  for (let attempt = 0; attempt < 3; attempt += 1) {
    const response = await fetch(`/api/backend/folder-summary/${path}`, {
      method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(body), signal,
    });
    const data = await response.json().catch(() => ({}));
    if (response.status === 409 && /still saving/.test(data.detail ?? '') && attempt < 2) {
      await pause(signal); continue;
    }
    if (!response.ok) throw new SummaryError(response.status === 401 ? 'Please sign in again.' : data.detail || data.error || 'Could not load this summary. Please retry.', response.status);
    return data;
  }
  throw new Error('The summary is still saving. Please retry in a moment.');
}

function SourcePassages({ jobId, item, disabled }: { jobId: string; item: SummaryItem; disabled: boolean }) {
  const [sources, setSources] = useState<Source[] | null>(null);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const controller = useRef<AbortController | null>(null);
  useEffect(() => () => controller.current?.abort(), []);
  const load = async () => {
    controller.current?.abort();
    const run = new AbortController(); controller.current = run;
    setBusy(true); setError(null);
    try {
      const data = await api<{ sources: Source[] }>('citations', { job_id: jobId, item_id: item.id }, run.signal);
      setSources(data.sources);
    } catch (err) {
      if (!run.signal.aborted) setError(err instanceof Error ? err.message : 'Could not load sources.');
    } finally {
      if (!run.signal.aborted) setBusy(false);
    }
  };
  return <details className="mt-3 text-xs" onToggle={(event) => {
    if (event.currentTarget.open && sources === null && !busy && !disabled) void load();
  }}>
    <summary className="cursor-pointer font-semibold text-columbia-700">View source passages ({item.citations.length})</summary>
    {disabled ? <p className="mt-2 text-amber-800">Regenerate the summary after folder changes to view current sources.</p> : <div className="mt-3 space-y-3">
      {busy && <p className="flex items-center gap-2 text-slate-500"><Loader2 className="h-3 w-3 animate-spin" />Loading original passages…</p>}
      {error && <p role="alert" className="text-red-700">{error}<button onClick={() => void load()} className="ml-2 underline">Retry</button></p>}
      {sources?.map((source) => <blockquote key={source.id} className="rounded-xl border border-slate-200 bg-slate-50 p-4">
        <p className="mb-2 break-words font-semibold text-slate-700">{source.filename} · Passage {source.passage}</p>
        <p className="whitespace-pre-wrap leading-6 text-slate-600">{source.text}</p>
      </blockquote>)}
    </div>}
  </details>;
}

export default function FolderSummary({ folder, documents, onClose }: Props) {
  const titleId = useId();
  const dialog = useRef<HTMLDialogElement>(null);
  const controller = useRef<AbortController | null>(null);
  const [progress, setProgress] = useState<FolderSummaryProgress | null>(null);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [fingerprint, setFingerprint] = useState(() => folderFingerprint(folder, documents));
  const stale = fingerprint !== folderFingerprint(folder, documents);

  const generate = useCallback(async (regenerate = false) => {
    controller.current?.abort();
    const run = new AbortController(); controller.current = run;
    setBusy(true); setError(null); setProgress(null);
    setFingerprint(folderFingerprint(folder, documents));
    try {
      let next = await api<FolderSummaryProgress>('start', { folder, regenerate }, run.signal);
      setProgress(next);
      let retries = 0;
      while (!next.summary) {
        await pause(run.signal);
        try {
          next = await api<FolderSummaryProgress>('step', { job_id: next.job_id }, run.signal);
          retries = 0;
        } catch (err) {
          if (err instanceof SummaryError && retries < 1 && [422, 429, 502, 503, 504].includes(err.status)) {
            retries += 1; continue;
          }
          throw err;
        }
        setProgress(next);
      }
    } catch (err) {
      if (!run.signal.aborted) setError(err instanceof Error ? err.message : 'Could not generate this summary.');
    } finally {
      if (!run.signal.aborted) setBusy(false);
    }
  }, [folder, documents]);

  const initialGenerate = useRef(generate);
  useEffect(() => {
    const previousFocus = document.activeElement as HTMLElement | null;
    dialog.current?.showModal();
    void initialGenerate.current();
    return () => { controller.current?.abort(); previousFocus?.focus(); };
  }, []);

  const percent = progress ? Math.round(progress.completed / progress.total * 100) : 0;
  const sourceNames = (item: SummaryItem) => [...new Set(item.citations.map((ref) => {
    const docId = ref.slice(0, ref.lastIndexOf('_chunk_'));
    return progress?.source_documents.find((doc) => doc.id === docId)?.filename ?? 'Document source';
  }))];

  return <dialog ref={dialog} aria-labelledby={titleId} onCancel={(event) => { event.preventDefault(); onClose(); }} className="folder-summary-dialog m-auto h-[90dvh] w-[94vw] max-w-4xl overflow-hidden rounded-2xl bg-white p-0 text-slate-800 shadow-2xl">
    <div className="flex h-full flex-col">
      <header className="flex items-start justify-between gap-3 border-b border-slate-200 p-5 sm:px-8">
        <div className="flex min-w-0 items-start gap-3"><BookOpen className="mt-1 h-6 w-6 shrink-0 text-columbia-600" /><div className="min-w-0">
          <h2 id={titleId} className="text-xl font-bold">Folder Summary</h2>
          <p className="mt-1 break-words text-sm text-slate-500">{folder} · Including subfolders</p>
        </div></div>
        <button onClick={onClose} aria-label="Close folder summary" className="shrink-0 rounded-lg p-2 hover:bg-slate-100"><X className="h-5 w-5" /></button>
      </header>
      <div className="flex-1 overflow-y-auto p-5 sm:p-8">
        {stale && <p role="status" className="mb-5 rounded-lg bg-amber-50 p-3 text-sm text-amber-900">Folder contents changed. Regenerate the summary to include the latest documents.</p>}
        {error && <div role="alert" className="rounded-xl border border-red-200 bg-red-50 p-5 text-sm text-red-800"><p>{error}</p><button onClick={() => void generate()} className="mt-3 rounded-lg bg-white px-4 py-2 font-semibold shadow-sm">Retry / resume</button></div>}
        {busy && <div className="mx-auto max-w-md py-16 text-center" role="status">
          <Loader2 className="mx-auto mb-5 h-8 w-8 animate-spin text-columbia-600" />
          <h3 className="text-lg font-semibold">{progress ? 'Summarizing your folder' : 'Checking your documents'}</h3>
          <p className="mt-2 text-sm leading-6 text-slate-500">Reading every indexed passage and bringing the ideas together. Completed steps are saved if you close this window.</p>
          {progress && <><p className="mt-6 text-xs text-slate-500">{progress.documents} documents · {progress.passages} passages · {progress.completed} of {progress.total} steps</p><div role="progressbar" aria-label="Folder summary progress" aria-valuemin={0} aria-valuemax={100} aria-valuenow={percent} className="mt-3 h-2 overflow-hidden rounded-full bg-slate-100"><div className="h-full bg-columbia-600 transition-all" style={{ width: `${Math.max(3, percent)}%` }} /></div></>}
        </div>}
        {progress?.summary && <div key={progress.job_id}>
          <p className="mb-8 flex items-center gap-2 text-xs font-medium text-slate-500"><FileText className="h-4 w-4" />{progress.documents} documents · {progress.passages} passages processed · Grounded in your folder</p>
          <div className="space-y-9">{progress.summary.sections.map((section, index) => <section key={section.title} aria-labelledby={`${titleId}-${index}`}>
            <h3 id={`${titleId}-${index}`} className="mb-4 border-b border-slate-200 pb-3 text-lg font-bold text-columbia-800">{section.title}</h3>
            {section.items.length === 0 && <p className="text-sm italic text-slate-500">No supported items were identified in this category.</p>}
            <div className="space-y-5">{section.items.map((item) => <article key={item.id} className="border-l-2 border-columbia-100 pl-4">
              <h4 className="font-semibold text-slate-800">{item.title}</h4>
              <p className="mt-2 whitespace-pre-line text-sm leading-7 text-slate-600">{item.text}</p>
              <p className="mt-3 break-words text-xs leading-5 text-slate-500"><span className="font-semibold">Sources: </span>{sourceNames(item).join(' · ')}</p>
              <SourcePassages jobId={progress.job_id} item={item} disabled={stale} />
            </article>)}</div>
          </section>)}</div>
        </div>}
      </div>
      <footer className="flex flex-wrap items-center justify-between gap-3 border-t border-slate-200 bg-slate-50 px-5 py-4 sm:px-8">
        <p className="max-w-md text-xs leading-5 text-slate-500">AI-generated from your documents. Check the cited passages for context. Generation uses your AI allowance; unchanged summaries are reused.</p>
        {progress?.summary && <button onClick={() => void generate(true)} disabled={busy} className="flex items-center gap-2 rounded-lg border border-slate-300 bg-white px-4 py-2 text-sm font-semibold hover:bg-slate-100 disabled:opacity-50"><RefreshCw className="h-4 w-4" />Regenerate Summary</button>}
      </footer>
    </div>
  </dialog>;
}
