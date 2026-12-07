export interface SummaryItem {
  id: string;
  title: string;
  text: string;
  citations: string[];
}

export interface FolderSummaryData {
  sections: { title: string; items: SummaryItem[] }[];
  generated_at: number;
}

export interface FolderSummaryProgress {
  job_id: string;
  folder: string;
  documents: number;
  passages: number;
  completed: number;
  total: number;
  source_documents: { id: string; filename: string }[];
  summary: FolderSummaryData | null;
}

/** The visible folder identity, including subfolders and changes to document paths. */
export function folderFingerprint(folder: string, documents: { id: string; filename: string; chunks: number; uploaded_at: string }[]): string {
  return JSON.stringify(documents.filter((doc) => doc.filename.startsWith(`${folder}/`))
    .map((doc) => [doc.id, doc.filename, doc.chunks, doc.uploaded_at]).sort((a, b) => String(a[0]).localeCompare(String(b[0]))));
}
