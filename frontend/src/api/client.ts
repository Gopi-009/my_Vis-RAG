import type { DocumentRecord, Job, QueryResult, System } from "./types";

export const API = import.meta.env.VITE_API_URL ?? (import.meta.env.DEV ? "http://127.0.0.1:8000" : "");

async function request<T>(path: string, init?: RequestInit, timeoutMs = 30_000): Promise<T> {
  const controller = new AbortController();
  const timer = window.setTimeout(() => controller.abort(), timeoutMs);
  try {
    const response = await fetch(`${API}${path}`, { ...init, signal: controller.signal });
    const data = await response.json().catch(() => ({}));
    if (!response.ok) {
      const detail = data.detail?.error?.message || data.detail || "The request could not be completed.";
      throw new Error(detail);
    }
    return data as T;
  } finally { window.clearTimeout(timer); }
}

export const client = {
  system: () => request<System>("/api/system"),
  enableModels: () => request<System>("/api/models/enable", { method: "POST" }, 30 * 60_000),
  documents: () => request<DocumentRecord[]>("/api/documents"),
  upload: (files: File[]) => { const form = new FormData(); files.forEach((file) => form.append("files", file)); return request<{ document_id: string; job_id: string }[]>("/api/documents", { method: "POST", body: form }); },
  job: (id: string) => request<Job>(`/api/jobs/${id}`),
  remove: (id: string) => request<{ deleted: string }>(`/api/documents/${id}`, { method: "DELETE" }),
  clear: () => request<{ indexed_pages: number }>("/api/collection", { method: "DELETE" }),
  query: (question: string, documentIds: string[], generatorMode: string, history: { role: "user" | "assistant"; content: string }[] = []) => request<QueryResult>("/api/query", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ question, document_ids: documentIds.length ? documentIds : undefined, generator_mode: generatorMode, history }) }, 10 * 60_000),
};
