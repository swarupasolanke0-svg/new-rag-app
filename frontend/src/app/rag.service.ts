import { Injectable } from '@angular/core';
import { HttpClient } from '@angular/common/http';
import { Observable } from 'rxjs';

import { API } from './config';

export interface Doc { id: string; name: string; added: string; chunks: number; }
export interface Source { n: number; doc: string; page: number | null; text: string; }
export interface Turn { role: 'user' | 'assistant'; content: string; sources?: Source[]; }
export type AskEvent =
  | { type: 'sources'; sources: Source[] }
  | { type: 'token'; content: string }
  | { type: 'done' }
  | { type: 'error'; detail: string };

@Injectable({ providedIn: 'root' })
export class RagService {
  constructor(private http: HttpClient) {}

  list() { return this.http.get<Doc[]>(`${API}/documents`); }
  remove(id: string) { return this.http.delete(`${API}/documents/${id}`); }
  upload(file: File) {
    const fd = new FormData();
    fd.append('file', file);
    return this.http.post<Doc>(`${API}/documents`, fd);
  }

  /** POST + SSE via fetch (EventSource cannot POST). */
  ask(question: string, docIds: string[], history: Turn[]): Observable<AskEvent> {
    return new Observable<AskEvent>(sub => {
      const ctrl = new AbortController();
      (async () => {
        try {
          const res = await fetch(`${API}/ask`, {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({
              question,
              doc_ids: docIds.length ? docIds : null,
              history: history.map(h => ({ role: h.role, content: h.content })),
            }),
            signal: ctrl.signal,
          });
          if (!res.ok || !res.body) {
            let detail = `HTTP ${res.status}`;
            try { detail = (await res.json()).detail ?? detail; } catch {}
            throw new Error(detail);
          }
          const reader = res.body.getReader();
          const dec = new TextDecoder();
          let buf = '';
          for (;;) {
            const { value, done } = await reader.read();
            if (done) break;
            buf += dec.decode(value, { stream: true });
            const parts = buf.split('\n\n');
            buf = parts.pop()!;
            for (const p of parts) {
              if (p.startsWith('data: ')) sub.next(JSON.parse(p.slice(6)) as AskEvent);
            }
          }
          sub.complete();
        } catch (e) {
          if (!ctrl.signal.aborted) sub.error(e);
        }
      })();
      return () => ctrl.abort();
    });
  }
}
