import { Component, ElementRef, OnInit, ViewChild } from '@angular/core';
import { FormsModule } from '@angular/forms';
import { Doc, RagService, Turn } from './rag.service';

@Component({
  selector: 'app-root',
  standalone: true,
  imports: [FormsModule],
  templateUrl: './app.component.html',
  styleUrl: './app.component.css',
})
export class AppComponent implements OnInit {
  @ViewChild('scroll') scroll?: ElementRef<HTMLDivElement>;

  docs: Doc[] = [];
  selected = new Set<string>();   // empty = search all documents
  turns: Turn[] = [];
  question = '';
  busy = false;
  uploading = false;
  dragging = false;
  error = '';

  constructor(private rag: RagService) {}

  ngOnInit() { this.refresh(); }

  refresh() {
    this.rag.list().subscribe({
      next: d => { this.docs = d; this.selected.forEach(id => { if (!d.find(x => x.id === id)) this.selected.delete(id); }); },
      error: () => (this.error = 'Cannot reach the API on :8000. Is uvicorn running?'),
    });
  }

  onPick(ev: Event) {
    const input = ev.target as HTMLInputElement;
    this.uploadAll(Array.from(input.files ?? []));
    input.value = '';
  }

  onDrop(ev: DragEvent) {
    ev.preventDefault();
    this.dragging = false;
    this.uploadAll(Array.from(ev.dataTransfer?.files ?? []));
  }

  private async uploadAll(files: File[]) {
    this.error = '';
    this.uploading = true;
    for (const f of files) {
      try { await new Promise<void>((ok, fail) => this.rag.upload(f).subscribe({ next: () => ok(), error: e => fail(e) })); }
      catch (e: any) { this.error = `${f.name}: ${e?.error?.detail ?? 'upload failed'}`; }
    }
    this.uploading = false;
    this.refresh();
  }

  toggle(id: string) { this.selected.has(id) ? this.selected.delete(id) : this.selected.add(id); }

  remove(d: Doc) {
    this.rag.remove(d.id).subscribe(() => { this.selected.delete(d.id); this.refresh(); });
  }

  clearChat() { this.turns = []; this.error = ''; }

  send() {
    const q = this.question.trim();
    if (!q || this.busy) return;
    this.question = '';
    this.error = '';
    const history = this.turns.filter(t => t.content);
    this.turns.push({ role: 'user', content: q });
    const answer: Turn = { role: 'assistant', content: '', sources: [] };
    this.turns.push(answer);
    this.busy = true;
    this.scrollDown();

    this.rag.ask(q, [...this.selected], history).subscribe({
      next: ev => {
        if (ev.type === 'sources') answer.sources = ev.sources;
        else if (ev.type === 'token') { answer.content += ev.content; this.scrollDown(); }
        else if (ev.type === 'error') this.error = ev.detail;
      },
      error: e => { this.busy = false; this.error = e?.message ?? String(e); if (!answer.content) this.turns.pop(); },
      complete: () => (this.busy = false),
    });
  }

  private scrollDown() {
    setTimeout(() => { const el = this.scroll?.nativeElement; if (el) el.scrollTop = el.scrollHeight; });
  }
}
