import { ChangeEvent, DragEvent, FormEvent, useEffect, useMemo, useRef, useState } from "react";
import { FileText, Image, LoaderCircle, Menu, MessageSquarePlus, Moon, Paperclip, PanelLeftClose, Send, Sparkles, Sun, Trash2, UploadCloud, X } from "lucide-react";
import ReactMarkdown from "react-markdown";
import remarkGfm from "remark-gfm";
import { API, client } from "./api/client";
import type { DocumentRecord, Page, QueryResult, System } from "./api/types";
import "./styles.css";

const ACCEPT = ".pdf,.pptx,.docx,.png,.jpg,.jpeg,.webp";
const suggestions = ["Summarize this document", "What are the key findings?", "Explain the main chart"];
type ChatMessage = { id: string; role: "user" | "assistant"; content: string; result?: QueryResult };
type Chat = { id: string; title: string; updated: number; messages: ChatMessage[] };
const STORAGE_KEY = "smart-visrag-chats-v1";
const newChat = (): Chat => ({ id: crypto.randomUUID(), title: "New chat", updated: Date.now(), messages: [] });

export default function App() {
  const [documents, setDocuments] = useState<DocumentRecord[]>([]);
  const [system, setSystem] = useState<System | null>(null);
  const [chats, setChats] = useState<Chat[]>(() => {
    try { const value = JSON.parse(localStorage.getItem(STORAGE_KEY) || "[]") as Chat[]; return value.length ? value : [newChat()]; }
    catch { return [newChat()]; }
  });
  const [activeId, setActiveId] = useState(() => chats[0]?.id || "");
  const [question, setQuestion] = useState("");
  const [selected, setSelected] = useState<string[]>([]);
  const [jobs, setJobs] = useState<string[]>([]);
  const [busy, setBusy] = useState(false);
  const [enablingModels, setEnablingModels] = useState(false);
  const [useModels, setUseModels] = useState(false);
  const [offline, setOffline] = useState(false);
  const [error, setError] = useState("");
  const [sidebarOpen, setSidebarOpen] = useState(true);
  const [dark, setDark] = useState(false);
  const [viewer, setViewer] = useState<Page | null>(null);
  const input = useRef<HTMLInputElement>(null);
  const messageEnd = useRef<HTMLDivElement>(null);
  const activeChat = useMemo(() => chats.find((chat) => chat.id === activeId) || chats[0], [chats, activeId]);
  const messages = activeChat?.messages || [];
  const readyCount = documents.filter((doc) => doc.status === "ready").length;

  const refresh = async () => {
    try {
      const [nextDocuments, nextSystem] = await Promise.all([client.documents(), client.system()]);
      setDocuments(nextDocuments);
      setSystem(nextSystem);
      setUseModels((enabled) => nextSystem.models_available && enabled);
      setOffline(false);
    } catch { setOffline(true); }
  };
  useEffect(() => { void refresh(); }, []);
  useEffect(() => { localStorage.setItem(STORAGE_KEY, JSON.stringify(chats)); }, [chats]);
  useEffect(() => { document.documentElement.dataset.theme = dark ? "dark" : "light"; }, [dark]);
  useEffect(() => { messageEnd.current?.scrollIntoView({ behavior: "smooth", block: "end" }); }, [activeId, messages, busy]);
  useEffect(() => {
    const onShortcut = (event: KeyboardEvent) => {
      if ((event.ctrlKey || event.metaKey) && event.key.toLowerCase() === "k") {
        event.preventDefault();
        startNewChat();
      }
    };
    window.addEventListener("keydown", onShortcut);
    return () => window.removeEventListener("keydown", onShortcut);
  }, []);
  useEffect(() => {
    if (!jobs.length) return;
    const timer = window.setInterval(async () => {
      const states = await Promise.all(jobs.map((job) => client.job(job).catch(() => null)));
      const finished = states.filter((job) => job && (job.status === "completed" || job.status === "failed"));
      if (finished.some((job) => job?.status === "failed")) setError(finished.filter((job) => job?.status === "failed").map((job) => job?.error).join("; "));
      if (states.every((job) => !job || job.status === "completed" || job.status === "failed")) { setJobs([]); void refresh(); }
    }, 1000);
    return () => window.clearInterval(timer);
  }, [jobs]);

  const append = (chatId: string, additions: ChatMessage[]) => setChats((items) => items.map((chat) => {
    if (chat.id !== chatId) return chat;
    const nextMessages = [...chat.messages, ...additions];
    const title = chat.title === "New chat" && additions[0]?.role === "user" ? additions[0].content.slice(0, 42) : chat.title;
    return { ...chat, title, updated: Date.now(), messages: nextMessages };
  }));
  const startNewChat = () => { const chat = newChat(); setChats((items) => [chat, ...items]); setActiveId(chat.id); setError(""); };
  const upload = async (files: File[]) => {
    if (!files.length) return;
    setError("");
    try { const submitted = await client.upload(files); setJobs((existing) => [...existing, ...submitted.map((job) => job.job_id)]); await refresh(); }
    catch (reason) { setError(reason instanceof Error ? reason.message : "Could not upload files."); }
  };
  const drop = (event: DragEvent<HTMLDivElement>) => { event.preventDefault(); void upload(Array.from(event.dataTransfer.files)); };
  const choose = (event: ChangeEvent<HTMLInputElement>) => { void upload(Array.from(event.target.files || [])); event.target.value = ""; };
  const ask = async (event?: FormEvent) => {
    event?.preventDefault();
    if (!question.trim() || !readyCount || busy || !activeChat) return;
    const prompt = question.trim(); const chatId = activeChat.id;
    append(chatId, [{ id: crypto.randomUUID(), role: "user", content: prompt }]);
    setQuestion(""); setBusy(true); setError("");
    try {
      const history = activeChat.messages.slice(-8).map(({ role, content }) => ({ role, content }));
      const result = await client.query(prompt, selected, useModels ? "qwen2_vl" : "evidence_only", history);
      append(chatId, [{ id: crypto.randomUUID(), role: "assistant", content: result.answer, result }]);
      void refresh();
    } catch (reason) { setError(reason instanceof Error ? reason.message : "Could not query your documents."); }
    finally { setBusy(false); }
  };
  const enableModels = async () => {
    setEnablingModels(true); setError("");
    try { const status = await client.enableModels(); setSystem(status); setUseModels(true); }
    catch (reason) { setError(reason instanceof Error ? reason.message : "Model loading failed."); await refresh(); }
    finally { setEnablingModels(false); }
  };
  const clearCollection = async () => {
    if (!documents.length || jobs.length || busy) return;
    if (!window.confirm("Clear all uploaded documents and their indexed pages? This cannot be undone.")) return;
    try {
      await client.clear();
      setSelected([]);
      setJobs([]);
      setViewer(null);
      await refresh();
    } catch (reason) { setError(reason instanceof Error ? reason.message : "Could not clear the document collection."); }
  };
  const remove = async (id: string) => {
    try { await client.remove(id); setSelected((items) => items.filter((item) => item !== id)); if (viewer?.document_id === id) setViewer(null); await refresh(); }
    catch (reason) { setError(reason instanceof Error ? reason.message : "Could not delete the document."); }
  };
  const deleteChat = (id: string) => {
    setChats((items) => { const next = items.filter((chat) => chat.id !== id); if (!next.length) next.push(newChat()); if (id === activeId) setActiveId(next[0].id); return next; });
  };

  return <div className="app" onDragOver={(event) => event.preventDefault()} onDrop={drop}>
    <aside className={`sidebar ${sidebarOpen ? "open" : "closed"}`} aria-label="Chat and document sidebar">
      <div className="sidebar-top"><a className="brand" href="#" onClick={(event) => event.preventDefault()}><span className="brand-mark"><Sparkles size={17} /></span><strong>Smart Vis-RAG</strong></a><button className="icon-button sidebar-collapse" onClick={() => setSidebarOpen(false)} aria-label="Close sidebar"><PanelLeftClose size={19} /></button></div>
      <button className="new-chat" onClick={startNewChat}><MessageSquarePlus size={18} /><span>New chat</span><kbd>Ctrl K</kbd></button>
      <div className="sidebar-section"><div className="section-label"><span>Your documents</span><div className="section-actions">{documents.length > 0 && <button className="icon-button small danger" onClick={() => void clearCollection()} disabled={jobs.length > 0 || busy} aria-label="Clear all documents" title="Clear all documents"><Trash2 size={15} /></button>}<button className="icon-button small" onClick={() => input.current?.click()} aria-label="Upload documents"><Paperclip size={15} /></button></div></div>
        <div className="upload-row" onClick={() => input.current?.click()} role="button" tabIndex={0} onKeyDown={(event) => event.key === "Enter" && input.current?.click()}><UploadCloud size={17} /><span>Add PDF, slides, image...</span><input ref={input} type="file" accept={ACCEPT} multiple onChange={choose} hidden /></div>
        {jobs.length > 0 && <div className="indexing"><LoaderCircle className="spin" size={15} /> Indexing pages…</div>}
        <div className="document-list">{documents.map((doc) => <article className={`document ${selected.includes(doc.id) ? "selected" : ""}`} key={doc.id}><button className="doc-select" onClick={() => doc.status === "ready" && setSelected((items) => items.includes(doc.id) ? items.filter((id) => id !== doc.id) : [...items, doc.id])} disabled={doc.status !== "ready"} aria-pressed={selected.includes(doc.id)}><FileText size={16} /><span><strong>{doc.name}</strong><small>{doc.status === "ready" ? `${doc.page_count} ${doc.page_count === 1 ? "page" : "pages"}` : doc.status}{doc.error ? ` · ${doc.error}` : ""}</small></span></button><button className="icon-button tiny danger" onClick={() => void remove(doc.id)} aria-label={`Delete ${doc.name}`}><Trash2 size={14} /></button></article>)}
          {!documents.length && <p className="sidebar-empty">Your uploaded files will appear here.</p>}</div>
      </div>
      <div className="sidebar-section recent-section"><div className="section-label"><span>Recent chats</span></div>{chats.slice().sort((a, b) => b.updated - a.updated).map((chat) => <div className={`history-item ${chat.id === activeChat?.id ? "active" : ""}`} key={chat.id}><button onClick={() => { setActiveId(chat.id); setError(""); }}><MessageSquarePlus size={15} /><span>{chat.title}</span></button><button className="icon-button tiny danger" onClick={() => deleteChat(chat.id)} aria-label={`Delete ${chat.title}`}><X size={14} /></button></div>)}</div>
      <div className="sidebar-footer"><div className="mode-line"><span className={`mode-dot ${useModels ? "live" : "demo"}`} /><div><strong>{useModels ? system?.generator_available ? "Vision answers active" : "Visual retriever ready" : "Evidence-only demo"}</strong><small>{useModels ? system?.generator_available ? "CLIP + Qwen2-VL 2B (4-bit)" : "Qwen2-VL 2B (4-bit) loads for the first answer" : "Enable models for visual answers"}</small></div></div><button className="model-button" onClick={() => useModels ? setUseModels(false) : void enableModels()} disabled={enablingModels || Boolean(useModels && !system?.models_available)}>{enablingModels ? <><LoaderCircle className="spin" size={15} /> Loading visual retriever…</> : useModels ? "Turn off model answers" : "Enable models"}</button>{system?.model_error && <small className="model-error">{system.model_error}</small>}</div>
    </aside>

    <main className="chat-shell">
      <header className="topbar"><div className="topbar-left">{!sidebarOpen && <button className="icon-button" onClick={() => setSidebarOpen(true)} aria-label="Open sidebar"><Menu size={19} /></button>}<span>{useModels ? "VisRAG + Qwen2-VL" : "Smart Vis-RAG"}</span><span className={`connection ${offline ? "off" : ""}`}>{offline ? "API offline" : ""}</span></div><div className="topbar-actions"><span className="scope-label">{selected.length ? `${selected.length} selected` : `${readyCount} documents`}</span><button className="icon-button" onClick={() => setDark((value) => !value)} aria-label="Toggle theme">{dark ? <Sun size={18} /> : <Moon size={18} />}</button><button className="icon-button mobile-menu" onClick={() => setSidebarOpen((value) => !value)} aria-label="Toggle sidebar"><Menu size={19} /></button></div></header>
      <section className={`chat-body ${messages.length ? "has-messages" : ""}`}>
        {messages.length === 0 ? <div className="welcome"><div className="welcome-mark"><Sparkles size={24} /></div><h1>What can I help you understand?</h1><p>Ask questions about the charts, tables, layouts, and details in your documents.</p><div className="suggestion-grid">{suggestions.map((item) => <button key={item} onClick={() => setQuestion(item)} disabled={!readyCount}><Sparkles size={15} /><span>{item}</span></button>)}</div>{!readyCount && <button className="welcome-upload" onClick={() => input.current?.click()}><UploadCloud size={17} /> Upload a document to begin</button>}</div> : <div className="message-list">{messages.map((message) => <article className={`message ${message.role}`} key={message.id}>{message.role === "assistant" && <div className="assistant-mark"><Sparkles size={15} /></div>}<div className="message-content">{message.role === "user" ? <div className="user-bubble">{message.content}</div> : <><div className="answer-text"><ReactMarkdown remarkPlugins={[remarkGfm]}>{message.content}</ReactMarkdown></div>{message.result && <Evidence result={message.result} openPage={setViewer} documents={documents} />}</>}</div></article>)}{busy && <article className="message assistant"><div className="assistant-mark"><Sparkles size={15} /></div><div className="thinking"><LoaderCircle className="spin" size={16} /> Looking through your pages…</div></article>}<div ref={messageEnd} /></div>}
      </section>
      {error && <div className="error-banner" role="alert"><span>{error}</span><button className="icon-button" onClick={() => setError("")} aria-label="Dismiss error"><X size={16} /></button></div>}
      <div className="composer-wrap"><form className="composer" onSubmit={ask}><button className="attach-button" type="button" onClick={() => input.current?.click()} aria-label="Add files"><Paperclip size={19} /></button><textarea value={question} onChange={(event) => setQuestion(event.target.value)} onKeyDown={(event) => { if (event.key === "Enter" && !event.shiftKey) { event.preventDefault(); void ask(); } }} placeholder={readyCount ? "Message Smart Vis-RAG" : "Upload a document to start a conversation"} disabled={!readyCount || busy} aria-label="Message" rows={1} /><button className="send-button" type="submit" disabled={!question.trim() || !readyCount || busy} aria-label="Send message">{busy ? <LoaderCircle className="spin" size={18} /> : <Send size={18} />}</button></form><p className="composer-note">{useModels ? "Answers are generated from retrieved page images." : "Demo mode ranks by file and query words; enable models for visual understanding."}</p></div>
    </main>
    {viewer && <div className="page-modal" role="dialog" aria-modal="true" aria-label="Retrieved page" onClick={() => setViewer(null)}><div className="modal-card" onClick={(event) => event.stopPropagation()}><header><div><strong>{viewer.document_name}</strong><span>Page {viewer.page_number}</span></div><button className="icon-button" onClick={() => setViewer(null)} aria-label="Close page"><X size={20} /></button></header><img src={`${API}${viewer.image_url}`} alt={`Page ${viewer.page_number} of ${viewer.document_name}`} /></div></div>}
  </div>;
}

function Evidence({ result, openPage, documents }: { result: QueryResult; openPage: (page: Page) => void; documents: DocumentRecord[] }) {
  const currentDocumentIds = new Set(documents.map((document) => document.id));
  return <div className="evidence-block"><div className="evidence-heading"><Image size={16} /><span>Sources</span><span className="source-count">{result.pages.length} pages</span></div><div className="evidence-grid">{result.pages.map((page) => {
    const available = currentDocumentIds.has(page.document_id);
    return <button className={`evidence-card ${available ? "" : "unavailable"}`} onClick={() => available && openPage(page)} disabled={!available} aria-label={available ? `Open page ${page.page_number} of ${page.document_name}` : `${page.document_name}, page ${page.page_number}, source no longer in collection`} key={`${page.document_id}-${page.page_number}`}>
      {available ? <img loading="lazy" src={`${API}${page.thumb_url}`} alt={`Page ${page.page_number} of ${page.document_name}`} /> : <span className="evidence-missing"><FileText size={20} /><small>Source no longer in this collection</small></span>}
      <span className="evidence-meta"><strong>{page.document_name}</strong><small>{available ? `Page ${page.page_number} · Match score ${page.similarity.toFixed(2)}` : `Page ${page.page_number} · Unavailable`}</small></span>
    </button>;
  })}</div>{result.warnings.length > 0 && <p className="answer-warning">{result.warnings[0]}</p>}</div>;
}
