import { useState, useEffect, useRef, useMemo, Component } from 'react';
import ReactMarkdown from 'react-markdown';
import remarkGfm from 'remark-gfm';
import {
  Search, Plus, BookOpen, FileText, PlaySquare,
  Send, User, Brain, Upload, Loader2,
  ChevronDown, ChevronRight, LayoutGrid, Trash2, Sparkles,
  ArrowUpRight, FileQuestion, Layers, ScrollText, PanelLeft,
  Telescope, ListTree, CircleCheck, CircleAlert, RotateCcw, Link2,
  Settings, X, Sun, Moon, Download, Printer
} from 'lucide-react';
import './index.css';

const API_BASE = 'http://127.0.0.1:8000';
const STORAGE_KEY = 'studyai_conversations';
const ACTIVE_KEY = 'studyai_active';
const MODE_KEY = 'studyai_mode';
const THEME_KEY = 'studyai_theme';
const RESEARCH_STORAGE_KEY = 'studyai_research_sessions';
const RESEARCH_ACTIVE_KEY = 'studyai_active_research';
const LESSONS_KEY = 'studyai_lessons';   // per-section tutoring threads
const RESEARCH_POLL_MS = 4000;

const QUICK_ACTIONS = [
  { icon: FileQuestion, label: 'Quiz me', prompt: 'Generate a 5-question quiz on ' },
  { icon: Layers, label: 'Flashcards', prompt: 'Create flashcards on ' },
  { icon: PlaySquare, label: 'Find Tutorial', prompt: 'Find a YouTube tutorial on ' },
  { icon: ScrollText, label: 'Summarize', prompt: 'Summarize the key concepts of ' },
];

const MODES = [
  { id: 'study', label: 'Examen', icon: Sparkles, tagline: 'Notes, quizzes & tutorials' },
  { id: 'research', label: 'Research Agent', icon: Telescope, tagline: 'Deep multi-source reports' },
];

// Strip the terminal-style formatting so assistant turns are compact when sent
// back to the backend as conversation memory.
const plainText = (s) =>
  (s || '').replace(/[═─│┌┐└┘]/g, '').replace(/\s+/g, ' ').trim().slice(0, 500);

// Turn a research topic into a safe, readable download filename.
const slugify = (s) =>
  (s || 'research-report')
    .toLowerCase()
    .replace(/[^a-z0-9]+/g, '-')
    .replace(/^-+|-+$/g, '')
    .slice(0, 60) || 'research-report';

// Save text to the user's machine as a file, without a server round-trip.
const downloadTextFile = (filename, text, mime = 'text/markdown;charset=utf-8') => {
  const url = URL.createObjectURL(new Blob([text], { type: mime }));
  const a = document.createElement('a');
  a.href = url;
  a.download = filename;
  document.body.appendChild(a);
  a.click();
  document.body.removeChild(a);
  URL.revokeObjectURL(url);
};

// Parsing a malformed/relative source URL throws synchronously; a single bad
// URL inside the report must not take down the whole render.
const safeHostname = (url) => {
  try { return new URL(url).hostname.replace('www.', ''); }
  catch { return String(url || 'source'); }
};

// App-wide render safety net: if any view throws while rendering (a malformed
// LLM payload, a bad field), show a recoverable fallback instead of a blank
// white screen. Complements the per-field guards below.
class ErrorBoundary extends Component {
  constructor(props) {
    super(props);
    this.state = { error: null };
  }
  static getDerivedStateFromError(error) { return { error }; }
  componentDidCatch(error, info) { console.error('UI render error:', error, info); }
  render() {
    if (this.state.error) {
      return (
        <div className="error-boundary">
          <h2>Something went wrong displaying this view.</h2>
          <p>{String(this.state.error?.message || this.state.error)}</p>
          <button onClick={() => this.setState({ error: null })}>Try again</button>
        </div>
      );
    }
    return this.props.children;
  }
}

const BARE_URL_RE = /https?:\/\/[^\s<>]+/g;

// Client-side safety net: the backend (research/service.py) now wraps bare
// URLs in a research report before converting to HTML, so new reports never
// hit this — but older reports generated before that fix have plain,
// unclickable URL text baked into their cached report_html. Walks a DOM
// subtree and turns any bare-URL text (not already inside an <a>) into a
// real link. Deliberately takes a plain DOM node, not the live rendered
// tree — see linkifyReportHtml below for why.
function linkifyBareUrls(root) {
  if (!root) return;
  const walker = document.createTreeWalker(root, NodeFilter.SHOW_TEXT, {
    acceptNode(node) {
      if (node.parentElement && node.parentElement.closest('a')) return NodeFilter.FILTER_REJECT;
      const v = node.nodeValue;
      return (v.includes('http://') || v.includes('https://')) ? NodeFilter.FILTER_ACCEPT : NodeFilter.FILTER_SKIP;
    },
  });

  const textNodes = [];
  let node;
  while ((node = walker.nextNode())) textNodes.push(node);

  for (const textNode of textNodes) {
    const text = textNode.nodeValue;
    const matches = [...text.matchAll(BARE_URL_RE)];
    if (matches.length === 0) continue;

    const frag = document.createDocumentFragment();
    let lastIndex = 0;
    for (const m of matches) {
      const start = m.index;
      let url = m[0];
      let trailing = '';
      while (url.length && '.,;:!?)"\''.includes(url[url.length - 1])) {
        trailing = url[url.length - 1] + trailing;
        url = url.slice(0, -1);
      }
      if (start > lastIndex) frag.appendChild(document.createTextNode(text.slice(lastIndex, start)));
      const a = document.createElement('a');
      a.href = url;
      a.target = '_blank';
      a.rel = 'noreferrer';
      a.textContent = url;
      frag.appendChild(a);
      if (trailing) frag.appendChild(document.createTextNode(trailing));
      lastIndex = start + m[0].length;
    }
    if (lastIndex < text.length) frag.appendChild(document.createTextNode(text.slice(lastIndex)));
    textNode.parentNode.replaceChild(frag, textNode);
  }
}

// Runs linkifyBareUrls against a DETACHED container (never the live rendered
// tree) and returns the resulting HTML as a string. This makes the fix a pure
// derivation of report_html rather than an imperative post-render DOM patch:
// mutating the live DOM directly (e.g. via a ref + useEffect) is fragile,
// because React re-applies dangerouslySetInnerHTML from its own state
// whenever it re-renders this element for any reason (an unrelated state
// change elsewhere in the app, Fast Refresh during development, etc.) — and
// since that state was never actually updated, only the DOM was, the fix
// gets silently wiped out by the next re-render. Deriving the linkified
// string up front means every render already uses the fixed HTML, so there's
// nothing for React to revert to.
function linkifyReportHtml(html) {
  if (!html) return html;
  const container = document.createElement('div');
  container.innerHTML = html;
  linkifyBareUrls(container);
  return container.innerHTML;
}

// localStorage has a ~5 MB quota, and setItem THROWS once it's exceeded. The old
// code swallowed that error, so past a certain amount of history NOTHING was
// being saved and every chat silently vanished on reload. Instead: drop the
// oldest entries and retry until it fits, so recent history always survives.
// (Both lists are newest-first, so slicing from the front keeps the newest.)
const persistList = (key, list, label) => {
  let items = list;
  for (;;) {
    try {
      localStorage.setItem(key, JSON.stringify(items));
      if (items.length < list.length) {
        console.warn(
          `[storage] ${label}: kept the ${items.length} most recent of ${list.length} ` +
          `to fit the browser's storage quota.`
        );
      }
      return;
    } catch (e) {
      if (items.length <= 1) {
        console.error(`[storage] Could not persist ${label} — browser storage is full.`, e);
        return;
      }
      items = items.slice(0, Math.max(1, Math.floor(items.length * 0.75)));
    }
  }
};

const loadConversations = () => {
  try { return JSON.parse(localStorage.getItem(STORAGE_KEY)) || []; }
  catch { return []; }
};

const loadResearchSessions = () => {
  try { return JSON.parse(localStorage.getItem(RESEARCH_STORAGE_KEY)) || []; }
  catch { return []; }
};

// Per-section tutoring threads, keyed "source::sectionTitle". Persisted so a
// section's lesson + follow-up conversation reloads instantly instead of being
// regenerated when you leave and come back.
const loadLessonThreads = () => {
  try { return JSON.parse(localStorage.getItem(LESSONS_KEY)) || {}; }
  catch { return {}; }
};

const persistLessons = (threads) => {
  let obj = threads;
  for (;;) {
    try { localStorage.setItem(LESSONS_KEY, JSON.stringify(obj)); return; }
    catch (e) {
      const keys = Object.keys(obj);
      if (keys.length <= 1) { console.error('[storage] lessons too large to persist', e); return; }
      const { [keys[0]]: _drop, ...rest } = obj;   // drop the oldest thread and retry
      obj = rest;
    }
  }
};

const sectionKey = (source, title) => `${source}::${title}`;

// Brand logo mark. Renders /examen-logo.png (drop the file in frontend/public/),
// and gracefully falls back to the brain icon if that file isn't present yet.
function LogoMark({ size = 24, className = '' }) {
  const [ok, setOk] = useState(true);
  return ok ? (
    <img
      src="/examen-logo.png"
      alt="Examen"
      className={className}
      style={{ width: size, height: size, objectFit: 'contain' }}
      onError={() => setOk(false)}
    />
  ) : (
    <Brain size={size} className={className} />
  );
}

// Top-left brand. When the logo file exists it shows ONLY the logo (the image
// already contains the "Examen" wordmark — no extra text). If the file isn't
// there yet it falls back to the brain icon + "Examen" text so the header is
// never bare.
function BrandLogo() {
  const [ok, setOk] = useState(true);
  return ok ? (
    <img
      src="/examen-logo.png"
      alt="Examen"
      className="brand-logo-img"
      onError={() => setOk(false)}
    />
  ) : (
    <>
      <Brain size={24} className="logo-icon" />
      <span className="logo-text">Examen</span>
    </>
  );
}

function App() {
  const [documents, setDocuments] = useState([]);
  const [documentItems, setDocumentItems] = useState([]);   // rich doc metadata

  // ── "Study this document" mode ────────────────────────────────────────────
  const [studyDoc, setStudyDoc] = useState(null);           // source being studied
  const [studyOutline, setStudyOutline] = useState(null);   // { title, summary, sections }
  const [studyOutlineLoading, setStudyOutlineLoading] = useState(false);
  const [studySection, setStudySection] = useState(null);   // the section object being studied
  const [lessonThreads, setLessonThreads] = useState(loadLessonThreads); // { key: {messages} }
  const [studyBusy, setStudyBusy] = useState(false);        // generating a lesson / answering
  const [studyInput, setStudyInput] = useState('');
  const studyFeedRef = useRef(null);
  const lastUserMsgRef = useRef(null);                      // anchor the newest question

  // Interactive quiz: per-question { selected, submitted }, keyed by conversation+message.
  const [quizProgress, setQuizProgress] = useState({});
  // "+" quick-action menu in the input bar.
  const [showActionMenu, setShowActionMenu] = useState(false);
  const actionMenuRef = useRef(null);

  const [conversations, setConversations] = useState(loadConversations);
  const [activeId, setActiveId] = useState(() => localStorage.getItem(ACTIVE_KEY) || null);
  const [inputText, setInputText] = useState('');
  const [isChatting, setIsChatting] = useState(false);
  const [isUploading, setIsUploading] = useState(false);
  const [uploadFile, setUploadFile] = useState(null);
  const [youtubeUrl, setYoutubeUrl] = useState('');
  const [showUploadPanel, setShowUploadPanel] = useState(false);
  const [searchText, setSearchText] = useState('');
  const [activeSection, setActiveSection] = useState('chat');

  // ── Agent mode (StudyAI / Research Agent) ─────────────────────────────────
  const [mode, setMode] = useState(() => localStorage.getItem(MODE_KEY) || 'study');
  const [showModeMenu, setShowModeMenu] = useState(false);
  const modeMenuRef = useRef(null);

  // ── Appearance (light / dark) + Settings modal ────────────────────────────
  const [theme, setTheme] = useState(() => {
    const saved = localStorage.getItem(THEME_KEY);
    if (saved === 'light' || saved === 'dark') return saved;
    // First run: follow the OS preference.
    return window.matchMedia?.('(prefers-color-scheme: dark)').matches ? 'dark' : 'light';
  });
  const [showSettings, setShowSettings] = useState(false);

  // ── Research Agent state ───────────────────────────────────────────────────
  const [researchSessions, setResearchSessions] = useState(loadResearchSessions);
  const [activeResearchId, setActiveResearchId] = useState(
    () => localStorage.getItem(RESEARCH_ACTIVE_KEY) || null
  );
  const [researchInput, setResearchInput] = useState('');
  const [isStartingResearch, setIsStartingResearch] = useState(false);
  const researchFeedRef = useRef(null);

  const chatContainerRef = useRef(null);
  const fileInputRef = useRef(null);

  const activeConv = conversations.find(c => c.id === activeId);
  const messages = activeConv ? activeConv.messages : [];
  const activeResearch = researchSessions.find(s => s.id === activeResearchId);

  // Derived, not imperatively patched — see linkifyReportHtml's comment for why.
  const reportHtml = useMemo(
    () => linkifyReportHtml(activeResearch?.report_html),
    [activeResearch?.report_html]
  );

  // ── Persistence ────────────────────────────────────────────────────────────
  useEffect(() => {
    persistList(STORAGE_KEY, conversations, 'chat history');
  }, [conversations]);

  useEffect(() => {
    if (activeId) localStorage.setItem(ACTIVE_KEY, activeId);
    else localStorage.removeItem(ACTIVE_KEY);
  }, [activeId]);

  useEffect(() => { localStorage.setItem(MODE_KEY, mode); }, [mode]);

  // Apply the theme to the document root so the CSS token overrides kick in.
  useEffect(() => {
    document.documentElement.setAttribute('data-theme', theme);
    localStorage.setItem(THEME_KEY, theme);
  }, [theme]);

  useEffect(() => {
    persistList(RESEARCH_STORAGE_KEY, researchSessions, 'research history');
  }, [researchSessions]);

  useEffect(() => {
    if (activeResearchId) localStorage.setItem(RESEARCH_ACTIVE_KEY, activeResearchId);
    else localStorage.removeItem(RESEARCH_ACTIVE_KEY);
  }, [activeResearchId]);

  // Close the mode dropdown on outside click
  useEffect(() => {
    const onClick = (e) => {
      if (modeMenuRef.current && !modeMenuRef.current.contains(e.target)) {
        setShowModeMenu(false);
      }
      if (actionMenuRef.current && !actionMenuRef.current.contains(e.target)) {
        setShowActionMenu(false);
      }
    };
    document.addEventListener('mousedown', onClick);
    return () => document.removeEventListener('mousedown', onClick);
  }, []);

  // Poll any in-progress research session (including one resumed after a page
  // reload — the backend keeps running it, we just reconnect to its status).
  // Set up exactly ONE interval on mount; it reads the latest sessions via a
  // ref each tick so polling stays on a clean fixed cadence instead of being
  // torn down and recreated every time setResearchSessions fires (which would
  // otherwise self-trigger on every state update and poll far faster than
  // RESEARCH_POLL_MS).
  const researchSessionsRef = useRef(researchSessions);
  useEffect(() => { researchSessionsRef.current = researchSessions; }, [researchSessions]);

  useEffect(() => {
    const poll = async () => {
      const inProgress = researchSessionsRef.current.filter(s => s.status === 'in_progress');
      for (const s of inProgress) {
        try {
          const res = await fetch(`${API_BASE}/research/${s.id}`);
          if (!res.ok) {
            if (res.status === 404) {
              // Backend restarted and lost this session — stop polling it.
              setResearchSessions(prev => prev.map(x => x.id === s.id
                ? { ...x, status: 'failed', error: 'Session was lost (backend restarted). Please start a new research.' }
                : x));
            }
            continue;
          }
          const data = await res.json();
          setResearchSessions(prev => prev.map(x => x.id === s.id ? { ...x, ...data } : x));
        } catch {
          // Network hiccup — keep polling.
        }
      }
    };

    poll();
    const interval = setInterval(poll, RESEARCH_POLL_MS);
    return () => clearInterval(interval);
  }, []);

  useEffect(() => {
    if (researchFeedRef.current) {
      researchFeedRef.current.scrollTop = researchFeedRef.current.scrollHeight;
    }
  }, [activeResearch?.log]);

  // Opening a section starts at the TOP of the lesson (read from the beginning).
  useEffect(() => {
    if (studyFeedRef.current) studyFeedRef.current.scrollTop = 0;
  }, [studySection, studyDoc]);

  // When the student sends a follow-up, anchor THEIR question at the top of the
  // view so the answer appears below it — instead of jerking to the bottom and
  // losing their place. When the answer arrives (last msg becomes assistant) we
  // deliberately do NOT scroll.
  useEffect(() => {
    const msgs = lessonThreads[sectionKey(studyDoc, studySection?.title)]?.messages || [];
    if (msgs.length && msgs[msgs.length - 1].role === 'user' && lastUserMsgRef.current) {
      lastUserMsgRef.current.scrollIntoView({ block: 'start', behavior: 'smooth' });
    }
  }, [lessonThreads, studySection, studyDoc]);

  const fetchDocuments = async () => {
    try {
      const res = await fetch(`${API_BASE}/documents`);
      if (!res.ok) throw new Error(`documents request failed (${res.status})`);
      const data = await res.json();
      setDocuments(Array.isArray(data.documents) ? data.documents : []);
      setDocumentItems(Array.isArray(data.items) ? data.items : []);
    } catch (e) {
      // Backend offline / unreachable — keep the last known list rather than
      // crashing; the console keeps the detail for debugging.
      console.error('Could not load documents:', e);
    }
  };

  useEffect(() => { fetchDocuments(); }, []);

  useEffect(() => {
    if (chatContainerRef.current) {
      chatContainerRef.current.scrollTop = chatContainerRef.current.scrollHeight;
    }
  }, [conversations, activeId, isChatting]);

  const handleUpload = async (e) => {
    e.preventDefault();
    if (!uploadFile && !youtubeUrl) return;
    setIsUploading(true);
    try {
      const formData = new FormData();
      if (uploadFile) formData.append('file', uploadFile);
      if (youtubeUrl) formData.append('youtube_url', youtubeUrl);
      const res = await fetch(`${API_BASE}/upload`, { method: 'POST', body: formData });
      if (!res.ok) { const err = await res.json(); alert(`Upload failed: ${err.detail}`); }
      else { setUploadFile(null); setYoutubeUrl(''); setShowUploadPanel(false); await fetchDocuments(); }
    } catch { alert('Upload error.'); }
    finally { setIsUploading(false); }
  };

  const appendMessage = (convId, msg) => {
    setConversations(prev =>
      prev.map(c => c.id === convId ? { ...c, messages: [...c.messages, msg] } : c)
    );
  };

  const handleSend = async (text) => {
    const msg = (text || inputText).trim();
    if (!msg) return;
    setInputText('');

    // Resolve the target conversation (create one if we're on a fresh "New Chat")
    let convId = activeId;
    const prior = convId ? (conversations.find(c => c.id === convId)?.messages || []) : [];

    // Compact history for the backend so follow-ups keep context even across
    // server restarts (the client is the source of truth for memory).
    const history = prior.slice(-10).map(m => ({
      role: m.role,
      content: m.role === 'assistant'
        ? (m.tool_result?.answer || plainText(m.content))
        : m.content,
    }));

    const userMsg = { role: 'user', content: msg };
    if (!convId) {
      convId = crypto.randomUUID();
      const title = msg.slice(0, 40) + (msg.length > 40 ? '…' : '');
      setConversations(prev => [
        { id: convId, title, createdAt: Date.now(), messages: [userMsg] },
        ...prev,
      ]);
      setActiveId(convId);
    } else {
      appendMessage(convId, userMsg);
    }

    setIsChatting(true);
    try {
      const res = await fetch(`${API_BASE}/chat`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ message: msg, session_id: convId, history }),
      });
      const data = await res.json();
      const assistantMsg = !res.ok
        ? { role: 'assistant', content: `Error: ${data?.detail || `request failed (${res.status})`}` }
        : { role: 'assistant', content: data.response, tool_result: data.tool_result, intent: data.intent };
      appendMessage(convId, assistantMsg);
    } catch {
      appendMessage(convId, { role: 'assistant', content: 'Network error.' });
    } finally {
      setIsChatting(false);
    }
  };

  const handleNewChat = () => {
    setActiveId(null);
    setShowUploadPanel(false);
  };

  const handleOpenChat = (id) => {
    setActiveId(id);
    setShowUploadPanel(false);
  };

  const handleDeleteChat = (e, id) => {
    e.stopPropagation();
    if (!window.confirm('Delete this chat? This cannot be undone.')) return;
    setConversations(prev => prev.filter(c => c.id !== id));
    if (activeId === id) setActiveId(null);
  };

  const handleQuickAction = (action) => setInputText(action.prompt);

  // ── Interactive quiz ────────────────────────────────────────────────────────
  const selectQuizOption = (qkey, qIdx, opt) => {
    setQuizProgress(prev => {
      const cur = prev[qkey]?.[qIdx];
      if (cur?.submitted) return prev;   // locked once answered
      return { ...prev, [qkey]: { ...prev[qkey], [qIdx]: { ...cur, selected: opt } } };
    });
  };
  const submitQuizAnswer = (qkey, qIdx) => {
    setQuizProgress(prev => ({
      ...prev,
      [qkey]: { ...prev[qkey], [qIdx]: { ...prev[qkey]?.[qIdx], submitted: true } },
    }));
  };

  // ── "Study this document" handlers ──────────────────────────────────────────
  const openStudyDoc = async (item) => {
    setActiveSection('library');
    setStudyDoc(item.source);
    setStudyOutline(null);
    setStudySection(null);
    setStudyInput('');
    setStudyOutlineLoading(true);
    try {
      const res = await fetch(`${API_BASE}/document-outline?source=${encodeURIComponent(item.source)}`);
      if (!res.ok) throw new Error(`outline request failed (${res.status})`);
      setStudyOutline(await res.json());
    } catch (e) {
      console.error('Could not load outline:', e);
      setStudyOutline({ title: item.title || item.source, summary: '', sections: [] });
    } finally {
      setStudyOutlineLoading(false);
    }
  };

  const closeStudyDoc = () => {
    setStudyDoc(null);
    setStudyOutline(null);
    setStudySection(null);
    setStudyInput('');
  };

  const saveThread = (key, messages) => {
    setLessonThreads(prev => {
      const next = { ...prev, [key]: { messages } };
      persistLessons(next);
      return next;
    });
  };

  // Open a section: if we've already generated its thread, just show it (no LLM
  // call); otherwise generate the initial lesson and start the thread.
  const openSection = async (section) => {
    setStudySection(section);
    setStudyInput('');
    const key = sectionKey(studyDoc, section.title);
    if (lessonThreads[key]?.messages?.length) return;   // cached — reload instantly

    setStudyBusy(true);
    try {
      const res = await fetch(`${API_BASE}/study/teach`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          source: studyDoc,
          section_title: section.title,
          section_summary: section.summary || '',
          key_concepts: section.key_concepts || [],
        }),
      });
      const data = await res.json();
      if (!res.ok) throw new Error(data?.detail || `request failed (${res.status})`);
      saveThread(key, [{ role: 'assistant', content: data.lesson, sources: data.sources || [] }]);
    } catch (e) {
      saveThread(key, [{ role: 'assistant', content: `**Couldn't load this lesson.** ${e.message}`, sources: [] }]);
    } finally {
      setStudyBusy(false);
    }
  };

  // Ask a follow-up within the current section — grounded in the document, with
  // the section's conversation as context.
  const sendStudyMessage = async () => {
    const text = studyInput.trim();
    if (!text || !studySection || studyBusy) return;
    setStudyInput('');
    const key = sectionKey(studyDoc, studySection.title);
    const prior = lessonThreads[key]?.messages || [];
    const withUser = [...prior, { role: 'user', content: text }];
    saveThread(key, withUser);

    setStudyBusy(true);
    try {
      const history = prior.slice(-8).map(m => ({ role: m.role, content: m.content }));
      const res = await fetch(`${API_BASE}/study/chat`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          source: studyDoc,
          section_title: studySection.title,
          message: text,
          history,
        }),
      });
      const data = await res.json();
      if (!res.ok) throw new Error(data?.detail || `request failed (${res.status})`);
      saveThread(key, [...withUser, { role: 'assistant', content: data.answer, sources: data.sources || [] }]);
    } catch (e) {
      saveThread(key, [...withUser, { role: 'assistant', content: `**Something went wrong.** ${e.message}`, sources: [] }]);
    } finally {
      setStudyBusy(false);
    }
  };

  const handleDeleteDocument = async (e, item) => {
    e.stopPropagation();
    if (!window.confirm(
      `Remove "${item.title || item.source}" from your library? ` +
      `This deletes its content and cannot be undone.`
    )) return;
    try {
      const res = await fetch(
        `${API_BASE}/documents?source=${encodeURIComponent(item.source)}`,
        { method: 'DELETE' },
      );
      if (!res.ok) throw new Error(`delete failed (${res.status})`);
      if (studyDoc === item.source) closeStudyDoc();
      await fetchDocuments();
    } catch (err) {
      alert(`Couldn't remove document: ${err.message}`);
    }
  };

  // ── Research Agent handlers ────────────────────────────────────────────────
  const handleStartResearch = async (topicText) => {
    const topic = (topicText || researchInput).trim();
    if (!topic) return;
    setResearchInput('');
    setIsStartingResearch(true);
    try {
      const res = await fetch(`${API_BASE}/research`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ topic }),
      });
      const data = await res.json();
      if (!res.ok) { alert(`Could not start research: ${data.detail}`); return; }

      const session = {
        id: data.session_id,
        topic,
        status: 'in_progress',
        createdAt: Date.now(),
        log: [],
        subquestions: [],
        analysis: {},
        report_html: null,
        error: null,
      };
      setResearchSessions(prev => [session, ...prev]);
      setActiveResearchId(session.id);
    } catch {
      alert('Network error starting research.');
    } finally {
      setIsStartingResearch(false);
    }
  };

  const handleNewResearch = () => {
    setActiveResearchId(null);
    setResearchInput('');
  };

  const handleOpenResearch = (id) => setActiveResearchId(id);

  const handleDeleteResearch = (e, id) => {
    e.stopPropagation();
    if (!window.confirm('Delete this research session? This cannot be undone.')) return;
    setResearchSessions(prev => prev.filter(s => s.id !== id));
    if (activeResearchId === id) setActiveResearchId(null);
    fetch(`${API_BASE}/research/${id}`, { method: 'DELETE' }).catch(() => {});
  };

  const handleRetryResearch = (topic) => {
    setActiveResearchId(null);
    handleStartResearch(topic);
  };

  const handleModeSelect = (id) => {
    setMode(id);
    setShowModeMenu(false);
  };

  const handleKeyDown = (e) => {
    if (e.key === 'Enter' && !e.shiftKey) { e.preventDefault(); handleSend(); }
  };

  const renderContent = (msg, msgIdx) => {
    if (msg.role === 'user' || !msg.tool_result) return <span>{msg.content}</span>;

    if ((msg.intent === 'answer_question' || msg.intent === 'general_chat') && msg.tool_result.answer) {
      return (
        <div className="structured-answer">
          {/* Answers are Markdown (headings, tables, fenced code) — render them
              properly instead of dumping the raw source into a <p>. react-markdown
              escapes embedded HTML by default, so this is XSS-safe. */}
          <div className="markdown-body">
            <ReactMarkdown remarkPlugins={[remarkGfm]}>
              {msg.tool_result.answer}
            </ReactMarkdown>
          </div>
          {msg.tool_result.sources?.length > 0 && (
            <div className="sources-block">
              <span className="sources-label">Sources</span>
              <ul>
                {msg.tool_result.sources.map((s, i) => (
                  <li key={i}><ChevronRight size={12} /> {s.source}
                    {typeof s.score === 'number' ? ` · score ${s.score.toFixed(2)}` : ''}</li>
                ))}
              </ul>
            </div>
          )}
        </div>
      );
    }

    if (msg.intent === 'generate_quiz' && msg.tool_result.questions) {
      const qkey = `${activeId}-${msgIdx}`;
      return (
        <div className="structured-quiz">
          <div className="struct-header">📝 Quiz · {msg.tool_result.source}</div>
          {msg.tool_result.questions.map((q, i) => {
            const prog = quizProgress[qkey]?.[i] || {};
            const submitted = !!prog.submitted;
            const selected = prog.selected;
            const gotItRight = submitted && typeof q.answer === 'string' && String(selected || '').startsWith(q.answer);
            return (
              <div key={i} className="quiz-card">
                <p className="quiz-question">Q{i + 1}: {q.question}</p>
                <ul className="quiz-options">
                  {(Array.isArray(q.options) ? q.options : []).map((opt, j) => {
                    const isCorrect = typeof q.answer === 'string' && String(opt).startsWith(q.answer);
                    const isSelected = selected === opt;
                    let cls = submitted ? '' : 'selectable';
                    if (submitted && isCorrect) cls += ' correct';
                    else if (submitted && isSelected) cls += ' incorrect';
                    else if (!submitted && isSelected) cls += ' selected';
                    return (
                      <li key={j} className={cls.trim()} onClick={() => selectQuizOption(qkey, i, opt)}>
                        {submitted && isCorrect ? '✓ ' : submitted && isSelected ? '✗ ' : ''}{opt}
                      </li>
                    );
                  })}
                </ul>
                {!submitted ? (
                  <button
                    className="quiz-submit-btn"
                    disabled={!selected}
                    onClick={() => submitQuizAnswer(qkey, i)}
                  >
                    Check answer
                  </button>
                ) : (
                  <p className="quiz-expl">
                    {gotItRight ? '✅ Correct — ' : '❌ Not quite — '}💡 {q.explanation}
                  </p>
                )}
              </div>
            );
          })}
        </div>
      );
    }

    if (msg.intent === 'generate_flashcards' && msg.tool_result.flashcards) {
      return (
        <div className="structured-flashcards">
          <div className="struct-header">🃏 Flashcards · {msg.tool_result.source}</div>
          <div className="fc-grid">
            {msg.tool_result.flashcards.map((c, i) => (
              <div key={i} className="fc-card">
                <div className="fc-front">{c.front}</div>
                <div className="fc-divider" />
                <div className="fc-back">{c.back}</div>
              </div>
            ))}
          </div>
        </div>
      );
    }

    if (msg.intent === 'find_tutorial' && (msg.tool_result.mode || msg.tool_result.videos)) {
      const tr = msg.tool_result;
      const resourceRow = (r, icon) => (
        <a href={r.url} target="_blank" rel="noreferrer" className="tutorial-row">
          {icon}
          <div>
            <div className="tut-title">{r.title}</div>
            <div className="tut-desc">{r.channel} · {r.duration}</div>
            {r.why && <div className="tut-why">💡 {r.why}</div>}
          </div>
        </a>
      );

      if (tr.mode === 'roadmap') {
        return (
          <div className="structured-tutorials">
            <div className="struct-header">🗺️ Learning Roadmap · {tr.topic}</div>
            <div className="roadmap-steps">
              {(tr.steps || []).map((s, i) => (
                <div key={i} className="roadmap-step">
                  <div className="roadmap-step-num">{s.step}</div>
                  <div className="roadmap-step-body">
                    <div className="roadmap-step-title">{s.title}</div>
                    {s.resource
                      ? resourceRow(s.resource, <PlaySquare size={16} className="tut-icon" />)
                      : <div className="tut-desc">No video found for this step.</div>}
                  </div>
                </div>
              ))}
            </div>
            {tr.playlists?.length > 0 && (
              <>
                <div className="roadmap-subhead">📚 Full-course playlists</div>
                {tr.playlists.map((p, i) => (
                  <div key={i}>{resourceRow(p, <Layers size={16} className="tut-icon" />)}</div>
                ))}
              </>
            )}
          </div>
        );
      }

      return (
        <div className="structured-tutorials">
          <div className="struct-header">▶️ YouTube Tutorials · {tr.topic}</div>
          {(tr.videos || []).map((v, i) => (
            <div key={i}>{resourceRow(v, <PlaySquare size={16} className="tut-icon" />)}</div>
          ))}
        </div>
      );
    }

    return <span>{msg.content}</span>;
  };

  const filteredConversations = conversations.filter(
    c => c.title.toLowerCase().includes(searchText.toLowerCase())
  );

  const filteredResearch = researchSessions.filter(
    s => s.topic.toLowerCase().includes(searchText.toLowerCase())
  );

  const activeModeInfo = MODES.find(m => m.id === mode) || MODES[0];

  const subquestionStatus = (sq) => {
    if (sq.verified) return { label: 'Approved', icon: CircleCheck, cls: 'approved' };
    if (sq.retry_count > 0) return { label: `Retry ${sq.retry_count}`, icon: RotateCcw, cls: 'retry' };
    if (sq.research_summary) return { label: 'Researched', icon: CircleCheck, cls: 'researched' };
    return { label: 'Queued', icon: ListTree, cls: 'queued' };
  };

  // "Study this document" view: the doc's outline on the left, and the tutor's
  // grounded lesson for the selected section on the right.
  const renderStudyDoc = () => {
    const sections = studyOutline?.sections || [];
    const hasOutline = sections.length > 0 && !studyOutline?.degraded;
    return (
      <div className="study-view">
        <div className="study-view-head">
          <button className="study-back-btn" onClick={closeStudyDoc}>
            <ChevronRight size={15} style={{ transform: 'rotate(180deg)' }} /> Back
          </button>
          <div className="study-view-titles">
            <div className="research-report-eyebrow">Studying</div>
            <h2 className="study-view-title">{studyOutline?.title || studyDoc}</h2>
            {studyOutline?.summary && <p className="study-view-summary">{studyOutline.summary}</p>}
          </div>
        </div>

        {studyOutlineLoading ? (
          <div className="study-loading"><Loader2 size={18} className="spin" /> Loading outline…</div>
        ) : !hasOutline ? (
          <div className="study-empty">
            No study outline for this document (it was uploaded before outlines existed, or
            generation was unavailable). Re-upload it to generate one, or just ask about it in chat.
          </div>
        ) : (
          <div className="study-body">
            <div className="study-outline">
              <div className="study-outline-label">{sections.length} sections</div>
              {sections.map((s, i) => {
                const started = !!lessonThreads[sectionKey(studyDoc, s.title)]?.messages?.length;
                return (
                  <button
                    key={i}
                    className={`study-section-btn ${studySection?.title === s.title ? 'active' : ''}`}
                    onClick={() => openSection(s)}
                  >
                    <span className="study-section-num">{started ? <CircleCheck size={13} /> : i + 1}</span>
                    <span className="study-section-text">
                      <span className="study-section-title">{s.title}</span>
                      {s.key_concepts?.length > 0 && (
                        <span className="study-section-concepts">{s.key_concepts.slice(0, 3).join(' · ')}</span>
                      )}
                    </span>
                  </button>
                );
              })}
            </div>

            <div className="study-lesson">
              {!studySection ? (
                <div className="study-lesson-empty">
                  <BookOpen size={40} strokeWidth={1.3} />
                  <p>Pick a section to have the tutor teach it — grounded in this document, with the gaps filled in. Then ask follow-up questions right here.</p>
                </div>
              ) : (
                <div className="study-chat">
                  <div className="study-chat-feed" ref={studyFeedRef}>
                    {(() => {
                      const msgs = lessonThreads[sectionKey(studyDoc, studySection.title)]?.messages || [];
                      const lastUserIdx = msgs.reduce((acc, m, idx) => m.role === 'user' ? idx : acc, -1);
                      return msgs.map((m, i) => (
                      m.role === 'user' ? (
                        <div key={i} ref={i === lastUserIdx ? lastUserMsgRef : null} className="study-msg user">{m.content}</div>
                      ) : (
                        <div key={i} className="study-msg assistant">
                          <div className="markdown-body">
                            <ReactMarkdown remarkPlugins={[remarkGfm]}>{m.content}</ReactMarkdown>
                          </div>
                          {m.sources?.length > 0 && (
                            <div className="study-msg-sources">
                              Grounded in: {m.sources.map((s, j) => (
                                <span key={j}>p.{s.page}{typeof s.score === 'number' ? ` (${s.score.toFixed(2)})` : ''}{j < m.sources.length - 1 ? ', ' : ''}</span>
                              ))}
                            </div>
                          )}
                        </div>
                      )
                    )); })()}
                    {studyBusy && (
                      <div className="study-msg assistant">
                        <div className="thinking"><span /><span /><span /></div>
                      </div>
                    )}
                  </div>
                  <div className="study-chat-input">
                    <input
                      className="bar-input"
                      placeholder={`Ask a follow-up about “${studySection.title}”…`}
                      value={studyInput}
                      onChange={e => setStudyInput(e.target.value)}
                      onKeyDown={e => { if (e.key === 'Enter' && !e.shiftKey) { e.preventDefault(); sendStudyMessage(); } }}
                      disabled={studyBusy}
                    />
                    <button className="bar-send-btn" onClick={sendStudyMessage} disabled={studyBusy || !studyInput.trim()}>
                      <Send size={16} />
                    </button>
                  </div>
                </div>
              )}
            </div>
          </div>
        )}
      </div>
    );
  };

  return (
    <div className="shell">
      {/* ── SIDEBAR ─────────────────────────────────────────── */}
      <aside className="sidebar">
        <div className="sidebar-logo">
          <BrandLogo />
          <PanelLeft size={18} className="logo-collapse" />
        </div>

        <div className="search-wrap">
          <Search size={14} className="search-icon" />
          <input
            className="search-input"
            placeholder={mode === 'research' ? 'Search research...' : 'Search chats...'}
            value={searchText}
            onChange={e => setSearchText(e.target.value)}
          />
        </div>

        {mode === 'study' ? (
          <>
            <button className="nav-btn primary-nav" onClick={handleNewChat}>
              <Plus size={16} /> New Chat
            </button>

            <button className={`nav-btn ${activeSection === 'chat' ? 'active' : ''}`} onClick={() => setActiveSection('chat')}>
              <LayoutGrid size={16} /> Chat
            </button>

            <button className={`nav-btn ${activeSection === 'library' ? 'active' : ''}`} onClick={() => setActiveSection('library')}>
              <BookOpen size={16} /> Library ({documents.length})
            </button>

            <button className="nav-btn" onClick={() => setShowUploadPanel(v => !v)}>
              <Upload size={16} /> Upload Material
            </button>

            {showUploadPanel && (
              <form className="upload-panel" onSubmit={handleUpload}>
                <label className="upload-file-label">
                  <FileText size={14} />
                  {uploadFile ? uploadFile.name : 'Select PDF'}
                  <input type="file" accept=".pdf" className="sr-only" ref={fileInputRef}
                    onChange={e => setUploadFile(e.target.files[0])} disabled={isUploading} />
                </label>
                <input
                  className="upload-url-input"
                  type="url"
                  placeholder="Or paste YouTube URL..."
                  value={youtubeUrl}
                  onChange={e => setYoutubeUrl(e.target.value)}
                  disabled={isUploading}
                />
                <button type="submit" className="upload-submit-btn" disabled={isUploading || (!uploadFile && !youtubeUrl)}>
                  {isUploading ? <><Loader2 size={14} className="spin" /> Ingesting…</> : 'Add to Brain'}
                </button>
              </form>
            )}

            {documentItems.length > 0 && activeSection === 'library' && (
              <div className="lib-list">
                {documentItems.map((it, i) => (
                  <div key={i} className={`lib-item ${studyDoc === it.source ? 'active' : ''}`}>
                    <button
                      className="lib-item-main"
                      onClick={() => openStudyDoc(it)}
                      title={`Study "${it.title}"`}
                    >
                      {it.source.startsWith('youtube:') ? <PlaySquare size={13} /> : <FileText size={13} />}
                      <span className="lib-item-title">{it.title || it.source.replace('youtube:', '')}</span>
                      {it.has_outline && <span className="lib-item-badge">{it.section_count}</span>}
                    </button>
                    <button
                      className="lib-item-del"
                      onClick={(e) => handleDeleteDocument(e, it)}
                      title="Remove from library"
                    >
                      <Trash2 size={13} />
                    </button>
                  </div>
                ))}
              </div>
            )}

            {conversations.length > 0 && (
              <div className="history-wrap">
                <div className="history-label">
                  <span>Chat History</span>
                  <ArrowUpRight size={13} />
                </div>
                {filteredConversations.map((c) => (
                  <div
                    key={c.id}
                    className={`history-item ${c.id === activeId ? 'active' : ''}`}
                    onClick={() => handleOpenChat(c.id)}
                    title={c.title}
                  >
                    <ArrowUpRight size={14} className="hist-arrow" />
                    <span className="hist-title">{c.title}</span>
                    <button
                      className="hist-delete"
                      onClick={(e) => handleDeleteChat(e, c.id)}
                      title="Delete chat"
                    >
                      <Trash2 size={13} />
                    </button>
                  </div>
                ))}
                {filteredConversations.length === 0 && (
                  <div className="history-empty">No chats match “{searchText}”.</div>
                )}
              </div>
            )}
          </>
        ) : (
          <>
            <button className="nav-btn primary-nav" onClick={handleNewResearch}>
              <Plus size={16} /> New Research
            </button>

            <button className="nav-btn active">
              <Telescope size={16} /> Research Agent
            </button>

            {researchSessions.length > 0 && (
              <div className="history-wrap">
                <div className="history-label">
                  <span>Research History</span>
                  <ArrowUpRight size={13} />
                </div>
                {filteredResearch.map((s) => (
                  <div
                    key={s.id}
                    className={`history-item ${s.id === activeResearchId ? 'active' : ''}`}
                    onClick={() => handleOpenResearch(s.id)}
                    title={s.topic}
                  >
                    {s.status === 'in_progress' ? (
                      <Loader2 size={14} className="hist-arrow spin" />
                    ) : s.status === 'failed' ? (
                      <CircleAlert size={14} className="hist-arrow hist-icon-error" />
                    ) : (
                      <ArrowUpRight size={14} className="hist-arrow" />
                    )}
                    <span className="hist-title">{s.topic}</span>
                    <button
                      className="hist-delete"
                      onClick={(e) => handleDeleteResearch(e, s.id)}
                      title="Delete research"
                    >
                      <Trash2 size={13} />
                    </button>
                  </div>
                ))}
                {filteredResearch.length === 0 && (
                  <div className="history-empty">No research matches “{searchText}”.</div>
                )}
              </div>
            )}
          </>
        )}

        <div className="sidebar-footer">
          <button className="settings-trigger" onClick={() => setShowSettings(true)}>
            <Settings size={16} /> Settings
          </button>
        </div>
      </aside>

      {/* ── MAIN ────────────────────────────────────────────── */}
      <main className="main">
        <div className="topbar">
          <div className="mode-switcher" ref={modeMenuRef}>
            <button className="model-pill" onClick={() => setShowModeMenu(v => !v)}>
              <activeModeInfo.icon size={15} className="spark" />
              {activeModeInfo.label}
              <ChevronDown size={14} className="caret" />
            </button>
            {showModeMenu && (
              <div className="mode-menu">
                {MODES.map(m => (
                  <button
                    key={m.id}
                    className={`mode-option ${m.id === mode ? 'active' : ''}`}
                    onClick={() => handleModeSelect(m.id)}
                  >
                    <m.icon size={16} />
                    <div className="mode-option-text">
                      <span className="mode-option-label">{m.label}</span>
                      <span className="mode-option-tagline">{m.tagline}</span>
                    </div>
                    {m.id === mode && <CircleCheck size={14} className="mode-option-check" />}
                  </button>
                ))}
              </div>
            )}
          </div>
          <div className="topbar-actions">
            <button className="share-btn" onClick={mode === 'study' ? handleNewChat : handleNewResearch}>
              <Plus size={15} /> {mode === 'study' ? 'New Chat' : 'New Research'}
            </button>
          </div>
        </div>

        {mode === 'study' ? (
          studyDoc ? renderStudyDoc() : (
          <>
            {messages.length === 0 ? (
              <div className="welcome-screen">
                <div className="welcome-mascot">
                  <LogoMark size={96} />
                </div>
                <h1 className="welcome-title">How can I help you today?</h1>
                <p className="welcome-sub">Upload study material or ask me anything — I'll find answers, make quizzes, build flashcards, or discover tutorials for you.</p>
              </div>
            ) : (
              <div className="chat-feed" ref={chatContainerRef}>
                {messages.map((msg, i) => (
                  <div key={i} className={`chat-row ${msg.role}`}>
                    <div className={`chat-avatar ${msg.role}`}>
                      {msg.role === 'user' ? <User size={16} /> : <Brain size={16} />}
                    </div>
                    <div className={`chat-bubble ${msg.role}`}>
                      {renderContent(msg, i)}
                    </div>
                  </div>
                ))}
                {isChatting && (
                  <div className="chat-row assistant">
                    <div className="chat-avatar assistant"><Brain size={16} /></div>
                    <div className="chat-bubble assistant thinking">
                      <span /><span /><span />
                    </div>
                  </div>
                )}
              </div>
            )}

            {/* Quick actions shown when empty */}
            {messages.length === 0 && (
              <div className="quick-actions">
                {QUICK_ACTIONS.map((a, i) => {
                  const Icon = a.icon;
                  return (
                    <button key={i} className="qa-chip" onClick={() => handleQuickAction(a)}>
                      <Icon size={15} /> {a.label}
                    </button>
                  );
                })}
              </div>
            )}

            {/* Input bar */}
            <div className="input-bar">
              <div className="bar-action-wrap" ref={actionMenuRef}>
                <button className="bar-icon-btn" onClick={() => setShowActionMenu(v => !v)} title="Actions">
                  <Plus size={20} />
                </button>
                {showActionMenu && (
                  <div className="action-menu">
                    {QUICK_ACTIONS.map((a, i) => {
                      const Icon = a.icon;
                      return (
                        <button
                          key={i}
                          className="action-menu-item"
                          onClick={() => { handleQuickAction(a); setShowActionMenu(false); }}
                        >
                          <Icon size={15} /> {a.label}
                        </button>
                      );
                    })}
                    <div className="action-menu-divider" />
                    <button
                      className="action-menu-item"
                      onClick={() => { setShowUploadPanel(true); setShowActionMenu(false); }}
                    >
                      <Upload size={15} /> Upload material
                    </button>
                  </div>
                )}
              </div>
              <input
                className="bar-input"
                placeholder="Chat here..."
                value={inputText}
                onChange={e => setInputText(e.target.value)}
                onKeyDown={handleKeyDown}
                disabled={isChatting}
              />
              <button className="bar-send-btn" onClick={() => handleSend()} disabled={isChatting || !inputText.trim()}>
                <Send size={16} />
              </button>
            </div>
          </>
          )
        ) : (
          <>
            {!activeResearch && (
              <div className="welcome-screen">
                <div className="welcome-mascot research-mascot">
                  <Telescope size={64} strokeWidth={1.2} />
                </div>
                <h1 className="welcome-title">What should I research today?</h1>
                <p className="welcome-sub">Give me a topic and I'll plan sub-questions, search the web from multiple angles, fact-check every claim, and write a cited report. Usually takes a few minutes.</p>
              </div>
            )}

            {activeResearch?.status === 'in_progress' && (
              <div className="research-feed">
                <div className="research-progress-card">
                  <div className="research-progress-head">
                    <Loader2 size={20} className="spin research-spinner" />
                    <div>
                      <div className="research-progress-title">Researching</div>
                      <div className="research-progress-topic">{activeResearch.topic}</div>
                    </div>
                  </div>
                  <div className="research-log" ref={researchFeedRef}>
                    {activeResearch.log.length === 0 ? (
                      <div className="research-log-line muted">Starting up the agents…</div>
                    ) : (
                      activeResearch.log.map((line, i) => (
                        <div key={i} className="research-log-line">{line}</div>
                      ))
                    )}
                  </div>
                  <div className="research-progress-note">Usually takes 2–5 minutes. Feel free to keep using Examen in the meantime — this keeps running in the background.</div>
                </div>
              </div>
            )}

            {activeResearch?.status === 'failed' && (
              <div className="research-feed">
                <div className="research-error-card">
                  <CircleAlert size={28} className="research-error-icon" />
                  <div className="research-progress-title">Research failed</div>
                  <div className="research-progress-topic">{activeResearch.topic}</div>
                  <pre className="research-error-detail">{activeResearch.error}</pre>
                  <button className="upload-submit-btn research-retry-btn" onClick={() => handleRetryResearch(activeResearch.topic)}>
                    <RotateCcw size={14} /> Try again
                  </button>
                </div>
              </div>
            )}

            {activeResearch?.status === 'completed' && (
              <div className="research-feed research-report-feed">
                <div className="research-report-card">
                  <div className="research-report-header">
                    <div className="research-report-headline">
                      <div>
                        <div className="research-report-eyebrow">Research Report</div>
                        <h2 className="research-report-title">{activeResearch.topic}</h2>
                      </div>
                      <div className="research-report-actions">
                        <button
                          className="report-action-btn"
                          title="Download as Markdown"
                          onClick={() => downloadTextFile(
                            `${slugify(activeResearch.topic)}.md`,
                            activeResearch.report || '',
                          )}
                          disabled={!activeResearch.report}
                        >
                          <Download size={14} /> Markdown
                        </button>
                        <button
                          className="report-action-btn"
                          title="Print or save as PDF"
                          onClick={() => window.print()}
                        >
                          <Printer size={14} /> PDF
                        </button>
                      </div>
                    </div>
                  </div>

                  {(activeResearch.analysis?.key_insights?.length > 0 ||
                    activeResearch.analysis?.tensions?.length > 0 ||
                    activeResearch.analysis?.implications?.length > 0 ||
                    activeResearch.analysis?.open_questions?.length > 0) && (
                    <div className="research-analysis-grid">
                      {activeResearch.analysis.key_insights?.length > 0 && (
                        <div className="research-analysis-block">
                          <div className="research-analysis-label">Key insights</div>
                          <ul>{activeResearch.analysis.key_insights.map((x, i) => <li key={i}>{x}</li>)}</ul>
                        </div>
                      )}
                      {activeResearch.analysis.tensions?.length > 0 && (
                        <div className="research-analysis-block">
                          <div className="research-analysis-label">Tensions</div>
                          <ul>{activeResearch.analysis.tensions.map((x, i) => <li key={i}>{x}</li>)}</ul>
                        </div>
                      )}
                      {activeResearch.analysis.implications?.length > 0 && (
                        <div className="research-analysis-block">
                          <div className="research-analysis-label">Implications</div>
                          <ul>{activeResearch.analysis.implications.map((x, i) => <li key={i}>{x}</li>)}</ul>
                        </div>
                      )}
                      {activeResearch.analysis.open_questions?.length > 0 && (
                        <div className="research-analysis-block">
                          <div className="research-analysis-label">Open questions</div>
                          <ul>{activeResearch.analysis.open_questions.map((x, i) => <li key={i}>{x}</li>)}</ul>
                        </div>
                      )}
                    </div>
                  )}

                  <div
                    className="research-report-body"
                    dangerouslySetInnerHTML={{ __html: reportHtml || '' }}
                  />

                  {activeResearch.subquestions?.length > 0 && (
                    <div className="research-subq-section">
                      <div className="research-analysis-label">Sub-questions & sources</div>
                      {activeResearch.subquestions.map((sq) => {
                        const st = subquestionStatus(sq);
                        return (
                          <div key={sq.id} className="research-subq-card">
                            <div className="research-subq-head">
                              <span className={`research-subq-badge ${st.cls}`}>
                                <st.icon size={12} /> {st.label}
                              </span>
                              <span className="research-subq-question">{sq.question}</span>
                            </div>
                            {sq.sources?.length > 0 && (
                              <div className="research-subq-sources">
                                {sq.sources.map((url, i) => (
                                  <a key={i} href={url} target="_blank" rel="noreferrer" className="research-source-link">
                                    <Link2 size={11} /> {safeHostname(url)}
                                  </a>
                                ))}
                              </div>
                            )}
                          </div>
                        );
                      })}
                    </div>
                  )}
                </div>
              </div>
            )}

            {/* Input bar (topic entry) */}
            <div className="input-bar">
              <div className="bar-icon-btn static-icon" title="Research Agent">
                <Telescope size={18} />
              </div>
              <input
                className="bar-input"
                placeholder="Enter a topic to research..."
                value={researchInput}
                onChange={e => setResearchInput(e.target.value)}
                onKeyDown={e => { if (e.key === 'Enter' && !e.shiftKey) { e.preventDefault(); handleStartResearch(); } }}
                disabled={isStartingResearch}
              />
              <button className="bar-send-btn" onClick={() => handleStartResearch()} disabled={isStartingResearch || !researchInput.trim()}>
                {isStartingResearch ? <Loader2 size={16} className="spin" /> : <Send size={16} />}
              </button>
            </div>
          </>
        )}
      </main>

      {/* ── SETTINGS MODAL ──────────────────────────────────── */}
      {showSettings && (
        <div className="settings-overlay" onMouseDown={() => setShowSettings(false)}>
          <div className="settings-modal" onMouseDown={e => e.stopPropagation()}>
            <div className="settings-head">
              <span className="settings-title">Settings</span>
              <button className="settings-close" onClick={() => setShowSettings(false)} title="Close">
                <X size={18} />
              </button>
            </div>

            <div className="settings-section">
              <div className="settings-section-label">Appearance</div>
              <div className="seg-toggle">
                <button
                  className={`seg-option ${theme === 'dark' ? 'active' : ''}`}
                  onClick={() => setTheme('dark')}
                >
                  <Moon size={16} /> Dark
                </button>
                <button
                  className={`seg-option ${theme === 'light' ? 'active' : ''}`}
                  onClick={() => setTheme('light')}
                >
                  <Sun size={16} /> Light
                </button>
              </div>
              <p className="settings-hint">
                Choose how Examen looks. Your preference is saved on this device.
              </p>
            </div>
          </div>
        </div>
      )}
    </div>
  );
}

export default App;
export { ErrorBoundary };
