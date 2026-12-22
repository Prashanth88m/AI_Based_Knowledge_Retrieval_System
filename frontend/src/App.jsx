import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { NexusBotHero } from "./NexusBotHero";
import {
  Plus, MessageSquare, Search, Mic, Send, Paperclip, PanelLeftClose,
  PanelLeftOpen, Settings, BarChart3, BookOpen, Sparkles, Trash2,
  X, UploadCloud, FileText, RefreshCw, Activity, Database,
  Volume2, Pause, Play, Square, AlertCircle, SlidersHorizontal,
  ArrowUpRight, ShieldCheck, AlertTriangle, TrendingUp, Filter
} from "lucide-react";
import "./App.css";

const API_URL = import.meta.env.VITE_API_URL || "http://127.0.0.1:8000";
const STORAGE_KEY = "nexus_conversations_v2";

const makeId = () => `${Date.now()}-${Math.random().toString(36).slice(2, 8)}`;
const titleFromMessages = (messages) =>
  messages.find((m) => m.role === "user")?.content?.trim().slice(0, 48) || "New conversation";

function readSavedChats() {
  try {
    const value = JSON.parse(localStorage.getItem(STORAGE_KEY) || "[]");
    return Array.isArray(value) ? value : [];
  } catch {
    return [];
  }
}

const SPEECH_ERROR_MAP = {
  "not-allowed": "Microphone permission denied. Allow mic access in your browser address bar.",
  "service-not-allowed": "Speech service blocked. Check browser microphone permissions.",
  "no-speech": "No speech detected. Click the mic and try speaking again.",
  "audio-capture": "No microphone found. Check that a mic is connected.",
  "network": "Network error during speech recognition. Check your connection.",
};

function getConfidenceClass(level) {
  const normalized = (level || "").toLowerCase();
  if (normalized.includes("high")) return "conf-high";
  if (normalized.includes("mod") || normalized.includes("med")) return "conf-medium";
  return "conf-low";
}

function formatPct(value) {
  return typeof value === "number" ? `${(value * 100).toFixed(1)}%` : "—";
}

function extractClarificationQuestions(clarification) {
  if (!clarification) return [];
  const rawList =
    clarification.clarification_questions ||
    clarification.follow_up_questions ||
    clarification.questions ||
    [];
  if (Array.isArray(rawList) && rawList.length > 0) {
    return rawList
      .map((item) => (typeof item === "string" ? item : item?.question || item?.text || ""))
      .filter(Boolean);
  }
  if (typeof clarification.question === "string" && clarification.question.trim()) {
    return [clarification.question.trim()];
  }
  if (typeof clarification.follow_up_question === "string" && clarification.follow_up_question.trim()) {
    return [clarification.follow_up_question.trim()];
  }
  return [];
}

function App() {
  const [chatHistory, setChatHistory] = useState(readSavedChats);
  const [activeChatId, setActiveChatId] = useState(null);
  const [messages, setMessages] = useState([]);
  const [input, setInput] = useState("");
  const [sidebarOpen, setSidebarOpen] = useState(true);
  const [listening, setListening] = useState(false);
  const [loading, setLoading] = useState(false);
  const [activePage, setActivePage] = useState("chat");
  const [searchTerm, setSearchTerm] = useState("");
  const [settingsOpen, setSettingsOpen] = useState(false);
  const [topK, setTopK] = useState(3);
  const [minScore, setMinScore] = useState(0.3);
  const [apiStatus, setApiStatus] = useState("checking");
  const [documents, setDocuments] = useState([]);
  const [documentsStatus, setDocumentsStatus] = useState("idle");
  const [uploading, setUploading] = useState(false);
  const [deletingDoc, setDeletingDoc] = useState(null);
  const [analytics, setAnalytics] = useState(null);
  const [analyticsStatus, setAnalyticsStatus] = useState("idle");
  const [analyticsFilters, setAnalyticsFilters] = useState({
    domain: "all",
    query_type: "all",
    confidence_level: "all",
    status: "all",
    days: "all",
  });

  // Voice Input (STT) & Text-to-Speech (TTS) states — M3.3
  const [voiceLang, setVoiceLang] = useState("en-IN");
  const [speechRate, setSpeechRate] = useState(1.0);
  const [availableVoices, setAvailableVoices] = useState([]);
  const [selectedVoiceURI, setSelectedVoiceURI] = useState("");
  const [speakingId, setSpeakingId] = useState(null);
  const [speechPaused, setSpeechPaused] = useState(false);
  const [voiceError, setVoiceError] = useState("");

  const inputRef = useRef(null);
  const recognitionRef = useRef(null);
  const fileRef = useRef(null);
  const bottomRef = useRef(null);

  const ttsSupported = typeof window !== "undefined" && "speechSynthesis" in window;

  useEffect(() => {
    localStorage.setItem(STORAGE_KEY, JSON.stringify(chatHistory));
  }, [chatHistory]);

  useEffect(() => {
    bottomRef.current?.scrollIntoView({ behavior: "smooth", block: "end" });
  }, [messages, loading]);

  useEffect(() => {
    let alive = true;
    fetch(`${API_URL}/health`)
      .then((r) => {
        if (!r.ok) throw new Error("API unavailable");
        return r.json();
      })
      .then(() => alive && setApiStatus("online"))
      .catch(() => alive && setApiStatus("offline"));
    return () => { alive = false; };
  }, []);

  // Load browser TTS voices — M3.3
  useEffect(() => {
    if (!ttsSupported) return;
    const loadVoices = () => {
      setAvailableVoices(window.speechSynthesis.getVoices());
    };
    loadVoices();
    window.speechSynthesis.onvoiceschanged = loadVoices;
    return () => {
      window.speechSynthesis.onvoiceschanged = null;
      window.speechSynthesis.cancel();
    };
  }, [ttsSupported]);

  const stopSpeaking = useCallback(() => {
    if (ttsSupported) window.speechSynthesis.cancel();
    setSpeakingId(null);
    setSpeechPaused(false);
  }, [ttsSupported]);

  const speakMessage = useCallback((message) => {
    if (!ttsSupported) {
      setVoiceError("Text-to-Speech is not supported in this browser. Try Chrome or Edge.");
      return;
    }
    setVoiceError("");

    if (speakingId === message.id && speechPaused) {
      window.speechSynthesis.resume();
      setSpeechPaused(false);
      return;
    }

    window.speechSynthesis.cancel();
    const utterance = new SpeechSynthesisUtterance(message.content);
    utterance.lang = voiceLang;
    utterance.rate = speechRate;

    if (selectedVoiceURI) {
      const chosen = availableVoices.find((v) => v.voiceURI === selectedVoiceURI);
      if (chosen) utterance.voice = chosen;
    } else {
      const langMatch = availableVoices.find((v) =>
        v.lang.toLowerCase().startsWith(voiceLang.toLowerCase().slice(0, 2))
      );
      if (langMatch) utterance.voice = langMatch;
    }

    utterance.onstart = () => {
      setSpeakingId(message.id);
      setSpeechPaused(false);
    };
    utterance.onend = () => {
      setSpeakingId(null);
      setSpeechPaused(false);
    };
    utterance.onerror = () => {
      setSpeakingId(null);
      setSpeechPaused(false);
    };

    window.speechSynthesis.speak(utterance);
  }, [availableVoices, selectedVoiceURI, speakingId, speechPaused, speechRate, ttsSupported, voiceLang]);

  const pauseSpeaking = useCallback(() => {
    if (!ttsSupported || !speakingId) return;
    window.speechSynthesis.pause();
    setSpeechPaused(true);
  }, [speakingId, ttsSupported]);

  const persistCurrentChat = useCallback((nextMessages) => {
    if (!nextMessages.length) return;
    const id = activeChatId || makeId();
    setActiveChatId(id);
    const chat = {
      id,
      title: titleFromMessages(nextMessages),
      messages: nextMessages,
      updatedAt: new Date().toISOString(),
    };
    setChatHistory((previous) => [chat, ...previous.filter((item) => item.id !== id)]);
  }, [activeChatId]);

  const newChat = () => {
    stopSpeaking();
    setVoiceError("");
    setMessages([]);
    setInput("");
    setActiveChatId(null);
    setActivePage("chat");
    inputRef.current?.focus();
  };

  const openHistory = (chat) => {
    stopSpeaking();
    setVoiceError("");
    setActiveChatId(chat.id);
    setMessages(chat.messages || []);
    setActivePage("chat");
  };

  const deleteChat = (event, id) => {
    event.stopPropagation();
    setChatHistory((previous) => previous.filter((chat) => chat.id !== id));
    if (activeChatId === id) {
      stopSpeaking();
      setActiveChatId(null);
      setMessages([]);
    }
  };

  const filteredHistory = useMemo(() => {
    const query = searchTerm.trim().toLowerCase();
    if (!query) return chatHistory;
    return chatHistory.filter((chat) =>
      chat.title.toLowerCase().includes(query) ||
      chat.messages?.some((message) => message.content?.toLowerCase().includes(query))
    );
  }, [chatHistory, searchTerm]);

  const sendMessage = async () => {
    const text = input.trim();
    if (!text || loading) return;
    stopSpeaking();
    if (listening) {
      recognitionRef.current?.stop();
      setListening(false);
    }
    setVoiceError("");

    const userMessage = { id: makeId(), role: "user", content: text };
    const nextMessages = [...messages, userMessage];
    setMessages(nextMessages);
    setInput("");
    setLoading(true);
    const context = messages.slice(-8).map((m) =>
      `${m.role === "user" ? "User" : "Assistant"}: ${m.content}`
    ).join("\n");

    try {
      const response = await fetch(`${API_URL}/chat`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          query: text,
          conversation_context: context,
          top_k: topK,
          min_relevance_score: minScore,
        }),
      });
      const data = await response.json();
      if (!response.ok) throw new Error(data.detail || `Request failed (${response.status})`);

      const clarificationObj = data.clarification || null;
      const clarificationQuestions = extractClarificationQuestions(clarificationObj);
      const needsClarification = Boolean(
        clarificationObj?.needs_clarification ||
        clarificationObj?.requires_clarification ||
        (typeof data.processing_status === "string" && data.processing_status.includes("clarif"))
      );
      const resolvedQuery =
        data.resolved_query && data.resolved_query.trim() !== text.trim()
          ? data.resolved_query
          : null;

      const assistantMessage = {
        id: makeId(),
        role: "assistant",
        content: data.generated_answer || data.message || "No answer was returned.",
        confidence: data.answer_confidence,
        confidenceLevel: data.confidence_level,
        generationMode: data.generation_mode,
        status: data.processing_status,
        sources: data.sources || [],
        errorInfo: data.error_info,
        // Exact keys from src/orchestrator.py to_dict()
        queryType: data.query_classification || data.query_understanding?.query_type || data.query_type,
        classificationConfidence:
          data.classification_confidence ?? data.query_understanding?.classification_confidence,
        needsClarification,
        clarificationQuestions,
        refinedQuery: resolvedQuery,
        usedMemory: Boolean(context.trim().length > 0),
      };
      const completed = [...nextMessages, assistantMessage];
      setMessages(completed);
      persistCurrentChat(completed);
    } catch (error) {
      const failed = [...nextMessages, {
        id: makeId(),
        role: "assistant",
        content: `Unable to connect to NEXUS: ${error.message}`,
        isError: true,
      }];
      setMessages(failed);
      persistCurrentChat(failed);
    } finally {
      setLoading(false);
      inputRef.current?.focus();
    }
  };

  const startVoice = () => {
    const SpeechRecognition = window.SpeechRecognition || window.webkitSpeechRecognition;
    if (!SpeechRecognition) {
      setVoiceError("Speech recognition is not supported in this browser. Try Chrome or Edge.");
      return;
    }
    if (listening) {
      recognitionRef.current?.stop();
      setListening(false);
      return;
    }
    stopSpeaking();
    setVoiceError("");

    const recognition = new SpeechRecognition();
    recognition.lang = voiceLang;
    recognition.interimResults = true;
    recognition.continuous = false;

    recognition.onstart = () => setListening(true);
    recognition.onresult = (event) => {
      const transcript = Array.from(event.results).map((result) => result[0].transcript).join("");
      setInput(transcript);
    };
    recognition.onerror = (event) => {
      setListening(false);
      if (event.error !== "aborted") {
        setVoiceError(SPEECH_ERROR_MAP[event.error] || `Voice input error (${event.error}). Try again.`);
      }
    };
    recognition.onend = () => setListening(false);

    recognitionRef.current = recognition;
    try {
      recognition.start();
    } catch {
      setListening(false);
      setVoiceError("Could not start microphone. Please try again.");
    }
  };

  const handleKeyDown = (event) => {
    if (event.key === "Enter" && !event.shiftKey) {
      event.preventDefault();
      sendMessage();
    }
  };

  const loadDocuments = useCallback(async () => {
    setDocumentsStatus("loading");
    try {
      const response = await fetch(`${API_URL}/documents`);
      if (!response.ok) throw new Error(response.status === 404 ? "Document API is not connected yet." : "Could not load documents.");
      const data = await response.json();
      setDocuments(Array.isArray(data) ? data : data.documents || []);
      setDocumentsStatus("ready");
    } catch (error) {
      setDocumentsStatus(error.message);
    }
  }, []);

  const uploadFiles = async (event) => {
    const files = Array.from(event.target.files || []);
    if (!files.length) return;
    setUploading(true);
    const formData = new FormData();
    files.forEach((file) => formData.append("files", file));
    try {
      const response = await fetch(`${API_URL}/documents/upload`, { method: "POST", body: formData });
      const data = await response.json().catch(() => ({}));
      if (!response.ok) throw new Error(data.detail || (response.status === 404 ? "Upload API is not connected yet." : "Upload failed."));
      window.alert(data.message || "Upload request completed.");
      await loadDocuments();
    } catch (error) {
      window.alert(error.message);
    } finally {
      setUploading(false);
      event.target.value = "";
    }
  };

  const deleteDocument = async (sourceName) => {
    if (!window.confirm(`Remove "${sourceName}" from the knowledge base?`)) return;
    setDeletingDoc(sourceName);
    try {
      const response = await fetch(`${API_URL}/documents/${encodeURIComponent(sourceName)}`, {
        method: "DELETE",
      });
      const data = await response.json().catch(() => ({}));
      if (!response.ok) throw new Error(data.detail || "Could not delete document.");
      await loadDocuments();
    } catch (error) {
      window.alert(error.message);
    } finally {
      setDeletingDoc(null);
    }
  };

  const clearAllDocuments = async () => {
    if (!documents.length) return;
    if (!window.confirm("Clear ALL indexed documents from the knowledge base?")) return;
    setDeletingDoc("__all__");
    try {
      const response = await fetch(`${API_URL}/documents`, { method: "DELETE" });
      const data = await response.json().catch(() => ({}));
      if (!response.ok) throw new Error(data.detail || "Could not clear knowledge base.");
      await loadDocuments();
    } catch (error) {
      window.alert(error.message);
    } finally {
      setDeletingDoc(null);
    }
  };

  const loadAnalytics = useCallback(async (overrideFilters) => {
    const activeFilters = overrideFilters || analyticsFilters;
    setAnalyticsStatus("loading");
    try {
      const params = new URLSearchParams();
      if (activeFilters.domain !== "all") params.set("domain", activeFilters.domain);
      if (activeFilters.query_type !== "all") params.set("query_type", activeFilters.query_type);
      if (activeFilters.confidence_level !== "all") params.set("confidence_level", activeFilters.confidence_level);
      if (activeFilters.status !== "all") params.set("status", activeFilters.status);
      if (activeFilters.days !== "all") params.set("days", activeFilters.days);

      const queryStr = params.toString();
      const response = await fetch(`${API_URL}/analytics${queryStr ? `?${queryStr}` : ""}`);
      if (!response.ok) throw new Error(response.status === 404 ? "Analytics API is not connected yet." : "Could not load analytics.");
      setAnalytics(await response.json());
      setAnalyticsStatus("ready");
    } catch (error) {
      setAnalyticsStatus(error.message);
    }
  }, [analyticsFilters]);

  useEffect(() => {
    if (activePage === "knowledge") loadDocuments();
    if (activePage === "analytics") loadAnalytics();
  }, [activePage, loadDocuments, loadAnalytics]);

  const updateFilter = (key, value) => {
    const next = { ...analyticsFilters, [key]: value };
    setAnalyticsFilters(next);
    loadAnalytics(next);
  };

  const resetFilters = () => {
    const cleared = {
      domain: "all",
      query_type: "all",
      confidence_level: "all",
      status: "all",
      days: "all",
    };
    setAnalyticsFilters(cleared);
    loadAnalytics(cleared);
  };

  const starterPrompts = [
    { label: "Explore a topic", query: "What is artificial intelligence?" },
    { label: "Summarize docs", query: "Summarize the key points from my documents." },
    { label: "Explain step by step", query: "Explain a concept step by step." },
    { label: "Compare concepts", query: "Compare supervised and unsupervised learning." },
  ];

  const renderAssistantMessage = (message) => {
    const sources = message.sources || [];
    const maxRelevance = sources.reduce((max, s) => {
      const val = typeof s.relevance_score === "number" ? s.relevance_score : -1;
      return val > max ? val : max;
    }, -1);
    const isSpeakingThis = speakingId === message.id;

    return (
      <>
        <p className="message-text">{message.content}</p>

        {!message.isError && ttsSupported && (
          <div className="tts-controls">
            {!isSpeakingThis ? (
              <button className="tts-btn" onClick={() => speakMessage(message)} title="Read response aloud">
                <Volume2 size={13} />
                <span>Read aloud</span>
              </button>
            ) : (
              <>
                {speechPaused ? (
                  <button className="tts-btn active" onClick={() => speakMessage(message)} title="Resume speech">
                    <Play size={13} />
                    <span>Resume</span>
                  </button>
                ) : (
                  <button className="tts-btn active" onClick={pauseSpeaking} title="Pause speech">
                    <Pause size={13} />
                    <span>Pause</span>
                  </button>
                )}
                <button className="tts-btn" onClick={stopSpeaking} title="Stop speech">
                  <Square size={12} />
                  <span>Stop</span>
                </button>
              </>
            )}
          </div>
        )}

        {message.needsClarification && message.clarificationQuestions?.length > 0 && (
          <div className="clarification-box">
            <span className="clarification-label">Clarification needed — select or type details:</span>
            <div className="clarification-chips">
              {message.clarificationQuestions.map((question, idx) => (
                <button
                  key={idx}
                  className="clarification-chip"
                  onClick={() => {
                    setInput(question);
                    inputRef.current?.focus();
                  }}
                >
                  {question}
                </button>
              ))}
            </div>
          </div>
        )}

        {!message.isError && (
          <div className="answer-details">
            <div className="answer-metadata">
              {typeof message.confidence === "number" && (
                <span className={getConfidenceClass(message.confidenceLevel)}>
                  Confidence: {(message.confidence * 100).toFixed(1)}% · {message.confidenceLevel || "unspecified"}
                </span>
              )}
              {maxRelevance >= 0 && (
                <span className="meta-relevance">
                  Top relevance: {(maxRelevance * 100).toFixed(1)}%
                </span>
              )}
              {message.queryType && (
                <span className="meta-type">
                  Type: {message.queryType}
                  {typeof message.classificationConfidence === "number"
                    ? ` (${(message.classificationConfidence * 100).toFixed(0)}%)`
                    : ""}
                </span>
              )}
              <span className="meta-mode">
                {message.generationMode === "extractive_fallback"
                  ? "Extractive fallback"
                  : message.generationMode || "LLM generated"}
              </span>
              {message.usedMemory && (
                <span className="meta-memory">Context memory active</span>
              )}
            </div>

            {message.refinedQuery && (
              <p className="refined-query-note">Resolved query: {message.refinedQuery}</p>
            )}

            {sources.length > 0 ? (
              <details className="sources-panel">
                <summary>
                  <ShieldCheck size={14} className="summary-icon" />
                  <span>Response transparency · {sources.length} source{sources.length > 1 ? "s" : ""} & citations</span>
                </summary>
                {sources.map((source, index) => (
                  <div className="source-card" key={source.evidence_id || source.chunk_id || index}>
                    <div className="source-card-head">
                      <strong>{source.evidence_id || `E${String(index + 1).padStart(2, "0")}`}</strong>
                      {source.chunk_id && <span className="source-chip">Chunk: {source.chunk_id}</span>}
                      {typeof source.relevance_score === "number" && (
                        <span className="source-score">Relevance: {(source.relevance_score * 100).toFixed(1)}%</span>
                      )}
                    </div>
                    <p className="source-doc-name">{source.source_document || "Knowledge source"}</p>
                    <div className="source-meta-line">
                      {source.page != null && <span>Page {source.page}</span>}
                      {source.section && <span>{source.section}</span>}
                    </div>
                    {source.retrieved_text && <p className="source-excerpt">{source.retrieved_text}</p>}
                  </div>
                ))}
              </details>
            ) : !message.needsClarification ? (
              <div className="no-evidence-box">
                <AlertCircle size={14} />
                <span>
                  No retrieved document chunks met the minimum relevance threshold ({minScore.toFixed(2)}).
                </span>
              </div>
            ) : null}

            {message.errorInfo?.message && <p className="generation-note">{message.errorInfo.message}</p>}
          </div>
        )}

        {message.isError && <span className="pending-note">Check that the NEXUS API server is running.</span>}
      </>
    );
  };

  const summary = analytics?.summary || {};
  const availableFilters = analytics?.summary?.available_filters || {};
  const gaps = analytics?.knowledge_gaps || [];
  const themes = analytics?.recurring_themes || [];
  const recentQueries = analytics?.recent_queries || [];

  return (
    <div className="nexus-app">
      <aside className={`sidebar ${sidebarOpen ? "" : "sidebar-closed"}`}>
        <div className="sidebar-top">
          <div className="brand"><div className="brand-icon"><Sparkles size={19} /></div><span>NEXUS</span></div>
          <button className="icon-button" onClick={() => setSidebarOpen(false)} aria-label="Close sidebar"><PanelLeftClose size={19} /></button>
        </div>
        <button className="new-chat-button" onClick={newChat}><Plus size={18} /><span>New chat</span></button>
        <label className="sidebar-search">
          <Search size={16} />
          <input value={searchTerm} onChange={(event) => setSearchTerm(event.target.value)} placeholder="Search conversations" aria-label="Search conversations" />
          {searchTerm && <button className="clear-search" onClick={() => setSearchTerm("")} aria-label="Clear search"><X size={13} /></button>}
        </label>
        <div className="sidebar-section">
          <p className="section-label">WORKSPACE</p>
          <button className={`nav-item ${activePage === "chat" ? "active" : ""}`} onClick={() => setActivePage("chat")}><MessageSquare size={17} /><span>AI Assistant</span></button>
          <button className={`nav-item ${activePage === "knowledge" ? "active" : ""}`} onClick={() => setActivePage("knowledge")}><BookOpen size={17} /><span>Knowledge Base</span></button>
          <button className={`nav-item ${activePage === "analytics" ? "active" : ""}`} onClick={() => setActivePage("analytics")}><BarChart3 size={17} /><span>Analytics</span></button>
        </div>
        <div className="sidebar-section history-section">
          <p className="section-label">RECENT CHATS</p>
          {filteredHistory.map((chat) => (
            <div className={`history-entry ${activeChatId === chat.id ? "selected" : ""}`} key={chat.id}>
              <button className="history-item" onClick={() => openHistory(chat)}><MessageSquare size={15} /><span>{chat.title}</span></button>
              <button className="history-delete" onClick={(event) => deleteChat(event, chat.id)} title="Delete conversation" aria-label="Delete conversation"><Trash2 size={14} /></button>
            </div>
          ))}
          {filteredHistory.length === 0 && <p className="empty-history">{searchTerm ? "No matching conversations." : "Your conversations will appear here."}</p>}
        </div>
        <div className="sidebar-bottom">
          <button className="nav-item" onClick={() => setSettingsOpen(true)}><Settings size={17} /><span>Settings</span></button>
          <div className="sidebar-status"><span className={`status-dot ${apiStatus}`} /><span>API {apiStatus === "online" ? "connected" : apiStatus === "offline" ? "offline" : "checking"}</span></div>
        </div>
      </aside>

      <main className="main-panel">
        <header className="topbar">
          <div className="topbar-left">
            {!sidebarOpen && <button className="icon-button reopen-sidebar" onClick={() => setSidebarOpen(true)} aria-label="Open sidebar"><PanelLeftOpen size={19} /></button>}
            <span className="page-name">{activePage === "chat" ? "AI Assistant" : activePage === "knowledge" ? "Knowledge Base" : "Analytics"}</span>
            <span className="model-tag"><Sparkles size={13} /> NEXUS AI</span>
          </div>
          <div className="topbar-right"><span className={`status-dot ${apiStatus}`} /><span className="status-text">{apiStatus === "online" ? "Connected" : apiStatus === "offline" ? "API offline" : "Connecting"}</span></div>
        </header>

        {activePage === "chat" && (
          <div className="chat-layout">
            <div className={`chat-content ${messages.length === 0 ? "welcome-layout" : ""}`}>
              {messages.length === 0 ? (
                <div className="welcome">
                  <NexusBotHero />
                  <h1>What would you like to <span>know?</span></h1>
                  <p>Ask questions across your indexed documents with grounded citations and voice playback.</p>

                  <div className="prompt-pills">
                    {starterPrompts.map((item) => (
                      <button
                        key={item.label}
                        className="prompt-pill"
                        onClick={() => {
                          setInput(item.query);
                          inputRef.current?.focus();
                        }}
                      >
                        <span>{item.label}</span>
                        <ArrowUpRight size={13} />
                      </button>
                    ))}
                    <button className="prompt-pill accent" onClick={() => setActivePage("knowledge")}>
                      <BookOpen size={13} />
                      <span>Knowledge Base</span>
                    </button>
                  </div>

                  <button className="spec-strip" onClick={() => setSettingsOpen(true)} title="Click to tune retrieval & voice settings">
                    <span><SlidersHorizontal size={12} /> RAG Engine: {apiStatus === "online" ? "Ready" : "Offline"}</span>
                    <span className="spec-sep" />
                    <span>Top-K: {topK}</span>
                    <span className="spec-sep" />
                    <span>Min Score: {minScore.toFixed(2)}</span>
                    <span className="spec-sep" />
                    <span>Voice: {voiceLang}</span>
                    <span className="spec-sep" />
                    <span>Chats: {chatHistory.length}</span>
                  </button>
                </div>
              ) : (
                <div className="message-list">
                  {messages.map((message) => (
                    <div className={`message-row ${message.role}`} key={message.id}>
                      <div className={`message-avatar ${message.role}`}>{message.role === "user" ? "P" : <Sparkles size={17} />}</div>
                      <div className="message-body">
                        <strong>{message.role === "user" ? "You" : "NEXUS"}</strong>
                        {message.role === "assistant"
                          ? renderAssistantMessage(message)
                          : <p className="message-text">{message.content}</p>}
                      </div>
                    </div>
                  ))}
                  {loading && (
                    <div className="message-row assistant">
                      <div className="message-avatar assistant"><Sparkles size={17} /></div>
                      <div className="message-body">
                        <strong>NEXUS</strong>
                        <p className="loading-text">Searching your knowledge base<span className="loading-dots">...</span></p>
                      </div>
                    </div>
                  )}
                  <div ref={bottomRef} />
                </div>
              )}
            </div>

            <div className="composer-area">
              {voiceError && (
                <div className="voice-error-bar">
                  <AlertCircle size={13} />
                  <span>{voiceError}</span>
                  <button onClick={() => setVoiceError("")} aria-label="Dismiss voice message"><X size={13} /></button>
                </div>
              )}
              <div className="composer">
                <textarea
                  ref={inputRef}
                  value={input}
                  onChange={(event) => {
                    setInput(event.target.value);
                    if (voiceError) setVoiceError("");
                  }}
                  onKeyDown={handleKeyDown}
                  placeholder={listening ? "Listening... speak your question" : "Ask anything about your knowledge base..."}
                  rows={1}
                  disabled={loading}
                />
                <div className="composer-actions">
                  <div className="composer-tools">
                    <button
                      className="tool-button"
                      title="Upload documents"
                      onClick={() => {
                        setActivePage("knowledge");
                        setTimeout(() => fileRef.current?.click(), 100);
                      }}
                    >
                      <Paperclip size={18} />
                    </button>
                    <span className="composer-hint">
                      {listening ? "Recording — click mic again to stop" : "NEXUS searches your indexed knowledge"}
                    </span>
                  </div>
                  <div className="send-tools">
                    <button
                      className={`tool-button mic-button ${listening ? "listening" : ""}`}
                      onClick={startVoice}
                      title={listening ? "Stop recording" : "Voice input"}
                      disabled={loading}
                    >
                      <Mic size={18} />
                    </button>
                    <button className="send-button" onClick={sendMessage} disabled={!input.trim() || loading} title="Send message">
                      <Send size={17} />
                    </button>
                  </div>
                </div>
              </div>
              <p className="disclaimer">NEXUS answers using your indexed documents. Verify important information.</p>
            </div>
          </div>
        )}

        {activePage === "knowledge" && (
          <section className="module-page">
            <div className="module-heading">
              <div>
                <h1>Knowledge Base</h1>
                <p>Manage the documents NEXUS uses to answer questions.</p>
              </div>
              <div className="kb-header-actions">
                {documents.length > 0 && (
                  <button className="danger-button" onClick={clearAllDocuments} disabled={deletingDoc === "__all__"}>
                    <Trash2 size={15} />
                    {deletingDoc === "__all__" ? "Clearing..." : "Clear all"}
                  </button>
                )}
                <button className="primary-button" onClick={() => fileRef.current?.click()} disabled={uploading}>
                  <UploadCloud size={16} />
                  {uploading ? "Uploading..." : "Upload documents"}
                </button>
              </div>
            </div>
            <input ref={fileRef} className="hidden-input" type="file" multiple accept=".pdf,.docx,.txt,.csv" onChange={uploadFiles} />
            <div className="module-card upload-card">
              <UploadCloud size={25} />
              <strong>Add knowledge to NEXUS</strong>
              <span>Supported formats: PDF, DOCX, TXT and CSV.</span>
              <button className="secondary-button" onClick={() => fileRef.current?.click()} disabled={uploading}>Choose files</button>
              <small>Files are extracted, chunked (800 chars, 120 overlap), embedded, and indexed into SQLite vector storage.</small>
            </div>
            <div className="module-heading list-heading">
              <div>
                <h2>Indexed documents ({documents.length})</h2>
                <p>Documents currently available to the assistant.</p>
              </div>
              <button className="icon-button light-icon" onClick={loadDocuments} title="Refresh documents"><RefreshCw size={17} /></button>
            </div>
            {documentsStatus === "loading" && <div className="module-card muted-state">Loading document library...</div>}
            {documentsStatus !== "loading" && documentsStatus !== "ready" && (
              <div className="module-card muted-state">
                <Database size={20} />
                <strong>Document API not connected</strong>
                <span>{documentsStatus === "idle" ? "Checking document service..." : documentsStatus}</span>
              </div>
            )}
            {documentsStatus === "ready" && (
              <div className="document-list">
                {documents.length ? documents.map((doc, i) => {
                  const docName = doc.filename || doc.name || doc.source || `Document ${i + 1}`;
                  return (
                    <div className="document-row" key={doc.id || docName}>
                      <FileText size={19} />
                      <div className="doc-info">
                        <strong>{docName}</strong>
                        <span>{doc.chunks ?? doc.chunk_count ?? "Indexed"} chunks</span>
                      </div>
                      <button
                        className="icon-button doc-delete-btn"
                        title={`Delete ${docName}`}
                        onClick={() => deleteDocument(docName)}
                        disabled={deletingDoc === docName}
                      >
                        <Trash2 size={15} />
                      </button>
                    </div>
                  );
                }) : <div className="module-card muted-state">No documents indexed yet. Upload PDF, DOCX, TXT, or CSV files above.</div>}
              </div>
            )}
          </section>
        )}

        {activePage === "analytics" && (
          <section className="module-page">
            <div className="module-heading">
              <div>
                <h1>Analytics & Knowledge Gaps</h1>
                <p>Track query volume, confidence trends, recurring themes, and missing knowledge (stored in analytics.db).</p>
              </div>
              <button className="icon-button light-icon" onClick={() => loadAnalytics()} title="Refresh analytics"><RefreshCw size={17} /></button>
            </div>

            {/* M4.1 Filter Bar */}
            <div className="analytics-filters">
              <span className="filter-label"><Filter size={13} /> Filters</span>
              <select value={analyticsFilters.domain} onChange={(e) => updateFilter("domain", e.target.value)}>
                <option value="all">All domains</option>
                {(availableFilters.domains || []).map((d) => <option key={d} value={d}>{d}</option>)}
              </select>
              <select value={analyticsFilters.query_type} onChange={(e) => updateFilter("query_type", e.target.value)}>
                <option value="all">All query types</option>
                {(availableFilters.query_types || []).map((t) => <option key={t} value={t}>{t}</option>)}
              </select>
              <select value={analyticsFilters.confidence_level} onChange={(e) => updateFilter("confidence_level", e.target.value)}>
                <option value="all">All confidence</option>
                {(availableFilters.confidence_levels || []).map((c) => <option key={c} value={c}>{c}</option>)}
              </select>
              <select value={analyticsFilters.status} onChange={(e) => updateFilter("status", e.target.value)}>
                <option value="all">All statuses</option>
                {(availableFilters.statuses || []).map((s) => <option key={s} value={s}>{s}</option>)}
              </select>
              <select value={analyticsFilters.days} onChange={(e) => updateFilter("days", e.target.value)}>
                <option value="all">All time</option>
                <option value="1">Last 24h</option>
                <option value="7">Last 7 days</option>
                <option value="30">Last 30 days</option>
              </select>
              <button className="filter-reset-btn" onClick={resetFilters}>Reset</button>
            </div>

            {analyticsStatus === "loading" && <div className="module-card muted-state">Loading analytics...</div>}
            {analyticsStatus !== "ready" && analyticsStatus !== "loading" && (
              <div className="module-card muted-state">
                <Activity size={22} />
                <strong>Analytics API not connected</strong>
                <span>{analyticsStatus === "idle" ? "Waiting for analytics service..." : analyticsStatus}</span>
              </div>
            )}

            {analyticsStatus === "ready" && (
              <>
                <div className="analytics-grid">
                  <div className="metric-card"><span>Total queries</span><strong>{summary.total_queries ?? 0}</strong></div>
                  <div className="metric-card"><span>Average confidence</span><strong>{formatPct(summary.average_confidence)}</strong></div>
                  <div className="metric-card"><span>Avg top relevance</span><strong>{formatPct(summary.avg_top_relevance)}</strong></div>
                  <div className="metric-card"><span>Unanswered queries</span><strong>{summary.unanswered_queries ?? 0}</strong></div>
                  <div className="metric-card"><span>Low confidence</span><strong>{summary.low_confidence_queries ?? 0}</strong></div>
                  <div className="metric-card"><span>Clarifications triggered</span><strong>{summary.clarification_queries ?? 0}</strong></div>
                </div>

                <div className="analytics-panels">
                  <div className="analytics-panel">
                    <h3><AlertTriangle size={15} /> Detected Knowledge Gaps</h3>
                    {gaps.length > 0 ? (
                      <div className="gap-list">
                        {gaps.map((gap, idx) => (
                          <div className="gap-row" key={`${gap.query}-${idx}`}>
                            <div className="gap-main">
                              <strong>{gap.query}</strong>
                              <small>{gap.occurrences}× · {gap.query_type} · avg conf {formatPct(gap.avg_confidence)}</small>
                            </div>
                            <span className={`gap-badge ${gap.gap_severity}`}>{gap.gap_severity}</span>
                          </div>
                        ))}
                      </div>
                    ) : <p className="panel-empty">No knowledge gaps detected for the current filters.</p>}
                  </div>

                  <div className="analytics-panel">
                    <h3><TrendingUp size={15} /> Recurring Query Themes</h3>
                    {themes.length > 0 ? (
                      <div className="theme-chips">
                        {themes.map((item) => (
                          <span className="theme-chip" key={item.theme}>
                            {item.theme} <em>{item.count}</em>
                          </span>
                        ))}
                      </div>
                    ) : <p className="panel-empty">Run more queries to surface recurring themes.</p>}

                    <h3 className="panel-subhead">By Query Type</h3>
                    {(summary.by_query_type || []).length > 0 ? (
                      <div className="breakdown-list">
                        {summary.by_query_type.map((row) => (
                          <div className="breakdown-row" key={row.label}>
                            <span>{row.label}</span>
                            <strong>{row.count}</strong>
                          </div>
                        ))}
                      </div>
                    ) : <p className="panel-empty">No classification data yet.</p>}
                  </div>
                </div>

                <div className="analytics-panels">
                  <div className="analytics-panel">
                    <h3>Confidence Trend (Daily)</h3>
                    {(summary.confidence_trend || []).length > 0 ? (
                      <div className="breakdown-list">
                        {summary.confidence_trend.map((point) => (
                          <div className="breakdown-row" key={point.date}>
                            <span>{point.date} ({point.queries} queries)</span>
                            <strong>{formatPct(point.avg_confidence)}</strong>
                          </div>
                        ))}
                      </div>
                    ) : <p className="panel-empty">No daily trend data yet.</p>}
                  </div>

                  <div className="analytics-panel">
                    <h3>Top Referenced Domains</h3>
                    {(summary.top_domains || []).length > 0 ? (
                      <div className="breakdown-list">
                        {summary.top_domains.map((row) => (
                          <div className="breakdown-row" key={row.label}>
                            <span className="domain-ellipsis" title={row.label}>{row.label}</span>
                            <strong>{row.count} · {formatPct(row.avg_confidence)}</strong>
                          </div>
                        ))}
                      </div>
                    ) : <p className="panel-empty">No domain hits yet.</p>}
                  </div>
                </div>

                <div className="analytics-panel recent-panel">
                  <h3>Recent Query Log ({recentQueries.length})</h3>
                  {recentQueries.length > 0 ? (
                    <div className="recent-query-list">
                      {recentQueries.map((item) => (
                        <div className="recent-query-row" key={item.id}>
                          <div className="recent-query-main">
                            <strong>{item.query}</strong>
                            <small>{item.domain} · {item.query_type} · {item.processing_status}</small>
                          </div>
                          <span className={`recent-conf ${getConfidenceClass(item.confidence_level)}`}>
                            {formatPct(item.confidence_score)}
                          </span>
                        </div>
                      ))}
                    </div>
                  ) : <p className="panel-empty">No queries logged yet. Ask a question in AI Assistant.</p>}
                </div>
              </>
            )}
          </section>
        )}
      </main>

      {settingsOpen && (
        <div className="modal-backdrop" onClick={() => setSettingsOpen(false)}>
          <section className="settings-modal" onClick={(event) => event.stopPropagation()}>
            <div className="modal-heading">
              <div>
                <h2>Settings</h2>
                <p>Configure retrieval and voice settings for this workspace.</p>
              </div>
              <button className="icon-button light-icon" onClick={() => setSettingsOpen(false)} aria-label="Close settings"><X size={18} /></button>
            </div>
            <label className="setting-row">
              <span><strong>Retrieved passages</strong><small>Number of knowledge chunks considered per question.</small></span>
              <select value={topK} onChange={(event) => setTopK(Number(event.target.value))}>
                <option value={1}>1</option>
                <option value={3}>3</option>
                <option value={5}>5</option>
                <option value={8}>8</option>
              </select>
            </label>
            <label className="setting-row">
              <span><strong>Minimum relevance</strong><small>Minimum similarity score for retrieved evidence.</small></span>
              <select value={minScore} onChange={(event) => setMinScore(Number(event.target.value))}>
                <option value={0.2}>0.20</option>
                <option value={0.25}>0.25</option>
                <option value={0.3}>0.30</option>
                <option value={0.35}>0.35</option>
                <option value={0.4}>0.40</option>
              </select>
            </label>
            <label className="setting-row">
              <span><strong>Voice language</strong><small>Used for both speech recognition and read aloud.</small></span>
              <select value={voiceLang} onChange={(event) => setVoiceLang(event.target.value)}>
                <option value="en-IN">English (India)</option>
                <option value="en-US">English (US)</option>
                <option value="en-GB">English (UK)</option>
                <option value="en-AU">English (Australia)</option>
              </select>
            </label>
            {availableVoices.length > 0 && (
              <label className="setting-row">
                <span><strong>Playback voice</strong><small>Voice used when reading responses aloud.</small></span>
                <select value={selectedVoiceURI} onChange={(event) => setSelectedVoiceURI(event.target.value)}>
                  <option value="">Auto-match language</option>
                  {availableVoices.slice(0, 25).map((voice) => (
                    <option key={voice.voiceURI} value={voice.voiceURI}>
                      {voice.name} ({voice.lang})
                    </option>
                  ))}
                </select>
              </label>
            )}
            <label className="setting-row">
              <span><strong>Speech speed</strong><small>Playback speed for Text-to-Speech.</small></span>
              <select value={speechRate} onChange={(event) => setSpeechRate(Number(event.target.value))}>
                <option value={0.85}>0.85x</option>
                <option value={1}>1.0x</option>
                <option value={1.15}>1.15x</option>
                <option value={1.3}>1.3x</option>
              </select>
            </label>
            <div className="settings-footer">
              <span>API: {API_URL}</span>
              <button className="primary-button" onClick={() => setSettingsOpen(false)}>Done</button>
            </div>
          </section>
        </div>
      )}
    </div>
  );
}

export default App;