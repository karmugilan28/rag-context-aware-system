import { useState, useRef, useEffect, useCallback } from 'react'
import ReactMarkdown from 'react-markdown'

const API = ''  // Uses Vite proxy

// ── Utilities ──────────────────────────────────────────────────────────────

function genSessionId() {
  return 'sess_' + Math.random().toString(36).slice(2, 10)
}

function confidenceClass(score) {
  if (score >= 0.7) return 'confidence-high'
  if (score >= 0.4) return 'confidence-med'
  return 'confidence-low'
}

function formatMs(ms) {
  if (!ms) return '—'
  return ms >= 1000 ? `${(ms/1000).toFixed(1)}s` : `${Math.round(ms)}ms`
}

// ── Toast ──────────────────────────────────────────────────────────────────

function Toast({ message, type, onClose }) {
  useEffect(() => {
    const t = setTimeout(onClose, 4000)
    return () => clearTimeout(t)
  }, [onClose])
  return <div className={`toast ${type}`}>{message}</div>
}

// ── Agent Trace Visualiser ─────────────────────────────────────────────────

const AGENT_ICONS = {
  retriever_agent: '🔍',
  context_manager_agent: '🧠',
  response_generator_agent: '✨',
  validator_agent: '🛡️',
}

function AgentTrace({ traces }) {
  return (
    <div className="trace-steps">
      {traces.map((t, i) => (
        <div key={i} className={`trace-step ${t.status}`}>
          <span className="trace-step-icon">{AGENT_ICONS[t.agent_name] || '🤖'}</span>
          <span className="trace-step-name">{t.agent_name.replace(/_/g, ' ')}</span>
          {t.error && <span style={{ color: 'var(--accent-danger)', fontSize: '11px' }}>⚠ {t.error}</span>}
          <span className="trace-step-time">{formatMs(t.duration_ms)}</span>
        </div>
      ))}
    </div>
  )
}

// ── Retrieved Chunks ───────────────────────────────────────────────────────

function ChunkList({ chunks }) {
  return (
    <div className="chunks-list">
      {chunks.slice(0, 4).map((c, i) => (
        <div key={i} className="chunk-item">
          <div className="chunk-header">
            <span className="chunk-source" title={c.document_id}>📄 {c.document_id}</span>
            <div className="chunk-scores">
              <span className="score-pill" title="Final relevance score">
                {(c.final_score * 100).toFixed(0)}%
              </span>
              <span className="score-pill" title="Semantic similarity">
                S:{(c.semantic_score * 100).toFixed(0)}%
              </span>
            </div>
          </div>
          <div className="chunk-text">{c.text}</div>
        </div>
      ))}
    </div>
  )
}

// ── Message Component ──────────────────────────────────────────────────────

function Message({ msg }) {
  const [showDetail, setShowDetail] = useState(false)
  const isUser = msg.role === 'user'

  if (isUser) {
    return (
      <div className="message user">
        <div className="message-avatar">👤</div>
        <div className="message-body">
          <div className="message-bubble">{msg.content}</div>
        </div>
      </div>
    )
  }

  const { content, meta } = msg
  const confidence = meta?.guardrail?.confidence_score ?? 0
  const risk = meta?.guardrail?.hallucination_risk ?? 'low'
  const chunks = meta?.retrieved_chunks ?? []
  const traces = meta?.agent_traces ?? []
  const snap = meta?.context_snapshot ?? {}

  return (
    <div className="message assistant">
      <div className="message-avatar">⚡</div>
      <div className="message-body">
        <div className="message-bubble">
          <ReactMarkdown>{content}</ReactMarkdown>
        </div>

        {meta && (
          <>
            <div className="message-meta-toggle">
              <button
                className={`meta-badge ${confidenceClass(confidence)}`}
                onClick={() => setShowDetail(d => !d)}
              >
                🎯 {(confidence * 100).toFixed(0)}% confidence
              </button>
              <span className="meta-badge">
                {risk === 'low' ? '✅' : risk === 'medium' ? '⚠️' : '🚨'} {risk} risk
              </span>
              <span className="meta-badge">
                📚 {chunks.length} chunks
              </span>
              <span className="meta-badge">
                ⚡ {formatMs(meta.latency_ms)}
              </span>
              <span className="meta-badge">
                🪙 {snap.total_tokens ?? 0} tokens ({((snap.budget_used_pct ?? 0) * 100).toFixed(0)}%)
              </span>
            </div>

            {showDetail && (
              <div className="message-detail">
                {traces.length > 0 && (
                  <div>
                    <div className="detail-section-title">Agent Pipeline</div>
                    <AgentTrace traces={traces} />
                  </div>
                )}
                {chunks.length > 0 && (
                  <div>
                    <div className="detail-section-title">Retrieved Context ({chunks.length} chunks)</div>
                    <ChunkList chunks={chunks} />
                  </div>
                )}
                {snap && (
                  <div>
                    <div className="detail-section-title">Context Budget</div>
                    <div className="flex gap-8" style={{ fontSize: '12px', fontFamily: 'var(--font-mono)', flexWrap: 'wrap' }}>
                      <span>System: {snap.system_tokens}tk</span>
                      <span>History: {snap.user_tokens}tk</span>
                      <span>RAG: {snap.retrieved_tokens}tk</span>
                      {snap.compressed && <span style={{ color: 'var(--accent-warning)' }}>⚡ compressed</span>}
                    </div>
                  </div>
                )}
              </div>
            )}
          </>
        )}
      </div>
    </div>
  )
}

// ── Typing Indicator ───────────────────────────────────────────────────────

function TypingIndicator() {
  return (
    <div className="message assistant">
      <div className="message-avatar">⚡</div>
      <div className="message-body">
        <div className="typing-indicator">
          <div className="typing-dot" />
          <div className="typing-dot" />
          <div className="typing-dot" />
        </div>
      </div>
    </div>
  )
}

// ── Suggested Queries ──────────────────────────────────────────────────────

const SUGGESTIONS = [
  "What is context fragmentation in RAG systems?",
  "How does hybrid search improve retrieval quality?",
  "Explain the Model Context Protocol (MCP)",
  "What is Reciprocal Rank Fusion (RRF)?",
]

// ── Chat Panel ─────────────────────────────────────────────────────────────

function ChatPanel({ sessionId, setSessionId, showToast }) {
  const [messages, setMessages] = useState([])
  const [input, setInput] = useState('')
  const [loading, setLoading] = useState(false)
  const bottomRef = useRef(null)
  const textareaRef = useRef(null)

  useEffect(() => {
    bottomRef.current?.scrollIntoView({ behavior: 'smooth' })
  }, [messages, loading])

  const sendMessage = useCallback(async (queryOverride) => {
    const query = (queryOverride || input).trim()
    if (!query || loading) return

    let sid = sessionId
    if (!sid) {
      sid = genSessionId()
      setSessionId(sid)
    }

    setMessages(prev => [...prev, { role: 'user', content: query }])
    setInput('')
    setLoading(true)

    try {
      const res = await fetch(`${API}/chat`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ query, session_id: sid }),
      })

      if (!res.ok) {
        const err = await res.json()
        throw new Error(err.detail || 'Request failed')
      }

      const data = await res.json()
      setMessages(prev => [
        ...prev,
        {
          role: 'assistant',
          content: data.answer,
          meta: data,
        },
      ])
    } catch (err) {
      showToast(err.message, 'error')
      setMessages(prev => [
        ...prev,
        {
          role: 'assistant',
          content: '⚠️ **Error:** ' + err.message,
          meta: null,
        },
      ])
    } finally {
      setLoading(false)
    }
  }, [input, sessionId, loading, setSessionId, showToast])

  const handleKeyDown = (e) => {
    if (e.key === 'Enter' && !e.shiftKey) {
      e.preventDefault()
      sendMessage()
    }
  }

  const newSession = () => {
    setSessionId(genSessionId())
    setMessages([])
  }

  return (
    <div className="chat-panel">
      <div className="chat-messages">
        {messages.length === 0 ? (
          <div className="welcome-screen">
            <div className="welcome-icon">⚡</div>
            <h1 className="welcome-title">ContextForge RAG</h1>
            <p className="welcome-subtitle">
              Ask anything from your knowledge base. The system uses hybrid semantic + 
              keyword search with multi-agent orchestration to deliver grounded, accurate answers.
            </p>
            <div className="welcome-chips">
              {SUGGESTIONS.map((s, i) => (
                <button key={i} className="welcome-chip" onClick={() => sendMessage(s)}>
                  {s}
                </button>
              ))}
            </div>
          </div>
        ) : (
          <>
            {messages.map((m, i) => <Message key={i} msg={m} />)}
            {loading && <TypingIndicator />}
          </>
        )}
        <div ref={bottomRef} />
      </div>

      <div className="chat-input-area">
        <div className="session-info">
          Session: {sessionId || 'none'} · {messages.filter(m => m.role === 'user').length} turns ·
          <button onClick={newSession} style={{ background: 'none', border: 'none', color: 'var(--accent-primary)', cursor: 'pointer', marginLeft: '6px', fontSize: '11px' }}>
            New Session
          </button>
        </div>
        <div className="input-row">
          <textarea
            ref={textareaRef}
            className="chat-input"
            placeholder="Ask a question about your documents..."
            value={input}
            onChange={e => setInput(e.target.value)}
            onKeyDown={handleKeyDown}
            disabled={loading}
            rows={1}
            style={{ height: 'auto' }}
            onInput={e => {
              e.target.style.height = 'auto'
              e.target.style.height = Math.min(e.target.scrollHeight, 200) + 'px'
            }}
          />
          <button
            id="send-btn"
            className="send-btn"
            onClick={() => sendMessage()}
            disabled={loading || !input.trim()}
            title="Send message (Enter)"
          >
            {loading ? '⏳' : '➤'}
          </button>
        </div>
      </div>
    </div>
  )
}

// ── Upload Panel ───────────────────────────────────────────────────────────

function UploadPanel({ showToast, onDocsChange }) {
  const [uploading, setUploading] = useState(false)
  const [progress, setProgress] = useState(0)
  const [documents, setDocuments] = useState([])
  const [dragActive, setDragActive] = useState(false)
  const fileRef = useRef(null)

  const fetchDocs = useCallback(async () => {
    try {
      const res = await fetch(`${API}/ingest/documents`)
      if (res.ok) {
        const data = await res.json()
        setDocuments(data.documents || [])
        onDocsChange(data.documents?.length || 0)
      }
    } catch {}
  }, [onDocsChange])

  useEffect(() => { fetchDocs() }, [fetchDocs])

  const uploadFile = async (file) => {
    if (!file) return
    setUploading(true)
    setProgress(10)

    const formData = new FormData()
    formData.append('file', file)

    try {
      setProgress(40)
      const res = await fetch(`${API}/ingest`, { method: 'POST', body: formData })
      setProgress(80)

      if (!res.ok) {
        const err = await res.json()
        throw new Error(err.detail || 'Upload failed')
      }

      const data = await res.json()
      setProgress(100)
      showToast(`✅ Ingested "${data.filename}" → ${data.chunk_count} chunks`, 'success')
      setTimeout(() => { setProgress(0); fetchDocs() }, 800)
    } catch (err) {
      showToast(err.message, 'error')
      setProgress(0)
    } finally {
      setUploading(false)
    }
  }

  const onFileSelect = (e) => {
    const file = e.target.files?.[0]
    if (file) uploadFile(file)
    e.target.value = ''
  }

  const onDrop = (e) => {
    e.preventDefault()
    setDragActive(false)
    const file = e.dataTransfer.files?.[0]
    if (file) uploadFile(file)
  }

  const getDocIcon = (filename) => {
    const ext = filename?.split('.').pop()?.toLowerCase()
    const icons = { pdf: '📕', txt: '📄', md: '📝', docx: '📘', html: '🌐' }
    return icons[ext] || '📄'
  }

  return (
    <div className="upload-panel">
      <h2 className="panel-title">📚 Knowledge Base</h2>

      <div
        id="dropzone"
        className={`dropzone ${dragActive ? 'active' : ''}`}
        onClick={() => fileRef.current?.click()}
        onDragOver={e => { e.preventDefault(); setDragActive(true) }}
        onDragLeave={() => setDragActive(false)}
        onDrop={onDrop}
      >
        <div className="dropzone-icon">{uploading ? '⏳' : '☁️'}</div>
        <div className="dropzone-title">{uploading ? 'Ingesting document...' : 'Drop a document here'}</div>
        <div className="dropzone-subtitle">or click to browse your files</div>
        <div className="dropzone-formats">PDF · TXT · DOCX · MD · HTML</div>
        <input ref={fileRef} type="file" accept=".pdf,.txt,.md,.docx,.html" style={{ display: 'none' }} onChange={onFileSelect} />
      </div>

      {progress > 0 && (
        <div className="upload-progress">
          <div className="flex justify-between items-center text-sm">
            <span>Processing document...</span>
            <span style={{ fontFamily: 'var(--font-mono)', color: 'var(--accent-primary)' }}>{progress}%</span>
          </div>
          <div className="progress-bar-track">
            <div className="progress-bar-fill" style={{ width: `${progress}%` }} />
          </div>
        </div>
      )}

      {documents.length > 0 && (
        <>
          <div style={{ fontSize: '14px', fontWeight: '600', color: 'var(--text-secondary)' }}>
            📦 {documents.length} document{documents.length !== 1 ? 's' : ''} indexed
          </div>
          <div className="documents-grid">
            {documents.map((doc, i) => (
              <div key={i} className="doc-card">
                <div className="doc-icon">{getDocIcon(doc.filename)}</div>
                <div className="doc-name">{doc.filename}</div>
                <div className="doc-meta">
                  {doc.chunk_count} chunks · {doc.size_bytes ? (doc.size_bytes / 1024).toFixed(1) + ' KB' : '?'}
                </div>
                {doc.tags?.map(t => <span key={t} className="doc-tag">{t}</span>)}
              </div>
            ))}
          </div>
        </>
      )}
    </div>
  )
}

// ── Metrics Panel ──────────────────────────────────────────────────────────

function MetricsPanel() {
  const [metrics, setMetrics] = useState(null)
  const [traces, setTraces] = useState([])
  const [loading, setLoading] = useState(true)

  const fetchMetrics = useCallback(async () => {
    try {
      const [mRes, tRes] = await Promise.all([
        fetch(`${API}/metrics`),
        fetch(`${API}/metrics/traces?n=5`),
      ])
      if (mRes.ok) setMetrics(await mRes.json())
      if (tRes.ok) {
        const d = await tRes.json()
        setTraces(d.traces || [])
      }
    } catch {}
    setLoading(false)
  }, [])

  useEffect(() => {
    fetchMetrics()
    const interval = setInterval(fetchMetrics, 10000)
    return () => clearInterval(interval)
  }, [fetchMetrics])

  if (loading) return (
    <div className="metrics-panel">
      <h2 className="panel-title">📊 Observability</h2>
      <div style={{ display: 'flex', flexDirection: 'column', gap: '8px' }}>
        {[...Array(6)].map((_, i) => <div key={i} className="shimmer" style={{ height: '80px' }} />)}
      </div>
    </div>
  )

  const m = metrics || {}

  const cards = [
    { icon: '📨', label: 'Total Requests', value: m.total_requests ?? 0, unit: 'requests' },
    { icon: '⚡', label: 'Avg Latency', value: m.avg_latency_ms ? m.avg_latency_ms.toFixed(0) : '—', unit: 'ms' },
    { icon: '🎯', label: 'P95 Latency', value: m.p95_latency_ms ? m.p95_latency_ms.toFixed(0) : '—', unit: 'ms' },
    { icon: '📚', label: 'Avg Chunks', value: m.avg_retrieved_chunks ? m.avg_retrieved_chunks.toFixed(1) : '—', unit: 'per query' },
    { icon: '🎯', label: 'Avg Confidence', value: m.avg_confidence_score ? (m.avg_confidence_score * 100).toFixed(0) : '—', unit: '%' },
    { icon: '🚨', label: 'Hallucination Rate', value: m.hallucination_rate !== undefined ? (m.hallucination_rate * 100).toFixed(1) : '—', unit: '%' },
    { icon: '🪙', label: 'Budget Hit Rate', value: m.token_budget_hit_rate !== undefined ? (m.token_budget_hit_rate * 100).toFixed(1) : '—', unit: '%' },
    { icon: '✅', label: 'Success Rate', value: m.success_rate !== undefined ? (m.success_rate * 100).toFixed(0) : '—', unit: '%' },
    { icon: '📦', label: 'Documents', value: m.ingested_documents ?? 0, unit: 'indexed' },
    { icon: '⏱️', label: 'Uptime', value: m.uptime_seconds ? (m.uptime_seconds / 60).toFixed(0) : '—', unit: 'minutes' },
  ]

  return (
    <div className="metrics-panel">
      <div className="flex justify-between items-center">
        <h2 className="panel-title">📊 Observability</h2>
        <button
          onClick={fetchMetrics}
          style={{ background: 'var(--bg-card)', border: '1px solid var(--border)', borderRadius: '8px', padding: '6px 14px', color: 'var(--text-secondary)', cursor: 'pointer', fontSize: '13px' }}
        >
          🔄 Refresh
        </button>
      </div>

      <div className="metrics-grid">
        {cards.map((c, i) => (
          <div key={i} className="metric-card">
            <div className="metric-icon">{c.icon}</div>
            <div className="metric-label">{c.label}</div>
            <div className="metric-value">{c.value}</div>
            <div className="metric-unit">{c.unit}</div>
          </div>
        ))}
      </div>

      {traces.length > 0 && (
        <>
          <h3 style={{ fontSize: '16px', fontWeight: '600', color: 'var(--text-primary)', marginTop: '8px' }}>
            🔍 Recent Pipeline Traces
          </h3>
          <div style={{ display: 'flex', flexDirection: 'column', gap: '12px' }}>
            {traces.map((trace, i) => (
              <div key={i} className="message-detail">
                <div className="flex justify-between items-center text-sm">
                  <span style={{ fontFamily: 'var(--font-mono)', fontSize: '11px', color: 'var(--text-muted)' }}>
                    {trace.request_id}
                  </span>
                  <span style={{ color: trace.success ? 'var(--accent-success)' : 'var(--accent-danger)', fontSize: '12px' }}>
                    {trace.success ? '✅' : '❌'} {formatMs(trace.total_duration_ms)}
                  </span>
                </div>
                <AgentTrace traces={trace.steps.map(s => ({
                  agent_name: s.agent,
                  status: s.success ? 'success' : 'failed',
                  duration_ms: s.duration_ms,
                  error: s.error,
                }))} />
              </div>
            ))}
          </div>
        </>
      )}
    </div>
  )
}

// ── Main App ───────────────────────────────────────────────────────────────

export default function App() {
  const [activeTab, setActiveTab] = useState('chat')
  const [sessionId, setSessionId] = useState('')
  const [docCount, setDocCount] = useState(0)
  const [online, setOnline] = useState(true)
  const [toast, setToast] = useState(null)

  const showToast = useCallback((message, type = 'error') => {
    setToast({ message, type })
  }, [])

  // Health check
  useEffect(() => {
    const check = async () => {
      try {
        const res = await fetch(`${API}/health`)
        setOnline(res.ok)
      } catch {
        setOnline(false)
      }
    }
    check()
    const interval = setInterval(check, 30000)
    return () => clearInterval(interval)
  }, [])

  const tabs = [
    { id: 'chat', icon: '💬', label: 'Chat' },
    { id: 'upload', icon: '📚', label: `Documents${docCount > 0 ? ` (${docCount})` : ''}` },
    { id: 'metrics', icon: '📊', label: 'Observability' },
  ]

  return (
    <div className="app-layout">
      {/* Header */}
      <header className="header">
        <div className="logo">
          <div className="logo-icon">⚡</div>
          <span className="logo-text">ContextForge</span>
          <span className="logo-badge">RAG v1.0</span>
        </div>
        <div className="header-status">
          <div className={`status-dot ${online ? '' : 'offline'}`} />
          <span>{online ? 'Backend Connected' : 'Backend Offline'}</span>
        </div>
      </header>

      {/* Sidebar */}
      <nav className="sidebar">
        <div className="nav-tabs">
          {tabs.map(tab => (
            <button
              key={tab.id}
              id={`nav-${tab.id}`}
              className={`nav-tab ${activeTab === tab.id ? 'active' : ''}`}
              onClick={() => setActiveTab(tab.id)}
            >
              <span className="nav-icon">{tab.icon}</span>
              {tab.label}
            </button>
          ))}
        </div>

        <div className="sidebar-section">
          <div className="sidebar-label">Architecture</div>
          <div style={{ fontSize: '12px', color: 'var(--text-muted)', lineHeight: '1.6' }}>
            🔍 Hybrid Search (FAISS + BM25)<br />
            🧠 MCP Context Protocol<br />
            🤖 4-Agent Pipeline<br />
            🛡️ Guardrails Layer<br />
            📊 Full Observability
          </div>
        </div>
      </nav>

      {/* Main Content */}
      <main className="main-content">
        {activeTab === 'chat' && (
          <ChatPanel
            sessionId={sessionId}
            setSessionId={setSessionId}
            showToast={showToast}
          />
        )}
        {activeTab === 'upload' && (
          <UploadPanel showToast={showToast} onDocsChange={setDocCount} />
        )}
        {activeTab === 'metrics' && <MetricsPanel />}
      </main>

      {toast && (
        <Toast
          message={toast.message}
          type={toast.type}
          onClose={() => setToast(null)}
        />
      )}
    </div>
  )
}
