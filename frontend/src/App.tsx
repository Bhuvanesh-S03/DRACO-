import React, { useEffect, useRef, useState } from 'react'
import ReactMarkdown from 'react-markdown'
import remarkGfm from 'remark-gfm'
import {
  Send,
  Square,
  History,
  BookOpen,
  ChevronDown,
  ChevronUp,
  BarChart3,
  ExternalLink,
} from 'lucide-react'

type Side = 'standard' | 'base_paper' | 'optimized'
type ContentCheck = 'pass' | 'partial' | 'unavailable'

interface SideMetrics {
  time_to_first_token_ms: number | null
  total_ms: number
  input_tokens: number | null
  output_tokens: number | null
  llm_calls: number
  estimated_cost_usd: number | null
  rate_limit_wait_ms: number
  queue_wait_ms?: number
  content_check: ContentCheck
  model: string
  truncated?: boolean
  cache_hit?: boolean
  stale_reuse?: boolean
  dkc_similarity?: number
  dkc_threshold?: number
  execution_plan?: {
    route?: string
    reason?: string
    gnn_conformal?: {
      mode?: string
      inference_ms?: number
      calibration_n?: number
      status?: string
      direct_latency_interval?: { predicted: number; lower: number; upper: number }
    }
  }
}

interface SideState {
  text: string
  firstTokenMs: number | null
  metrics: SideMetrics | null
  error: string | null
  done: boolean
}

interface Summary {
  experiment_id?: string
  points: string[]
  deltas: {
    time_percent: number | null
    tokens_percent: number | null
    cost_percent: number | null
    calls_percent: number | null
    vs_carc_time_percent?: number | null
    vs_carc_tokens_percent?: number | null
    vs_carc_cost_percent?: number | null
    vs_carc_calls_percent?: number | null
  }
}

interface ExperimentRecord {
  experiment_id: string
  created_at: string
  workload_type: string
  prompt_preview: string
  standard: { total_ms: number | null; llm_calls: number | null }
  dkc_llm: { total_ms: number | null; llm_calls: number | null; stale_reuse?: boolean }
  draco: { total_ms: number | null; llm_calls: number | null; route?: string; stale_reuse?: boolean }
}

interface AblationData {
  threshold_sweep?: Array<{
    method: string
    hit_rate: number
    false_reuse_count: number
    false_reuse_rate: number
    safe_recall: number
  }>
  gnn_ablation?: {
    train_dags: number
    test_unseen_dags: number
    gnn_mae_ms: number
    gnn_rmse_ms: number
    non_gnn_mean_mae_ms: number
    non_gnn_mean_rmse_ms: number
    mae_improvement_pct: number
  }
  conformal_ablation?: {
    target_coverage: number
    calibration_n: number
    test_trials: number
    empirical_coverage: number
    mean_interval_width_ms: number
    status: string
    note: string
  }
}

const PIPELINE_STAGES = [
  'DAG Split',
  'GNN Predict',
  'Conformal 90%',
  'Cache Guard',
  'Scheduler',
  'Execute',
  'Verify',
]

const SAMPLE_PROMPTS = [
  {
    label: 'Architecture (3 sections)',
    text: '- Explain React frontend architecture.\n- Explain FastAPI backend architecture.\n- Explain Redis caching architecture.\n\nProvide three independent sections within 150 words.',
  },
  {
    label: 'Entity Edit (Redis → Memcached)',
    text: 'Change only Redis to Memcached while preserving the other two sections.',
  },
  {
    label: 'Finance Loan (Rs 10 lakh)',
    text: 'Analyze a loan of Rs 10 lakh at 10% annual interest for 5 years. Summarize key checks within 120 words.',
  },
  {
    label: 'Numeric Edit (Rs 15 lakh)',
    text: 'Analyze a loan of Rs 15 lakh at 10% annual interest for 5 years. Summarize key checks within 120 words.',
  },
]

const emptySide = (): SideState => ({
  text: '',
  firstTokenMs: null,
  metrics: null,
  error: null,
  done: false,
})

function formatMs(value: number | null | undefined): string {
  if (value === null || value === undefined) return '—'
  if (value > 0 && value < 10) return `${value.toFixed(2)} ms`
  return `${Math.round(value).toLocaleString()} ms`
}

function formatTokens(input: number | null, output: number | null): string {
  if (input === null || output === null) return '—'
  return (input + output).toLocaleString()
}

function formatCost(value: number | null): string {
  if (value === null) return '—'
  return `$${value < 0.000001 ? value.toFixed(8) : value.toFixed(6)}`
}

function reductionLabel(value: number | null | undefined): string {
  if (value === null || value === undefined || !Number.isFinite(value)) return '—'
  return `${value >= 0 ? '−' : '+'}${Math.abs(value).toFixed(1)}%`
}

export function App() {
  const [prompt, setPrompt] = useState('')
  const [running, setRunning] = useState(false)
  const [error, setError] = useState<string | null>(null)
  const [standard, setStandard] = useState<SideState>(emptySide)
  const [dkcLlm, setDkcLlm] = useState<SideState>(emptySide)
  const [draco, setDraco] = useState<SideState>(emptySide)
  const [summary, setSummary] = useState<Summary | null>(null)
  const [activeStage, setActiveStage] = useState<number>(-1)
  const [guideOpen, setGuideOpen] = useState(false)
  const [ablationOpen, setAblationOpen] = useState(false)
  const [historyOpen, setHistoryOpen] = useState(false)
  const [experiments, setExperiments] = useState<ExperimentRecord[]>([])
  const [ablation, setAblation] = useState<AblationData | null>(null)
  const abortRef = useRef<AbortController | null>(null)
  const sessionRef = useRef(
    typeof crypto !== 'undefined' && 'randomUUID' in crypto
      ? crypto.randomUUID()
      : `draco-${Date.now()}-${Math.random().toString(36).slice(2)}`,
  )

  const fetchExperiments = async () => {
    try {
      const res = await fetch('/api/experiments?limit=15')
      if (res.ok) {
        const data = await res.json()
        setExperiments(Array.isArray(data?.experiments) ? data.experiments : [])
      }
    } catch {
      // ignore transient error
    }
  }

  const fetchAblation = async () => {
    try {
      const res = await fetch('/api/ablation')
      if (res.ok) {
        const data = await res.json()
        setAblation(data)
      }
    } catch {
      // ignore transient error
    }
  }

  useEffect(() => {
    fetchExperiments()
    fetchAblation()
  }, [])

  useEffect(() => {
    if (!running) return
    const timer = window.setInterval(() => {
      setActiveStage((prev) => (prev + 1) % PIPELINE_STAGES.length)
    }, 300)
    return () => window.clearInterval(timer)
  }, [running])

  const updateSide = (side: Side, updater: (previous: SideState) => SideState) => {
    if (side === 'standard') setStandard(updater)
    else if (side === 'base_paper') setDkcLlm(updater)
    else setDraco(updater)
  }

  const stopRequest = () => {
    abortRef.current?.abort()
  }

  const runComparison = async () => {
    const text = prompt.trim()
    if (!text || running) return

    abortRef.current?.abort()
    const controller = new AbortController()
    abortRef.current = controller
    setRunning(true)
    setActiveStage(0)
    setError(null)
    setSummary(null)
    setStandard(emptySide())
    setDkcLlm(emptySide())
    setDraco(emptySide())

    try {
      const response = await fetch('/api/compare', {
        method: 'POST',
        headers: {
          'Content-Type': 'application/json',
          Accept: 'text/event-stream',
        },
        body: JSON.stringify({ prompt: text, session_id: sessionRef.current }),
        signal: controller.signal,
      })

      if (!response.ok) {
        let detail = `Request failed (${response.status})`
        try {
          const payload = await response.json()
          if (typeof payload?.detail === 'string') detail = payload.detail
        } catch {
          // keep fallback
        }
        setError(detail)
        setRunning(false)
        setActiveStage(-1)
        return
      }

      if (!response.body) throw new Error('Streaming response unavailable')

      const reader = response.body.getReader()
      const decoder = new TextDecoder('utf-8')
      let buffer = ''

      while (true) {
        const { value, done } = await reader.read()
        buffer += decoder.decode(value, { stream: !done })
        if (done) buffer += decoder.decode()

        const parts = buffer.replace(/\r\n/g, '\n').split('\n\n')
        buffer = done ? '' : (parts.pop() ?? '')

        for (const part of parts) {
          if (!part.trim()) continue
          let eventName = ''
          const dataLines: string[] = []
          for (const line of part.split('\n')) {
            if (line.startsWith('event:')) eventName = line.slice(6).trim()
            if (line.startsWith('data:')) dataLines.push(line.slice(5).trimStart())
          }
          if (!dataLines.length) continue
          let payload: any
          try {
            payload = JSON.parse(dataLines.join('\n'))
          } catch {
            continue
          }

          const side: Side | null =
            payload?.side === 'standard' || payload?.side === 'base_paper' || payload?.side === 'optimized'
              ? payload.side
              : null

          if (eventName === 'first_token' && side) {
            updateSide(side, (prev) => ({
              ...prev,
              firstTokenMs:
                typeof payload?.time_to_first_token_ms === 'number'
                  ? payload.time_to_first_token_ms
                  : prev.firstTokenMs,
            }))
          } else if (eventName === 'delta' && side && typeof payload?.text === 'string') {
            updateSide(side, (prev) => ({ ...prev, text: prev.text + payload.text }))
          } else if (eventName === 'done' && side) {
            updateSide(side, (prev) => ({
              ...prev,
              metrics: payload?.metrics ?? prev.metrics,
              error: typeof payload?.error === 'string' ? payload.error : prev.error,
              done: true,
            }))
          } else if (eventName === 'summary') {
            setSummary({
              experiment_id: payload?.experiment_id,
              points: Array.isArray(payload?.points) ? payload.points : [],
              deltas: payload?.deltas ?? {
                time_percent: null,
                tokens_percent: null,
                cost_percent: null,
                calls_percent: null,
              },
            })
            setActiveStage(PIPELINE_STAGES.length)
            fetchExperiments()
          }
        }
        if (done) break
      }
    } catch (err: any) {
      if (err?.name !== 'AbortError') {
        setError(err?.message || 'Unable to complete the comparison.')
      }
    } finally {
      setRunning(false)
      abortRef.current = null
    }
  }

  const renderSide = (side: Side, state: SideState) => {
    const isDraco = side === 'optimized'
    const isDkc = side === 'base_paper'
    const kicker = isDraco
      ? 'Proposed Algorithm'
      : isDkc
        ? 'Base Paper · IEEE Access 2026'
        : 'Uncached Baseline'
    const heading = isDraco ? 'DRACO' : isDkc ? 'DKC-LLM' : 'STANDARD'
    const subtitle = isDraco
      ? 'GNN + Conformal + Guarded Reuse'
      : isDkc
        ? 'Cosine Cache (τ = 0.85) · TTL · Drift'
        : 'Direct Full Execution'
    const check = state.metrics?.content_check
    const isEmpty = !state.text && !state.error
    const route = state.metrics?.execution_plan?.route

    return (
      <article
        className={`panel ${isDraco ? 'panel--draco' : isDkc ? 'panel--dkc' : 'panel--std'} ${isEmpty ? 'panel--empty' : ''}`}
        aria-label={`${heading} response`}
      >
        <header className="panel__header">
          <div>
            <p className="panel__kicker">{kicker}</p>
            <h2>{heading}</h2>
            <p className="panel__subtitle">
              {subtitle}
              {state.metrics?.model ? ` · ${state.metrics.model}` : ''}
              {route ? ` · ${route}` : ''}
              {isDkc && typeof state.metrics?.dkc_similarity === 'number'
                ? ` · cos=${state.metrics.dkc_similarity.toFixed(2)}`
                : ''}
            </p>
          </div>
          <div className="status-pill" aria-live="polite">
            <span className={`status-dot ${running && !state.done ? 'status-dot--live' : ''}`} />
            {state.error ? 'Error' : state.done ? 'Done' : running ? 'Running' : 'Ready'}
          </div>
        </header>

        <div className="panel__body">
          {state.error ? (
            <p className="error-box">{state.error}</p>
          ) : state.text ? (
            <div className="prose">
              <ReactMarkdown remarkPlugins={[remarkGfm]}>{state.text}</ReactMarkdown>
            </div>
          ) : (
            <p className="empty-copy">{running ? 'Streaming response…' : 'Submit a prompt to compare live execution.'}</p>
          )}
        </div>

        <footer className="panel__footer">
          <dl className="metrics-grid">
            <div>
              <dt>TTFT</dt>
              <dd>{formatMs(state.firstTokenMs ?? state.metrics?.time_to_first_token_ms)}</dd>
            </div>
            <div>
              <dt>Total</dt>
              <dd>{state.metrics ? formatMs(state.metrics.total_ms) : '—'}</dd>
            </div>
            <div>
              <dt>Tokens</dt>
              <dd>{state.metrics ? formatTokens(state.metrics.input_tokens, state.metrics.output_tokens) : '—'}</dd>
            </div>
            <div>
              <dt>Cost (est.)</dt>
              <dd>{state.metrics ? formatCost(state.metrics.estimated_cost_usd) : '—'}</dd>
            </div>
            <div>
              <dt>Calls</dt>
              <dd>{state.metrics ? String(state.metrics.llm_calls) : '—'}</dd>
            </div>
          </dl>
          <div className="badge-row">
            {state.metrics?.cache_hit && <span className="pill pill--sage">Cache HIT</span>}
            {state.metrics?.stale_reuse && <span className="pill pill--rose">Stale Reuse (Unsafe)</span>}
            {state.metrics?.truncated && <span className="pill pill--sand">Truncated</span>}
            {check && (
              <span className={`pill pill--${check === 'pass' ? 'sage' : 'sand'}`}>
                Check: {check}
              </span>
            )}
            {isDraco && state.metrics && !state.metrics.stale_reuse && (
              <span className="pill pill--sage">0 stale reuse</span>
            )}
          </div>
        </footer>
      </article>
    )
  }

  const stdTok = standard.metrics ? formatTokens(standard.metrics.input_tokens, standard.metrics.output_tokens) : '—'
  const dkcTok = dkcLlm.metrics ? formatTokens(dkcLlm.metrics.input_tokens, dkcLlm.metrics.output_tokens) : '—'
  const dracoTok = draco.metrics ? formatTokens(draco.metrics.input_tokens, draco.metrics.output_tokens) : '—'

  return (
    <div className="shell">
      <header className="topbar">
        <div className="brand">
          <div className="brand__mark" aria-hidden="true">D</div>
          <div>
            <strong>DRACO Research Workbench</strong>
            <span>Runtime Cost & Latency Optimization in Multi-Agent LLM Systems</span>
          </div>
        </div>
        <nav className="topbar__nav" aria-label="Research panels">
          <button type="button" className="nav-btn" onClick={() => setGuideOpen((v) => !v)}>
            <BookOpen size={15} /> Methodology {guideOpen ? <ChevronUp size={14} /> : <ChevronDown size={14} />}
          </button>
          <button type="button" className="nav-btn" onClick={() => { setAblationOpen((v) => !v); if (!ablation) fetchAblation() }}>
            <BarChart3 size={15} /> Ablations {ablationOpen ? <ChevronUp size={14} /> : <ChevronDown size={14} />}
          </button>
          <button type="button" className="nav-btn" onClick={() => { setHistoryOpen((v) => !v); if (!historyOpen) fetchExperiments() }}>
            <History size={15} /> History ({experiments.length}) {historyOpen ? <ChevronUp size={14} /> : <ChevronDown size={14} />}
          </button>
        </nav>
      </header>

      <main className="page">
        <section className="intro-strip">
          <h1>Same-Model Fair Evaluation: <span>STANDARD</span> vs. <span>DKC-LLM</span> vs. <span>DRACO</span></h1>
          <p>
            All three algorithms run on the exact same free base model (<code>openai/gpt-oss-20b</code>) with live
            streaming telemetry, sub-millisecond cache timing, and transparent decision explanations.
          </p>
        </section>

        {guideOpen && (
          <section className="info-drawer" aria-label="Research methodology">
            <div className="info-grid">
              <div className="info-card info-card--std">
                <h3>STANDARD (Baseline)</h3>
                <p>Calls the LLM fresh on every prompt with zero caching, routing, or reuse. Measures exact raw provider latency, token usage, and list-price cost.</p>
              </div>
              <div className="info-card info-card--dkc">
                <h3>DKC-LLM (IEEE Access 2026)</h3>
                <p>Faithful adaptation of Khaliq &amp; Adebayo: L2-normalized vector cosine search (<code>τ = 0.85</code>), 24h TTL, drift checks, and LFU/LRU eviction. Fast on repeats, but lacks numeric/entity guards—so edits like <code>10 → 15 lakh</code> trigger unsafe stale reuse.</p>
              </div>
              <div className="info-card info-card--draco">
                <h3>DRACO (Proposed Algorithm)</h3>
                <p>Extends DKC-LLM with a deterministic sensitive-signature guard (numbers, units, dates, negations, entities), a 2-layer message-passing GNN (<code>FastDRACOGNN</code>), finite-sample Split Conformal Prediction (90%), and per-task selective recomputation.</p>
              </div>
            </div>
            <div className="external-links">
              <span>External Validation References:</span>
              <a href="https://artificialanalysis.ai" target="_blank" rel="noreferrer">Artificial Analysis <ExternalLink size={12} /></a>
              <a href="https://phoenix.arize.com" target="_blank" rel="noreferrer">Arize Phoenix (OTel) <ExternalLink size={12} /></a>
              <a href="https://mlcommons.org" target="_blank" rel="noreferrer">MLPerf Inference <ExternalLink size={12} /></a>
              <a href="https://console.groq.com/docs/models" target="_blank" rel="noreferrer">Groq Pricing &amp; Limits <ExternalLink size={12} /></a>
            </div>
          </section>
        )}

        <section className="composer-card">
          <div className="sample-row">
            <span>Quick scenarios:</span>
            {SAMPLE_PROMPTS.map((item) => (
              <button
                key={item.label}
                type="button"
                className="sample-chip"
                onClick={() => setPrompt(item.text)}
                disabled={running}
              >
                {item.label}
              </button>
            ))}
          </div>
          <div className="composer">
            <textarea
              id="prompt-input"
              value={prompt}
              onChange={(event) => setPrompt(event.target.value)}
              onKeyDown={(event) => {
                if ((event.ctrlKey || event.metaKey) && event.key === 'Enter') runComparison()
              }}
              placeholder="Enter a prompt or modify a previous requirement (Ctrl+Enter to run)…"
              disabled={running}
            />
            {running ? (
              <button type="button" className="btn btn--stop" onClick={stopRequest}>
                <Square size={15} /> Stop
              </button>
            ) : (
              <button type="button" className="btn btn--primary" onClick={runComparison} disabled={!prompt.trim()}>
                <Send size={15} /> Compare All 3
              </button>
            )}
          </div>
        </section>

        <section className="pipeline" aria-label="DRACO execution pipeline">
          <span className="pipeline__label">DRACO Pipeline</span>
          {PIPELINE_STAGES.map((stage, idx) => {
            const done = activeStage >= PIPELINE_STAGES.length || (activeStage > idx && running)
            const active = running && activeStage === idx
            return (
              <React.Fragment key={stage}>
                <span className={`stage ${done ? 'stage--done' : ''} ${active ? 'stage--active' : ''}`}>
                  {stage}
                </span>
                {idx < PIPELINE_STAGES.length - 1 && <span className="stage-sep">→</span>}
              </React.Fragment>
            )
          })}
        </section>

        {error && <p className="page-error" role="alert">{error}</p>}

        <section className="panels-grid" aria-label="Three-way live outputs">
          {renderSide('standard', standard)}
          {renderSide('base_paper', dkcLlm)}
          {renderSide('optimized', draco)}
        </section>

        <section className="section-card">
          <div className="section-head">
            <h2>Fair Performance Comparison</h2>
            <span>Estimated list price · real provider tokens &amp; wall-clock latency</span>
          </div>
          <div className="table-wrap">
            <table className="data-table">
              <thead>
                <tr>
                  <th>Metric</th>
                  <th>STANDARD</th>
                  <th>DKC-LLM</th>
                  <th>DRACO (Ours)</th>
                  <th>vs. Standard</th>
                  <th>vs. DKC-LLM</th>
                </tr>
              </thead>
              <tbody>
                <tr>
                  <td>Total Latency</td>
                  <td>{formatMs(standard.metrics?.total_ms)}</td>
                  <td>{formatMs(dkcLlm.metrics?.total_ms)}</td>
                  <td>{formatMs(draco.metrics?.total_ms)}</td>
                  <td>{reductionLabel(summary?.deltas.time_percent)}</td>
                  <td>{reductionLabel(summary?.deltas.vs_carc_time_percent)}</td>
                </tr>
                <tr>
                  <td>Total Tokens</td>
                  <td>{stdTok}</td>
                  <td>{dkcTok}</td>
                  <td>{dracoTok}</td>
                  <td>{reductionLabel(summary?.deltas.tokens_percent)}</td>
                  <td>{reductionLabel(summary?.deltas.vs_carc_tokens_percent)}</td>
                </tr>
                <tr>
                  <td>Estimated Cost</td>
                  <td>{standard.metrics ? formatCost(standard.metrics.estimated_cost_usd) : '—'}</td>
                  <td>{dkcLlm.metrics ? formatCost(dkcLlm.metrics.estimated_cost_usd) : '—'}</td>
                  <td>{draco.metrics ? formatCost(draco.metrics.estimated_cost_usd) : '—'}</td>
                  <td>{reductionLabel(summary?.deltas.cost_percent)}</td>
                  <td>{reductionLabel(summary?.deltas.vs_carc_cost_percent)}</td>
                </tr>
                <tr>
                  <td>LLM Calls</td>
                  <td>{standard.metrics ? standard.metrics.llm_calls : '—'}</td>
                  <td>{dkcLlm.metrics ? dkcLlm.metrics.llm_calls : '—'}</td>
                  <td>{draco.metrics ? draco.metrics.llm_calls : '—'}</td>
                  <td>{reductionLabel(summary?.deltas.calls_percent)}</td>
                  <td>{reductionLabel(summary?.deltas.vs_carc_calls_percent)}</td>
                </tr>
                <tr>
                  <td>Cache Safety</td>
                  <td>{standard.metrics ? 'No cache' : '—'}</td>
                  <td>{dkcLlm.metrics ? (dkcLlm.metrics.stale_reuse ? 'HIT · STALE!' : dkcLlm.metrics.cache_hit ? 'HIT · Safe' : 'Miss') : '—'}</td>
                  <td>{draco.metrics ? (draco.metrics.cache_hit ? 'HIT · Safe' : 'Guarded (0 stale)') : '—'}</td>
                  <td>—</td>
                  <td>—</td>
                </tr>
              </tbody>
            </table>
          </div>
        </section>

        <section className="section-card">
          <div className="section-head">
            <h2>Execution Decisions &amp; Latency Explanation {summary?.experiment_id ? `· ${summary.experiment_id}` : ''}</h2>
            <span>Why each algorithm hit, missed, or took its measured time</span>
          </div>
          {summary && summary.points.length > 0 ? (
            <ul className="decision-list">
              {summary.points.map((point, index) => (
                <li key={index}>{point}</li>
              ))}
            </ul>
          ) : (
            <p className="empty-copy">
              Run any prompt above to see exact provider vs. rate-limit wait breakdowns, DKC-LLM cosine similarity,
              DRACO sensitive-guard field diffs, and GNN + Conformal 90% intervals.
            </p>
          )}
        </section>

        {ablationOpen && ablation?.threshold_sweep && (
          <section className="section-card">
            <div className="section-head">
              <h2>Offline Ablation Evidence</h2>
              <span>DKC-LLM threshold sweep vs. DRACO guard &amp; GNN accuracy on unseen DAGs</span>
            </div>
            <div className="table-wrap">
              <table className="data-table">
                <thead>
                  <tr>
                    <th>Method</th>
                    <th>Hit Rate</th>
                    <th>False Stale Reuse</th>
                    <th>False Reuse Rate</th>
                    <th>Safe Recall</th>
                  </tr>
                </thead>
                <tbody>
                  {ablation.threshold_sweep.map((row) => (
                    <tr key={row.method}>
                      <td>{row.method}</td>
                      <td>{(row.hit_rate * 100).toFixed(1)}%</td>
                      <td>{row.false_reuse_count}</td>
                      <td>{(row.false_reuse_rate * 100).toFixed(1)}%</td>
                      <td>{(row.safe_recall * 100).toFixed(1)}%</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
            {ablation.gnn_ablation && (
              <p className="ablation-note">
                <strong>GNN vs. Non-GNN Mean Baseline ({ablation.gnn_ablation.test_unseen_dags} unseen DAGs):</strong>{' '}
                <code>FastDRACOGNN</code> MAE = <strong>{ablation.gnn_ablation.gnn_mae_ms} ms</strong> vs. Mean baseline{' '}
                <strong>{ablation.gnn_ablation.non_gnn_mean_mae_ms} ms</strong> (<strong>{ablation.gnn_ablation.mae_improvement_pct}% lower error</strong>).
                {ablation.conformal_ablation && (
                  <>
                    {' '}<strong>Conformal (synthetic n={ablation.conformal_ablation.calibration_n}):</strong>{' '}
                    {(ablation.conformal_ablation.empirical_coverage * 100).toFixed(1)}% empirical coverage vs.{' '}
                    {(ablation.conformal_ablation.target_coverage * 100).toFixed(0)}% target.
                  </>
                )}
              </p>
            )}
          </section>
        )}

        {historyOpen && (
          <section className="section-card">
            <div className="section-head">
              <h2>Experiment History (SQLite Persisted)</h2>
              <span>Reproducible log of recent 3-way evaluations</span>
            </div>
            <div className="table-wrap">
              <table className="data-table">
                <thead>
                  <tr>
                    <th>ID</th>
                    <th>Workload</th>
                    <th>Prompt</th>
                    <th>STANDARD</th>
                    <th>DKC-LLM</th>
                    <th>DRACO</th>
                  </tr>
                </thead>
                <tbody>
                  {experiments.map((exp) => (
                    <tr key={exp.experiment_id}>
                      <td>{exp.experiment_id}</td>
                      <td>{exp.workload_type}</td>
                      <td className="clip-cell">{exp.prompt_preview}</td>
                      <td>{formatMs(exp.standard.total_ms)}</td>
                      <td>{formatMs(exp.dkc_llm.total_ms)}{exp.dkc_llm.stale_reuse ? ' (STALE)' : ''}</td>
                      <td>{formatMs(exp.draco.total_ms)}</td>
                    </tr>
                  ))}
                  {experiments.length === 0 && (
                    <tr><td colSpan={6} style={{ textAlign: 'center' }}>No experiments logged yet.</td></tr>
                  )}
                </tbody>
              </table>
            </div>
          </section>
        )}
      </main>
    </div>
  )
}

export default App
