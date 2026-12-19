import React, { useEffect, useRef, useState } from 'react'
import ReactMarkdown from 'react-markdown'
import remarkGfm from 'remark-gfm'
import { Send, Square, History, ChevronDown, ChevronUp } from 'lucide-react'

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
  draco_beat_standard: boolean
  draco_beat_dkc: boolean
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
  const [historyOpen, setHistoryOpen] = useState(false)
  const [experiments, setExperiments] = useState<ExperimentRecord[]>([])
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
      // Ignore transient fetch errors.
    }
  }

  useEffect(() => {
    fetchExperiments()
  }, [])

  useEffect(() => {
    if (!running) return
    const timer = window.setInterval(() => {
      setActiveStage((prev) => (prev + 1) % PIPELINE_STAGES.length)
    }, 320)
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
          // Keep safe fallback.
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
          const dataText = dataLines.join('\n')
          let payload: any
          try {
            payload = JSON.parse(dataText)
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
              firstTokenMs: typeof payload?.time_to_first_token_ms === 'number' ? payload.time_to_first_token_ms : prev.firstTokenMs,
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
    const label = isDraco ? 'OUR ALGORITHM' : isDkc ? 'BASE PAPER · IEEE ACCESS 2026' : 'DIRECT BASELINE'
    const heading = isDraco ? 'DRACO' : isDkc ? 'DKC-LLM' : 'STANDARD'
    const check = state.metrics?.content_check
    const isEmpty = !state.text && !state.error
    const route = state.metrics?.execution_plan?.route

    return (
      <article
        className={`answer-panel ${isDraco ? 'answer-panel--optimized' : isDkc ? 'answer-panel--carc' : ''} ${isEmpty ? 'answer-panel--empty' : ''}`}
        aria-label={`${heading} response`}
      >
        <header className="answer-panel__header">
          <div>
            <p className="answer-panel__label">{label}</p>
            <h2>{heading}</h2>
            {state.metrics?.model && (
              <p className="model-label">
                {state.metrics.model}{route ? ` · ${route}` : ''}
                {isDkc && typeof state.metrics.dkc_similarity === 'number'
                  ? ` · cos=${state.metrics.dkc_similarity.toFixed(2)}`
                  : ''}
              </p>
            )}
          </div>
          <div className="progress-state" aria-live="polite">
            <span className={`progress-dot ${running && !state.done ? 'progress-dot--active' : ''}`} />
            {state.error ? 'Failed' : state.done ? 'Complete' : running ? 'Streaming' : state.text ? 'Complete' : 'Waiting'}
          </div>
        </header>

        <div className="answer-panel__body">
          {state.error ? (
            <p className="inline-error">{state.error}</p>
          ) : state.text ? (
            <div className="draco-prose">
              <ReactMarkdown remarkPlugins={[remarkGfm]}>{state.text}</ReactMarkdown>
            </div>
          ) : (
            <p className="answer-empty">{running ? 'Waiting for the response…' : 'No response yet.'}</p>
          )}
        </div>

        <footer className="answer-panel__footer">
          <dl className="metrics-row">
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
              <dt>Cost</dt>
              <dd>{state.metrics ? formatCost(state.metrics.estimated_cost_usd) : '—'}</dd>
            </div>
            <div>
              <dt>Calls</dt>
              <dd>{state.metrics ? String(state.metrics.llm_calls) : '—'}</dd>
            </div>
          </dl>
          <div className="badge-row">
            {state.metrics?.cache_hit && (
              <span className="content-badge content-badge--pass">Cache HIT</span>
            )}
            {state.metrics?.stale_reuse && (
              <span className="content-badge content-badge--stale">STALE REUSE (UNSAFE)</span>
            )}
            {state.metrics?.truncated && (
              <span className="content-badge content-badge--partial">Output truncated</span>
            )}
            {check && (
              <span className={`content-badge content-badge--${check}`}>
                {check === 'pass' ? 'Check: pass' : check === 'partial' ? 'Check: partial' : 'Check: n/a'}
              </span>
            )}
            {isDraco && state.metrics && !state.metrics.stale_reuse && (
              <span className="content-badge content-badge--pass">0 stale reuse</span>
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
    <div className="app-shell">
      <header className="topbar">
        <div className="brand">
          <div className="brand-mark" aria-hidden="true">D</div>
          <div>
            <strong>DRACO</strong>
            <span>Three-Way Fair Benchmark · STANDARD | DKC-LLM | DRACO (GNN + Conformal)</span>
          </div>
        </div>
        <button
          type="button"
          className="history-toggle"
          onClick={() => {
            setHistoryOpen((prev) => !prev)
            if (!historyOpen) fetchExperiments()
          }}
        >
          <History size={15} /> Experiments ({experiments.length}) {historyOpen ? <ChevronUp size={15} /> : <ChevronDown size={15} />}
        </button>
      </header>

      <main className="workspace">
        <section className="prompt-section">
          <label htmlFor="prompt-input">Prompt (Same base model: openai/gpt-oss-20b across STANDARD, DKC-LLM, and DRACO)</label>
          <div className="prompt-box">
            <textarea
              id="prompt-input"
              value={prompt}
              onChange={(event) => setPrompt(event.target.value)}
              onKeyDown={(event) => {
                if ((event.ctrlKey || event.metaKey) && event.key === 'Enter') {
                  runComparison()
                }
              }}
              placeholder="Enter a prompt or follow-up edit (e.g., Change Rs 10 lakh to Rs 15 lakh)..."
              disabled={running}
            />
            {running ? (
              <button type="button" className="run-button run-button--stop" onClick={stopRequest}>
                <Square size={15} /> Stop
              </button>
            ) : (
              <button type="button" className="run-button" onClick={runComparison} disabled={!prompt.trim()}>
                <Send size={15} /> Run
              </button>
            )}
          </div>
        </section>

        <section className="pipeline-strip" aria-label="DRACO execution pipeline">
          {PIPELINE_STAGES.map((stage, idx) => {
            const done = activeStage >= PIPELINE_STAGES.length || (activeStage > idx && running)
            const active = running && activeStage === idx
            return (
              <React.Fragment key={stage}>
                <span className={`pipeline-node ${done ? 'pipeline-node--done' : ''} ${active ? 'pipeline-node--active' : ''}`}>
                  {stage}
                </span>
                {idx < PIPELINE_STAGES.length - 1 && <span className="pipeline-arrow">→</span>}
              </React.Fragment>
            )
          })}
        </section>

        {error && <p className="page-error" role="alert">{error}</p>}

        <section className="answers-grid answers-grid--three" aria-label="Three-way comparison responses">
          {renderSide('standard', standard)}
          {renderSide('base_paper', dkcLlm)}
          {renderSide('optimized', draco)}
        </section>

        <section className="comparison-section">
          <h2>Performance Comparison (Same-Model Fair Evaluation)</h2>
          <div className="comparison-table-wrap">
            <table className="comparison-table">
              <thead>
                <tr>
                  <th>Metric</th>
                  <th>STANDARD</th>
                  <th>DKC-LLM</th>
                  <th>DRACO</th>
                  <th>vs. Standard</th>
                  <th>vs. DKC-LLM</th>
                </tr>
              </thead>
              <tbody>
                <tr>
                  <td>Time</td>
                  <td>{formatMs(standard.metrics?.total_ms)}</td>
                  <td>{formatMs(dkcLlm.metrics?.total_ms)}</td>
                  <td>{formatMs(draco.metrics?.total_ms)}</td>
                  <td>{reductionLabel(summary?.deltas.time_percent)}</td>
                  <td>{reductionLabel(summary?.deltas.vs_carc_time_percent)}</td>
                </tr>
                <tr>
                  <td>Tokens</td>
                  <td>{stdTok}</td>
                  <td>{dkcTok}</td>
                  <td>{dracoTok}</td>
                  <td>{reductionLabel(summary?.deltas.tokens_percent)}</td>
                  <td>{reductionLabel(summary?.deltas.vs_carc_tokens_percent)}</td>
                </tr>
                <tr>
                  <td>Cost</td>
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
                  <td>Cache / Stale Reuse</td>
                  <td>{standard.metrics ? 'None' : '—'}</td>
                  <td>{dkcLlm.metrics ? (dkcLlm.metrics.stale_reuse ? 'HIT · STALE!' : dkcLlm.metrics.cache_hit ? 'HIT · Safe' : 'Miss') : '—'}</td>
                  <td>{draco.metrics ? (draco.metrics.cache_hit ? 'HIT · Guarded' : 'Guarded (0 stale)') : '—'}</td>
                  <td>—</td>
                  <td>—</td>
                </tr>
              </tbody>
            </table>
          </div>
        </section>

        <section className="reduction-section">
          <h2>Execution Decisions & Uncertainty Telemetry {summary?.experiment_id ? `(${summary.experiment_id})` : ''}</h2>
          {summary && summary.points.length > 0 ? (
            <ul>
              {summary.points.map((point, index) => (
                <li key={index}>{point}</li>
              ))}
            </ul>
          ) : (
            <p className="reduction-empty">Run a prompt to inspect DKC-LLM cosine similarity, GNN predictions, Conformal 90% intervals, and guarded reuse decisions.</p>
          )}
        </section>

        {historyOpen && (
          <section className="comparison-section">
            <h2>Experiment History (SQLite Persisted)</h2>
            <div className="comparison-table-wrap">
              <table className="comparison-table">
                <thead>
                  <tr>
                    <th>ID</th>
                    <th>Workload</th>
                    <th>Prompt</th>
                    <th>Standard</th>
                    <th>DKC-LLM</th>
                    <th>DRACO</th>
                  </tr>
                </thead>
                <tbody>
                  {experiments.map((exp) => (
                    <tr key={exp.experiment_id}>
                      <td>{exp.experiment_id}</td>
                      <td>{exp.workload_type}</td>
                      <td style={{ maxWidth: 320, overflow: 'hidden', textOverflow: 'ellipsis' }}>{exp.prompt_preview}</td>
                      <td>{formatMs(exp.standard.total_ms)}</td>
                      <td>{formatMs(exp.dkc_llm.total_ms)}{exp.dkc_llm.stale_reuse ? ' (STALE)' : ''}</td>
                      <td>{formatMs(exp.draco.total_ms)}</td>
                    </tr>
                  ))}
                  {experiments.length === 0 && (
                    <tr><td colSpan={6} style={{ textAlign: 'center' }}>No logged experiments yet.</td></tr>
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
