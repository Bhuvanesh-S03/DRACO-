import React, { useRef, useState } from 'react'
import ReactMarkdown from 'react-markdown'
import remarkGfm from 'remark-gfm'
import { Send, Square } from 'lucide-react'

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
  stale_reuse?: boolean
  execution_plan?: {
    route?: string
    reason?: string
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

const emptySide = (): SideState => ({
  text: '',
  firstTokenMs: null,
  metrics: null,
  error: null,
  done: false,
})

function formatMs(value: number | null | undefined): string {
  if (value === null || value === undefined) return '—'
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
  const [basePaper, setBasePaper] = useState<SideState>(emptySide)
  const [optimized, setOptimized] = useState<SideState>(emptySide)
  const [summary, setSummary] = useState<Summary | null>(null)
  const abortRef = useRef<AbortController | null>(null)
  const sessionRef = useRef(
    typeof crypto !== 'undefined' && 'randomUUID' in crypto
      ? crypto.randomUUID()
      : `draco-${Date.now()}-${Math.random().toString(36).slice(2)}`,
  )

  const updateSide = (side: Side, updater: (previous: SideState) => SideState) => {
    if (side === 'standard') setStandard(updater)
    else if (side === 'base_paper') setBasePaper(updater)
    else setOptimized(updater)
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
    setError(null)
    setSummary(null)
    setStandard(emptySide())
    setBasePaper(emptySide())
    setOptimized(emptySide())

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
              points: Array.isArray(payload?.points) ? payload.points : [],
              deltas: payload?.deltas ?? {
                time_percent: null,
                tokens_percent: null,
                cost_percent: null,
                calls_percent: null,
              },
            })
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
    const isOptimized = side === 'optimized'
    const isBasePaper = side === 'base_paper'
    const label = isOptimized ? 'OUR ALGORITHM' : isBasePaper ? 'BASE PAPER · IEEE ACCESS 2026' : 'DIRECT BASELINE'
    const heading = isOptimized ? 'DRACO (Ours)' : isBasePaper ? 'CARC Cascade' : 'Standard LLM'
    const check = state.metrics?.content_check
    const isEmpty = !state.text && !state.error
    const route = state.metrics?.execution_plan?.route

    return (
      <article
        className={`answer-panel ${isOptimized ? 'answer-panel--optimized' : isBasePaper ? 'answer-panel--carc' : ''} ${isEmpty ? 'answer-panel--empty' : ''}`}
        aria-label={`${heading} response`}
      >
        <header className="answer-panel__header">
          <div>
            <p className="answer-panel__label">{label}</p>
            <h2>{heading}</h2>
            {state.metrics?.model && <p className="model-label">{state.metrics.model}{route ? ` · ${route}` : ''}</p>}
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
            {state.metrics?.stale_reuse && (
              <span className="content-badge content-badge--stale">STALE REUSE RISK</span>
            )}
            {state.metrics?.truncated && (
              <span className="content-badge content-badge--partial">Output truncated</span>
            )}
            {check && (
              <span className={`content-badge content-badge--${check}`}>
                {check === 'pass' ? 'Check: pass' : check === 'partial' ? 'Check: partial' : 'Check: n/a'}
              </span>
            )}
            {isOptimized && state.metrics && !state.metrics.stale_reuse && (
              <span className="content-badge content-badge--pass">0 stale reuse</span>
            )}
          </div>
        </footer>
      </article>
    )
  }

  const stdTok = standard.metrics ? formatTokens(standard.metrics.input_tokens, standard.metrics.output_tokens) : '—'
  const baseTok = basePaper.metrics ? formatTokens(basePaper.metrics.input_tokens, basePaper.metrics.output_tokens) : '—'
  const optTok = optimized.metrics ? formatTokens(optimized.metrics.input_tokens, optimized.metrics.output_tokens) : '—'

  return (
    <div className="app-shell">
      <header className="topbar">
        <div className="brand">
          <div className="brand-mark" aria-hidden="true">D</div>
          <div>
            <strong>DRACO</strong>
            <span>Fair 3-Way Comparison · Standard vs. CARC (Base Paper) vs. DRACO (GNN + Conformal)</span>
          </div>
        </div>
      </header>

      <main className="workspace">
        <section className="prompt-section">
          <label htmlFor="prompt-input">Prompt (Same base model: openai/gpt-oss-20b across all 3 algorithms)</label>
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
              placeholder="Enter a prompt or follow-up edit (e.g., Change only Redis to Memcached)..."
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

        {error && <p className="page-error" role="alert">{error}</p>}

        <section className="answers-grid answers-grid--three" aria-label="Algorithm comparison responses">
          {renderSide('standard', standard)}
          {renderSide('base_paper', basePaper)}
          {renderSide('optimized', optimized)}
        </section>

        <section className="comparison-section">
          <h2>Comparison (Same-Model Fair Evaluation)</h2>
          <div className="comparison-table-wrap">
            <table className="comparison-table">
              <thead>
                <tr>
                  <th>Metric</th>
                  <th>Standard LLM</th>
                  <th>Base Paper (CARC)</th>
                  <th>DRACO (Ours)</th>
                  <th>vs. Standard</th>
                  <th>vs. CARC</th>
                </tr>
              </thead>
              <tbody>
                <tr>
                  <td>Time</td>
                  <td>{formatMs(standard.metrics?.total_ms)}</td>
                  <td>{formatMs(basePaper.metrics?.total_ms)}</td>
                  <td>{formatMs(optimized.metrics?.total_ms)}</td>
                  <td>{reductionLabel(summary?.deltas.time_percent)}</td>
                  <td>{reductionLabel(summary?.deltas.vs_carc_time_percent)}</td>
                </tr>
                <tr>
                  <td>Tokens</td>
                  <td>{stdTok}</td>
                  <td>{baseTok}</td>
                  <td>{optTok}</td>
                  <td>{reductionLabel(summary?.deltas.tokens_percent)}</td>
                  <td>{reductionLabel(summary?.deltas.vs_carc_tokens_percent)}</td>
                </tr>
                <tr>
                  <td>Cost</td>
                  <td>{standard.metrics ? formatCost(standard.metrics.estimated_cost_usd) : '—'}</td>
                  <td>{basePaper.metrics ? formatCost(basePaper.metrics.estimated_cost_usd) : '—'}</td>
                  <td>{optimized.metrics ? formatCost(optimized.metrics.estimated_cost_usd) : '—'}</td>
                  <td>{reductionLabel(summary?.deltas.cost_percent)}</td>
                  <td>{reductionLabel(summary?.deltas.vs_carc_cost_percent)}</td>
                </tr>
                <tr>
                  <td>LLM Calls</td>
                  <td>{standard.metrics ? standard.metrics.llm_calls : '—'}</td>
                  <td>{basePaper.metrics ? basePaper.metrics.llm_calls : '—'}</td>
                  <td>{optimized.metrics ? optimized.metrics.llm_calls : '—'}</td>
                  <td>{reductionLabel(summary?.deltas.calls_percent)}</td>
                  <td>{reductionLabel(summary?.deltas.vs_carc_calls_percent)}</td>
                </tr>
                <tr>
                  <td>Stale Reuse</td>
                  <td>{standard.metrics ? 'No' : '—'}</td>
                  <td>{basePaper.metrics ? (basePaper.metrics.stale_reuse ? 'YES (Unsafe)' : 'No') : '—'}</td>
                  <td>{optimized.metrics ? (optimized.metrics.stale_reuse ? 'YES' : 'No (Guarded)') : '—'}</td>
                  <td>—</td>
                  <td>—</td>
                </tr>
              </tbody>
            </table>
          </div>
        </section>

        <section className="reduction-section">
          <h2>How it was optimized</h2>
          {summary && summary.points.length > 0 ? (
            <ul>
              {summary.points.map((point, index) => (
                <li key={index}>{point}</li>
              ))}
            </ul>
          ) : (
            <p className="reduction-empty">Run a prompt to inspect GNN + Conformal routing, CARC cascade behavior, and guarded reuse decisions.</p>
          )}
        </section>
      </main>
    </div>
  )
}

export default App
