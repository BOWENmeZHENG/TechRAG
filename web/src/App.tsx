import { useEffect, useRef, useState, type FormEvent } from 'react'
import Markdown, { type Components } from 'react-markdown'
import {
  ApiError,
  ask,
  getDataset,
  getDatasets,
  search,
  type AskResponse,
  type Document,
  type Mode,
  type Source,
} from './api.ts'

type Status =
  | { state: 'loading' }
  | { state: 'ready'; chunks: number }
  | { state: 'down'; message: string }

type Action = 'ask' | 'search'

type Outcome =
  | { state: 'idle' }
  | { state: 'loading'; action: Action }
  | { state: 'error'; message: string }
  | { state: 'answered'; reply: AskResponse }
  | { state: 'searched'; results: Source[] }

const MODES: { value: Mode; label: string; short: string }[] = [
  { value: 'dense', label: 'Dense (embeddings)', short: 'Dense' },
  { value: 'bm25', label: 'BM25 (keywords)', short: 'BM25' },
  { value: 'hybrid', label: 'Hybrid', short: 'Hybrid' },
]

/** The shortcut in the question box that asks; Cmd or Ctrl both work, so show the local one. */
const SUBMIT_KEYS = /Mac|iPhone|iPad/.test(navigator.userAgent) ? '⌘↵' : 'Ctrl+↵'

// The three benchmark subsets share one question set, so they share these examples.
const BENCHMARK_EXAMPLES = [
  'When is the 48-hour throughput and latency benchmark on the dedicated pool due to be completed?',
  'What are the default size limits for file uploads and total request size for the new multipart upload support on the OpenAI-compatible API endpoints?',
  'What is the procedure for an emergency rollback of a Serving Runtime release (Hosted and Dedicated)?',
  "What policy dimensions can Redwood's smart routing use to route requests?",
]

/** Questions offered as one-click examples, by dataset. */
const EXAMPLES: Record<string, string[]> = {
  quicktest: [
    'What is our parental leave policy?',
    'How many vacation days do I get?',
    'How do I roll back a bad release?',
    'How fast must we respond to a SEV1?',
    'My laptop was stolen, what should I do?',
  ],
  dev_1000: BENCHMARK_EXAMPLES,
  dev_2000: BENCHMARK_EXAMPLES,
  dev_4000: BENCHMARK_EXAMPLES,
}

/** Why the agent was made to answer, by the response's `stop`. */
const STOP_NOTES: Record<Exclude<AskResponse['stop'], 'answered'>, string> = {
  max_steps: 'it used up its step budget',
  context: 'the conversation grew too long',
  empty: 'the model sent an empty reply',
}

/** Links in a model's answer open in a new tab, without handing it the opener. */
const MARKDOWN_COMPONENTS: Components = {
  a: ({ href, title, children }) => (
    <a href={href} title={title} target="_blank" rel="noopener noreferrer">
      {children}
    </a>
  ),
}

type Theme = 'light' | 'dark'

/** The saved theme (set on <html> by index.html), else the system's. */
function currentTheme(): Theme {
  const saved = document.documentElement.dataset.theme
  if (saved === 'light' || saved === 'dark') return saved
  return window.matchMedia('(prefers-color-scheme: dark)').matches ? 'dark' : 'light'
}

function ThemeToggle() {
  const [theme, setTheme] = useState<Theme>(currentTheme)
  const next: Theme = theme === 'dark' ? 'light' : 'dark'

  function toggle() {
    document.documentElement.dataset.theme = next
    try {
      localStorage.setItem('theme', next)
    } catch {
      // Storage can be blocked; the choice still holds until the page reloads.
    }
    setTheme(next)
  }

  return (
    <button
      type="button"
      className="secondary theme-toggle"
      onClick={toggle}
      aria-label={`Switch to ${next} theme`}
      title={`Switch to ${next} theme`}
    >
      <svg
        viewBox="0 0 24 24"
        width="18"
        height="18"
        fill="none"
        stroke="currentColor"
        strokeWidth="2"
        strokeLinecap="round"
        strokeLinejoin="round"
        aria-hidden="true"
      >
        {theme === 'dark' ? (
          <>
            <circle cx="12" cy="12" r="4" />
            <path d="M12 2v2M12 20v2M4.9 4.9l1.4 1.4M17.7 17.7l1.4 1.4M2 12h2M20 12h2M4.9 19.1l1.4-1.4M17.7 6.3l1.4-1.4" />
          </>
        ) : (
          <path d="M21 12.8A9 9 0 1 1 11.2 3a7 7 0 0 0 9.8 9.8z" />
        )}
      </svg>
    </button>
  )
}

function formatElapsed(seconds: number): string {
  if (seconds < 60) return `${seconds}s`
  return `${Math.floor(seconds / 60)}m ${String(seconds % 60).padStart(2, '0')}s`
}

/** Shown while a request runs; mounts when it starts, so the clock starts at zero. */
function Pending({ action, onCancel }: { action: Action; onCancel: () => void }) {
  const [seconds, setSeconds] = useState(0)

  useEffect(() => {
    const timer = setInterval(() => setSeconds((s) => s + 1), 1000)
    return () => clearInterval(timer)
  }, [])

  return (
    <div className="pending">
      <div className="pending-head">
        <span className="spinner" aria-hidden="true" />
        <span>
          {action === 'ask' ? 'Researching… this can take a while.' : 'Searching…'}
        </span>
        {/* Hidden from screen readers so the live region isn't re-announced every second. */}
        <span className="elapsed" aria-hidden="true">
          {formatElapsed(seconds)}
        </span>
        <button type="button" className="secondary cancel" onClick={onCancel}>
          Cancel
        </button>
      </div>
      <div className="skeleton" aria-hidden="true">
        <span />
        <span />
        <span />
      </div>
    </div>
  )
}

function plural(n: number, noun: string): string {
  return `${n} ${noun}${n === 1 ? '' : 's'}`
}

/** Copies `text` to the clipboard; `label` says what, for screen readers. */
function CopyButton({ text, label }: { text: string; label: string }) {
  const [state, setState] = useState<'idle' | 'copied' | 'failed'>('idle')
  const timer = useRef<ReturnType<typeof setTimeout> | undefined>(undefined)

  useEffect(() => () => clearTimeout(timer.current), [])

  async function copy() {
    try {
      await navigator.clipboard.writeText(text)
      setState('copied')
    } catch {
      // Unavailable outside a secure context, or if the browser denies it.
      setState('failed')
    }
    clearTimeout(timer.current)
    timer.current = setTimeout(() => setState('idle'), 1500)
  }

  return (
    <>
      <button type="button" className="secondary copy" aria-label={`Copy ${label}`} onClick={() => void copy()}>
        {state === 'copied' ? 'Copied' : state === 'failed' ? 'Copy failed' : 'Copy'}
      </button>
      <span className="visually-hidden" role="status">
        {state === 'copied' ? 'Copied to clipboard' : ''}
      </span>
    </>
  )
}

function Answer({ reply }: { reply: AskResponse }) {
  return (
    <>
      <div className="section-head">
        <h2>Answer</h2>
        {reply.answer && <CopyButton text={reply.answer} label="answer" />}
      </div>
      <p className="meta">
        Researched in {plural(reply.steps, 'step')} · {plural(reply.sources.length, 'document')} seen
      </p>
      {reply.stop !== 'answered' && (
        <p className="note">
          The agent had to answer before it was done: {STOP_NOTES[reply.stop]}.
        </p>
      )}
      {reply.answer ? (
        <div className="answer">
          <Markdown components={MARKDOWN_COMPONENTS}>{reply.answer}</Markdown>
        </div>
      ) : (
        <p className="empty">(the model gave no answer)</p>
      )}
      <h2>Documents seen</h2>
      <DocumentList documents={reply.sources} />
    </>
  )
}

function DocumentList({ documents }: { documents: Document[] }) {
  if (documents.length === 0) return <p className="empty">No documents seen.</p>
  return (
    <ol className="sources">
      {documents.map((d) => (
        <li key={d.doc_id}>
          <div className="source-head">
            <span className="source-path">{d.doc_id}</span>
            <span>{d.source_type}</span>
          </div>
          {d.title && <p className="source-text">{d.title}</p>}
        </li>
      ))}
    </ol>
  )
}

function SourceList({ sources }: { sources: Source[] }) {
  if (sources.length === 0) return <p className="empty">No matching passages.</p>
  return (
    <ol className="sources">
      {sources.map((s, i) => (
        <li key={i}>
          <div className="source-head">
            <span className="source-path">{s.source}</span>
            <span className="source-score">{s.score.toFixed(3)}</span>
            <CopyButton text={s.text} label="passage" />
          </div>
          <p className="source-text">{s.text}</p>
        </li>
      ))}
    </ol>
  )
}

function App() {
  const [status, setStatus] = useState<Status>({ state: 'loading' })
  const [datasets, setDatasets] = useState<string[]>([])
  // Undefined until the server has listed its datasets.
  const [dataset, setDataset] = useState<string>()
  const [query, setQuery] = useState('')
  const [mode, setMode] = useState<Mode>('hybrid')
  const [k, setK] = useState(5)
  const [outcome, setOutcome] = useState<Outcome>({ state: 'idle' })
  const inflight = useRef<AbortController | null>(null)
  const queryBox = useRef<HTMLTextAreaElement>(null)
  const examplesMenu = useRef<HTMLDetailsElement>(null)

  useEffect(() => {
    const controller = new AbortController()
    getDatasets(controller.signal)
      .then((list) => {
        setDatasets(list.datasets)
        setDataset(list.default)
      })
      .catch((e: Error) => {
        if (e.name !== 'AbortError') setStatus({ state: 'down', message: e.message })
      })
    return () => controller.abort()
  }, [])

  // Have the server load the selected dataset now, and show its size.
  useEffect(() => {
    if (dataset === undefined) return
    const controller = new AbortController()
    getDataset(dataset, controller.signal)
      .then((info) => setStatus({ state: 'ready', chunks: info.chunks }))
      .catch((e: Error) => {
        if (e.name !== 'AbortError') setStatus({ state: 'down', message: e.message })
      })
    return () => controller.abort()
  }, [dataset])

  // Menus are popovers: close one on a click anywhere outside it, or on Escape.
  useEffect(() => {
    function close(e: Event) {
      for (const menu of document.querySelectorAll<HTMLDetailsElement>('details.menu[open]')) {
        if (e.type === 'keydown' && (e as KeyboardEvent).key !== 'Escape') continue
        if (e.type === 'pointerdown' && menu.contains(e.target as Node)) continue
        menu.open = false
      }
    }
    document.addEventListener('pointerdown', close)
    document.addEventListener('keydown', close)
    return () => {
      document.removeEventListener('pointerdown', close)
      document.removeEventListener('keydown', close)
    }
  }, [])

  // Cancel any request still running when the page unmounts.
  useEffect(() => () => inflight.current?.abort(), [])

  async function run(action: Action) {
    const trimmed = query.trim()
    if (!trimmed) return

    // A newer request supersedes the previous one, so a slow answer can't overwrite it.
    inflight.current?.abort()
    const controller = new AbortController()
    inflight.current = controller
    setOutcome({ state: 'loading', action })

    try {
      if (action === 'ask') {
        const reply = await ask({ query: trimmed, mode, dataset }, controller.signal)
        setOutcome({ state: 'answered', reply })
      } else {
        const res = await search({ query: trimmed, k, mode, dataset }, controller.signal)
        setOutcome({ state: 'searched', results: res.results })
      }
    } catch (e) {
      if (e instanceof DOMException && e.name === 'AbortError') return
      setOutcome({
        state: 'error',
        message: e instanceof ApiError || e instanceof Error ? e.message : 'Something went wrong',
      })
    }
  }

  function cancel() {
    // The aborted request ends quietly in run(), so reset the results here.
    inflight.current?.abort()
    setOutcome({ state: 'idle' })
  }

  function selectDataset(name: string) {
    // Nothing would reload, so the status would stay at "loading".
    if (name === dataset) return
    // Results from the previous dataset would be misleading.
    inflight.current?.abort()
    setOutcome({ state: 'idle' })
    setStatus({ state: 'loading' })
    setDataset(name)
  }

  function fillExample(question: string) {
    setQuery(question)
    if (examplesMenu.current) examplesMenu.current.open = false
    queryBox.current?.focus()
  }

  function onSubmit(e: FormEvent) {
    e.preventDefault()
    void run('ask')
  }

  const examples = EXAMPLES[dataset ?? ''] ?? []
  const busy = outcome.state === 'loading'
  const canSubmit = query.trim() !== '' && !busy

  return (
    <main>
      <header>
        <ThemeToggle />
        <h1>TechRAG</h1>
        <p className="tagline">Ask questions about technical documentation.</p>
        <p className={`status ${status.state}`} role="status">
          {status.state === 'loading' &&
            (dataset === undefined ? 'Connecting…' : 'Loading dataset…')}
          {status.state === 'ready' && `${status.chunks} chunks indexed`}
          {status.state === 'down' && status.message}
        </p>
      </header>

      <form onSubmit={onSubmit}>
        <label className="visually-hidden" htmlFor="query">
          Question
        </label>
        <div className="query-row">
          <textarea
            id="query"
            ref={queryBox}
            rows={2}
            placeholder="Ask a question"
            value={query}
            onChange={(e) => setQuery(e.target.value)}
            onKeyDown={(e) => {
              if (e.key === 'Enter' && (e.metaKey || e.ctrlKey)) {
                e.preventDefault()
                if (canSubmit) void run('ask')
              }
            }}
          />

          {examples.length > 0 && (
            <details className="menu" ref={examplesMenu}>
              <summary>Try an example</summary>
              <ul className="menu-panel example-list">
                {examples.map((question) => (
                  <li key={question}>
                    <button type="button" className="example" onClick={() => fillExample(question)}>
                      {question}
                    </button>
                  </li>
                ))}
              </ul>
            </details>
          )}
        </div>

        <div className="controls">
          <label>
            Dataset
            <select
              value={dataset ?? ''}
              disabled={datasets.length === 0}
              onChange={(e) => selectDataset(e.target.value)}
            >
              {datasets.map((name) => (
                <option key={name} value={name}>
                  {name}
                </option>
              ))}
            </select>
          </label>
          <div className="actions">
            <details className="menu">
              <summary>
                Advanced <span className="advanced-value">· {MODES.find((m) => m.value === mode)?.short}</span>
              </summary>
              <div className="menu-panel advanced-panel">
                <label>
                  Retrieval mode
                  <select value={mode} onChange={(e) => setMode(e.target.value as Mode)}>
                    {MODES.map((m) => (
                      <option key={m.value} value={m.value}>
                        {m.label}
                      </option>
                    ))}
                  </select>
                </label>
                <label>
                  Results for Search only
                  <input
                    type="number"
                    min={1}
                    max={20}
                    value={k}
                    onChange={(e) => setK(Math.min(20, Math.max(1, Math.trunc(Number(e.target.value)) || 1)))}
                  />
                </label>
              </div>
            </details>
            <button type="button" className="secondary" disabled={!canSubmit} onClick={() => void run('search')}>
              Search only
            </button>
            <button type="submit" disabled={!canSubmit} title={`Ask (${SUBMIT_KEYS})`}>
              Ask
              <kbd aria-hidden="true">{SUBMIT_KEYS}</kbd>
            </button>
          </div>
        </div>
      </form>

      <section className="results" aria-live="polite" aria-busy={busy}>
        {outcome.state === 'loading' && (
          <Pending action={outcome.action} onCancel={cancel} />
        )}
        {outcome.state === 'error' && (
          <p className="error" role="alert">
            {outcome.message}
          </p>
        )}
        {outcome.state === 'answered' && <Answer reply={outcome.reply} />}
        {outcome.state === 'searched' && (
          <>
            <h2>Results</h2>
            <SourceList sources={outcome.results} />
          </>
        )}
      </section>
    </main>
  )
}

export default App
