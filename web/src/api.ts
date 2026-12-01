// Types and calls for the TechRAG API (src/techrag/api.py).

export type Mode = 'dense' | 'bm25' | 'hybrid'

export interface SearchRequest {
  query: string
  k?: number
  mode?: Mode
  /** A name from the dataset list; the server's default dataset if omitted. */
  dataset?: string
}

export interface Source {
  /** Path of the document, relative to the data directory. */
  source: string
  text: string
  /** Comparable only within one query and mode. */
  score: number
}

export interface SearchResponse {
  results: Source[]
}

export interface AskRequest {
  query: string
  mode?: Mode
  /** As in SearchRequest. */
  dataset?: string
}

/** A document the agent was shown while researching. */
export interface Document {
  doc_id: string
  /** Null, like title, if the document is not in the server's documents folder. */
  source_type: string | null
  title: string | null
}

export interface AskResponse {
  /** Empty if the model gave no answer. */
  answer: string
  /** In order of first appearance. */
  sources: Document[]
  /** Model turns taken, not counting a forced final answer. */
  steps: number
  /** Anything but "answered" means the agent had to answer before it was done. */
  stop: 'answered' | 'max_steps' | 'context' | 'empty'
}

export interface DatasetsResponse {
  default: string
  /** Every dataset's name, the default one first. */
  datasets: string[]
}

export interface DatasetResponse {
  name: string
  chunks: number
}

export class ApiError extends Error {
  readonly status: number

  constructor(status: number, message: string) {
    super(message)
    this.status = status
  }
}

const BASE = '/api'
const UNREACHABLE = 'Cannot reach the TechRAG server'

/** Turn FastAPI's `{"detail": ...}` error body into a readable message. */
function describe(detail: unknown, fallback: string): string {
  if (typeof detail === 'string') return detail
  // 422 validation errors: [{"loc": [...], "msg": "..."}]
  if (Array.isArray(detail)) {
    return detail.map((d: { msg?: string }) => d.msg ?? '').join('; ') || fallback
  }
  return fallback
}

async function request<T>(path: string, init?: RequestInit): Promise<T> {
  let res: Response
  try {
    res = await fetch(BASE + path, init)
  } catch (e) {
    if (e instanceof DOMException && e.name === 'AbortError') throw e
    throw new ApiError(0, UNREACHABLE)
  }
  if (!res.ok) {
    const body = await res.json().catch(() => null)
    // A gateway error without FastAPI's JSON body comes from the proxy, not the API.
    if (body === null && (res.status === 502 || res.status === 504)) {
      throw new ApiError(res.status, UNREACHABLE)
    }
    throw new ApiError(res.status, describe(body?.detail, res.statusText))
  }
  return res.json()
}

function post<T>(path: string, body: SearchRequest | AskRequest, signal?: AbortSignal): Promise<T> {
  return request<T>(path, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(body),
    signal,
  })
}

export const getDatasets = (signal?: AbortSignal) =>
  request<DatasetsResponse>('/datasets', { signal })
/** Loads the dataset on the server if it isn't loaded yet, which can take a while. */
export const getDataset = (name: string, signal?: AbortSignal) =>
  request<DatasetResponse>(`/datasets/${encodeURIComponent(name)}`, { signal })
export const search = (body: SearchRequest, signal?: AbortSignal) =>
  post<SearchResponse>('/search', body, signal)
export const ask = (body: AskRequest, signal?: AbortSignal) =>
  post<AskResponse>('/ask', body, signal)
