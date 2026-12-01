/**
 * Embeddings over any OpenAI-compatible `/embeddings` endpoint (Ollama, llama.cpp, egemma-server) for hosts
 * without `ctx.textEmbeddings`. EmbeddingGemma's task prompts are prepended client-side, as the evaluation did.
 */
import type { Embedder } from './memory.ts'
import { socketReset } from './llm.ts'

export interface HttpEmbedderConfig {
  baseUrl: string
  model: string
  apiKey: string
  queryPrefix: string
  documentPrefix: string
  timeoutMs: number
  batch: number
}

export const EMBEDDINGGEMMA_PREFIXES = { queryPrefix: 'task: search result | query: ', documentPrefix: 'title: none | text: ' }

/**
 * The endpoint refused an input as longer than its model accepts: HTTP 400 with `context_length_exceeded`
 * (egemma-server, OpenAI) or a message saying so (llama.cpp, Ollama).
 */
export class InputTooLongError extends Error {
  override name = 'InputTooLongError'
}

const TOO_LONG_CODES = new Set(['context_length_exceeded', 'exceed_context_size_error'])
const TOO_LONG_TEXT = /context.length|too (long|large)|exceeds? (the )?(maximum|context)|has \d+ tokens/i

function tooLong(status: number, body: string): boolean {
  if (![400, 413, 422, 500].includes(status)) return false
  try {
    const error = (JSON.parse(body) as { error?: { code?: unknown, type?: unknown, message?: unknown } | string }).error
    if (typeof error === 'object' && error !== null && (TOO_LONG_CODES.has(String(error.code)) || TOO_LONG_CODES.has(String(error.type)))) return true
  } catch {
    // not JSON: the text decides
  }
  return TOO_LONG_TEXT.test(body)
}

/** Halvings of one input before it is given up (as the dsh plugin's ServiceEmbedder: 1/16 of it at the end). */
const MAX_HALVINGS = 4

/** The endpoint answered with something that is not a usable vector (empty, NaN or infinite values, all zeros). */
export class InvalidEmbeddingError extends Error {
  override name = 'InvalidEmbeddingError'
}

export class HttpEmbedder implements Embedder {
  private readonly config: HttpEmbedderConfig

  constructor(config: HttpEmbedderConfig) {
    // A batch of 0 (or NaN) never advanced the loop in `embed`.
    this.config = { ...config, batch: Math.max(1, Math.floor(Number(config.batch)) || 1) }
  }

  model(): string {
    return `http:${this.config.baseUrl.replace(/\/+$/, '')}|${this.config.model}`
  }

  /**
   * One vector per input, `batch` inputs per request. A request refused because one input is too long is redone one
   * input at a time, halving an input the endpoint still refuses (bounded) so it gets the vector of its leading part,
   * as the dsh plugin's embedder does; before, the whole batch failed and backfill stopped at it.
   */
  async embed(input: readonly string[], task: 'query' | 'document', signal?: AbortSignal): Promise<Float32Array[]> {
    const prefix = task === 'query' ? this.config.queryPrefix : this.config.documentPrefix
    const out: Float32Array[] = []
    for (let k = 0; k < input.length; k += this.config.batch) {
      const part = input.slice(k, k + this.config.batch)
      try {
        out.push(...await this.post(part.map(t => prefix + t), signal))
      } catch (error) {
        if (!(error instanceof InputTooLongError)) throw error
        for (const text of part) out.push(await this.one(prefix, text, signal))
      }
    }
    return out
  }

  private async one(prefix: string, text: string, signal?: AbortSignal): Promise<Float32Array> {
    for (let attempt = 0; ; attempt++) {
      try {
        return (await this.post([prefix + text], signal))[0]!
      } catch (error) {
        if (!(error instanceof InputTooLongError) || attempt >= MAX_HALVINGS) throw error
        const chars = Array.from(text)
        text = chars.slice(0, Math.max(1, Math.floor(chars.length / 2))).join('')
      }
    }
  }

  /**
   * Errors name the URL: `fetch failed` alone does not say which server is missing. A request that hit a kept-alive
   * connection the server had closed is sent once more (embedding has no side effects), as chat requests are.
   */
  private async post(part: readonly string[], signal?: AbortSignal): Promise<Float32Array[]> {
    const url = this.config.baseUrl.replace(/\/+$/, '') + '/embeddings'
    const limit = AbortSignal.timeout(this.config.timeoutMs)
    const describeFailure = (error: unknown, what: string) => {
      if (signal?.aborted) return error  // the caller's limit or shutdown: the caller says what that means
      if (limit.aborted) return new Error(`POST ${url}: no answer within ${this.config.timeoutMs} ms`, { cause: error })
      const cause = (error as Error).cause as { code?: string, message?: string } | undefined
      return new Error(`POST ${url}: ${what}${(error as Error).message}${cause ? ` (${cause.code ?? cause.message})` : ''}`, { cause: error })
    }
    let response: Response
    for (let attempt = 1; ; attempt++) {
      try {
        response = await fetch(url, {
          method: 'POST',
          headers: { 'content-type': 'application/json', ...(this.config.apiKey ? { authorization: `Bearer ${this.config.apiKey}` } : {}) },
          body: JSON.stringify({ model: this.config.model, input: part }),
          signal: signal ? AbortSignal.any([signal, limit]) : limit,
        })
        break
      } catch (error) {
        if (attempt === 1 && !signal?.aborted && !limit.aborted && socketReset(error)) continue
        throw describeFailure(error, '')
      }
    }
    if (!response.ok) {
      const text = await response.text().catch(() => '')
      const message = `POST ${url}: HTTP ${response.status} ${text.slice(0, 200)}`
      throw tooLong(response.status, text) ? new InputTooLongError(message) : new Error(message)
    }
    let body: { data?: unknown } | null
    try {
      body = await response.json() as { data?: unknown } | null
    } catch (error) {
      // The connection broke (or the limit ran out) while the answer was read; or the answer is not JSON.
      if ((error as Error).name === 'SyntaxError') throw new Error(`POST ${url}: the answer is not JSON (${(error as Error).message})`)
      throw describeFailure(error, 'the answer broke off: ')
    }
    const items = Array.isArray(body?.data) ? body.data as Array<{ index?: unknown, embedding?: unknown } | null> : []
    const data = [...items].sort((a, b) => Number(a?.index) - Number(b?.index))
    if (data.length !== part.length) throw new Error(`POST ${url}: expected ${part.length} vectors, got ${data.length}`)
    return data.map(d => normalize(d?.embedding, url))
  }
}

/**
 * The unit vector of `values`. An empty vector, a non-finite value (NaN, Infinity) or a zero vector is refused: its
 * cosine with anything is NaN or 0, and a NaN score sorted anywhere in the ranking (and slipped past the recall gate).
 */
export function normalize(values: unknown, url = 'the embedding endpoint'): Float32Array {
  if (!Array.isArray(values) || !values.length) throw new InvalidEmbeddingError(`${url}: an empty or missing embedding`)
  let n = 0
  for (const v of values) {
    if (typeof v !== 'number' || !Number.isFinite(v)) throw new InvalidEmbeddingError(`${url}: an embedding with a value that is not a finite number (${String(v)})`)
    n += v * v
  }
  n = Math.sqrt(n)
  if (!(n > 0) || !Number.isFinite(n)) throw new InvalidEmbeddingError(`${url}: an embedding of length ${n} (all zeros, or too large)`)
  const out = Float32Array.from(values as number[], v => v / n)
  if (!out.every(Number.isFinite)) throw new InvalidEmbeddingError(`${url}: an embedding that does not normalize`)
  return out
}

/**
 * Ollama's model list (`GET /api/tags`), or null when the endpoint is not an Ollama server that answers (another
 * OpenAI-compatible server, or nothing listening).
 */
export async function ollamaModels(baseUrl: string, signal?: AbortSignal): Promise<string[] | null> {
  const root = baseUrl.replace(/\/+$/, '').replace(/\/v1$/, '')
  try {
    const response = await fetch(root + '/api/tags', { signal: withTimeout(signal, 5000) })
    if (!response.ok) {
      await response.body?.cancel()
      return null
    }
    const body = await response.json() as { models?: Array<{ name?: unknown }> }
    return Array.isArray(body.models) ? body.models.map(m => String(m.name ?? '')) : null
  } catch {
    return null
  }
}

/**
 * Ollama only: pull `model` when it is missing. Returns 'present' | 'pulled'; throws on failure. `signal` stops it
 * (the sidecar closing must not wait for a download).
 */
export async function ensureOllamaModel(baseUrl: string, model: string, log: (message: string) => void,
  signal?: AbortSignal): Promise<'present' | 'pulled'> {
  const root = baseUrl.replace(/\/+$/, '').replace(/\/v1$/, '')
  const listed = await fetch(root + '/api/tags', { signal: withTimeout(signal, 5000) })
  if (!listed.ok) {
    const text = await listed.text().catch(() => '')
    throw new Error(`GET ${root}/api/tags: HTTP ${listed.status} ${text.slice(0, 200)}`)
  }
  const tags = await listed.json() as { models?: Array<{ name?: unknown }> } | null
  const want = model.includes(':') ? model : `${model}:latest`
  if ((Array.isArray(tags?.models) ? tags.models : []).some(m => m?.name === want || m?.name === model)) return 'present'
  log(`pulling ${model} with Ollama (one-time download)`)
  const response = await fetch(root + '/api/pull', { method: 'POST', headers: { 'content-type': 'application/json' },
    body: JSON.stringify({ model, stream: false }), signal: withTimeout(signal, 60 * 60 * 1000) })
  const text = await response.text()
  let body: { status?: string, error?: string } = {}
  try {
    body = JSON.parse(text) as { status?: string, error?: string } ?? {}
  } catch {
    // An error page or a proxy's answer, not Ollama's JSON: the status and the text say what went wrong.
  }
  if (!response.ok || body.status !== 'success') {
    throw new Error(`ollama pull ${model}: ${body.error ?? `HTTP ${response.status} ${text.slice(0, 200)}`}`)
  }
  return 'pulled'
}

function withTimeout(signal: AbortSignal | undefined, ms: number): AbortSignal {
  const limit = AbortSignal.timeout(ms)
  return signal ? AbortSignal.any([signal, limit]) : limit
}

/** License notices shown before a model is pulled for the user. */
export const MODEL_NOTICES: Record<string, string> = {
  embeddinggemma: 'EmbeddingGemma (300m) is provided under and subject to the Gemma Terms of Use found at '
    + 'ai.google.dev/gemma/terms and the Gemma Prohibited Use Policy. By downloading and using it you agree to those terms.',
  'embeddinggemma-2': 'EmbeddingGemma 2 is licensed under the Apache License 2.0.',
}
