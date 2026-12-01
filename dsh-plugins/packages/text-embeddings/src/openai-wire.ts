/**
 * OpenAI-compatible `POST {baseUrl}/embeddings` client shared by HTTP providers.
 * Maps transport and HTTP failures onto {@link TextEmbeddingError} kinds.
 */
import { TextEmbeddingError } from './index.ts'

/** One wire call; every value is explicit (providers resolve their own defaults). */
export interface OpenAIEmbeddingsCall {
  /** Base URL including the version path, e.g. `http://127.0.0.1:8299/v1`. */
  baseUrl: string
  /** Bearer token; empty or undefined sends no Authorization header. */
  apiKey?: string
  model: string
  input: readonly string[]
  /** Sent as the standard `dimensions` field when defined. */
  dimensions?: number
  /** Additional JSON body fields (e.g. egemma-server's `task`). */
  extraBody?: Readonly<Record<string, unknown>>
  timeoutMs: number
  signal?: AbortSignal
}

/** Parsed response. */
export interface OpenAIEmbeddingsResponse {
  vectors: Float32Array[]
  model: string
  promptTokens: number
}

interface WireError { message?: string, code?: string | null, type?: string }

function classify(status: number, error: WireError): TextEmbeddingError {
  const code = typeof error.code === 'string' ? error.code : undefined
  const message = typeof error.message === 'string' && error.message ? error.message : `HTTP ${status}`
  if (code === 'context_length_exceeded') return new TextEmbeddingError('input-too-long', message, { status, code })
  if (status === 400 || status === 404 || status === 422) return new TextEmbeddingError('invalid-request', message, { status, ...code ? { code } : {} })
  if (status === 503 || status === 502) return new TextEmbeddingError('unavailable', message, { status, ...code ? { code } : {} })
  if (status === 504 || status === 408) return new TextEmbeddingError('timeout', message, { status, ...code ? { code } : {} })
  return new TextEmbeddingError('provider', message, { status, ...code ? { code } : {} })
}

/**
 * Call `POST {baseUrl}/embeddings` with float encoding.
 * @param call - endpoint, model, inputs, and limits.
 * @returns vectors in input order.
 * @throws {TextEmbeddingError} for every failure, including a vector count or length mismatch (`provider`).
 */
export async function postOpenAIEmbeddings(call: OpenAIEmbeddingsCall): Promise<OpenAIEmbeddingsResponse> {
  const timeout = AbortSignal.timeout(call.timeoutMs)
  const signal = call.signal ? AbortSignal.any([call.signal, timeout]) : timeout
  const headers: Record<string, string> = { 'Content-Type': 'application/json' }
  if (call.apiKey) headers.Authorization = `Bearer ${call.apiKey}`
  const body = { ...call.extraBody, model: call.model, input: call.input, encoding_format: 'float',
    ...call.dimensions !== undefined ? { dimensions: call.dimensions } : {} }
  let response: Response
  try {
    response = await fetch(`${call.baseUrl.replace(/\/+$/, '')}/embeddings`, {
      method: 'POST', headers, body: JSON.stringify(body), signal,
    })
  } catch (error) {
    if (call.signal?.aborted) throw new TextEmbeddingError('aborted', 'embedding call aborted by the caller', { cause: error })
    if (timeout.aborted) throw new TextEmbeddingError('timeout', `no response within ${call.timeoutMs} ms`, { cause: error })
    throw new TextEmbeddingError('unavailable', `cannot reach ${call.baseUrl}: ${(error as Error).message}`, { cause: error })
  }
  type Body = { data?: unknown, model?: string, usage?: { prompt_tokens?: number }, error?: WireError | string } | null
  let text: string
  try {
    text = await response.text()
  } catch (error) {
    if (call.signal?.aborted) throw new TextEmbeddingError('aborted', 'embedding call aborted by the caller', { cause: error })
    if (timeout.aborted) throw new TextEmbeddingError('timeout', `no response within ${call.timeoutMs} ms`, { cause: error })
    throw new TextEmbeddingError('unavailable', `the response from ${call.baseUrl} broke off: ${(error as Error).message}`, { cause: error })
  }
  let parsed: Body
  try {
    parsed = JSON.parse(text) as Body
  } catch (error) {
    // A proxy's or a loading server's page (502/503/504 in HTML): classified by its status like any other failure.
    if (!response.ok) throw classify(response.status, { message: `HTTP ${response.status}: ${text.slice(0, 200)}` })
    throw new TextEmbeddingError('provider', `HTTP ${response.status}: response is not JSON`, { status: response.status, cause: error })
  }
  if (!response.ok) {
    const error = isObject(parsed) ? parsed.error : undefined
    // Ollama answers {"error": "the message"}: the message is kept, not replaced by "HTTP 400".
    throw classify(response.status, typeof error === 'string' ? { message: error } : isObject(error) ? error : {})
  }
  const data = isObject(parsed) ? parsed.data : undefined
  if (!Array.isArray(data) || data.length !== call.input.length) {
    throw new TextEmbeddingError('provider', `expected ${call.input.length} embeddings, got ${Array.isArray(data) ? data.length : 'none'}`)
  }
  const vectors = new Array<Float32Array>(data.length)
  const seen = new Set<number>()
  for (const item of data as Array<{ index?: unknown, embedding?: unknown } | null>) {
    const index = item?.index, embedding = item?.embedding
    if (!Number.isInteger(index) || (index as number) < 0 || (index as number) >= data.length || !Array.isArray(embedding)
      || embedding.some(x => typeof x !== 'number' || !Number.isFinite(x))) {
      throw new TextEmbeddingError('provider', 'malformed embedding item in response')
    }
    // Two items with one index left a hole that `some()` skips: a vector went missing without an error.
    if (seen.has(index as number)) throw new TextEmbeddingError('provider', `embedding index ${String(index)} appears twice in the response`)
    seen.add(index as number)
    vectors[index as number] = Float32Array.from(embedding as number[])
  }
  const width = vectors[0]?.length ?? 0
  for (let i = 0; i < vectors.length; i++) {
    if (vectors[i] === undefined) throw new TextEmbeddingError('provider', `no embedding for input ${i} in the response`)
  }
  if (width === 0 || vectors.some(v => v.length !== width) || (call.dimensions !== undefined && width !== call.dimensions)) {
    throw new TextEmbeddingError('provider', `embedding width mismatch (expected ${call.dimensions ?? (width || 'a non-empty vector')})`)
  }
  const model = isObject(parsed) && typeof parsed.model === 'string' ? parsed.model : call.model
  const tokens = isObject(parsed) ? Number(parsed.usage?.prompt_tokens ?? 0) : 0
  return { vectors, model, promptTokens: Number.isFinite(tokens) ? tokens : 0 }
}

function isObject<T>(value: T): value is NonNullable<T> & object {
  return typeof value === 'object' && value !== null && !Array.isArray(value)
}
