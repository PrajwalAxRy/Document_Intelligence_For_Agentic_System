// Typed HTTP client for the RHP Document Intelligence backend.
//
// Every function maps to one endpoint of the FastAPI service (M5.1/M5.2). The
// base URL comes from the `VITE_API_BASE` env var, defaulting to the local dev
// server. The streaming chat helper consumes the SSE body of
// `POST /sessions/{id}/chat/stream`, yielding incremental tokens via a callback
// and resolving with the terminal citations payload.

import {
  EVENT_DONE,
  SSEParser,
  isDoneEvent,
  isFinalEvent,
  isTokenEvent,
} from "./sse";
import type {
  ChatResponse,
  CreateSessionRequest,
  IngestResponse,
  SessionChatRequest,
  SessionHistoryResponse,
  SessionResponse,
  SourceResponse,
  StreamFinalPayload,
  SummaryResponse,
} from "./types";

export const API_BASE: string =
  (import.meta.env.VITE_API_BASE ?? "http://localhost:8000").replace(/\/+$/, "");

/** Error thrown for any non-2xx response, carrying the backend error envelope. */
export class ApiError extends Error {
  public readonly status: number;
  public readonly code: string;

  constructor(status: number, code: string, detail: string) {
    super(detail);
    this.name = "ApiError";
    this.status = status;
    this.code = code;
  }
}

async function request<T>(path: string, init?: RequestInit): Promise<T> {
  const res = await fetch(`${API_BASE}${path}`, {
    headers: { "Content-Type": "application/json", ...(init?.headers ?? {}) },
    ...init,
  });
  if (!res.ok) {
    throw await toApiError(res);
  }
  return (await res.json()) as T;
}

async function toApiError(res: Response): Promise<ApiError> {
  let code = "http_error";
  let detail = res.statusText || `HTTP ${res.status}`;
  try {
    const body = await res.json();
    if (body && typeof body === "object") {
      code = String((body as { error?: unknown }).error ?? code);
      detail = String((body as { detail?: unknown }).detail ?? detail);
    }
  } catch {
    // Non-JSON error body — keep the status-derived defaults.
  }
  return new ApiError(res.status, code, detail);
}

// ── Health ──────────────────────────────────────────────────────────────────

export async function health(): Promise<{ status: string }> {
  return request<{ status: string }>("/health");
}

// ── Documents / summary ───────────────────────────────────────────────────────

/** Ingest a document already on the server by path reference. */
export async function ingestByPath(path: string): Promise<IngestResponse> {
  return request<IngestResponse>("/documents", {
    method: "POST",
    body: JSON.stringify({ path }),
  });
}

/** Ingest an uploaded file (multipart). */
export async function ingestFile(file: File): Promise<IngestResponse> {
  const form = new FormData();
  form.append("file", file);
  const res = await fetch(`${API_BASE}/documents`, { method: "POST", body: form });
  if (!res.ok) throw await toApiError(res);
  return (await res.json()) as IngestResponse;
}

export async function getSummary(docId: string): Promise<SummaryResponse> {
  return request<SummaryResponse>(`/documents/${encodeURIComponent(docId)}/summary`);
}

// ── Chat (stateless) ──────────────────────────────────────────────────────────

export async function chat(question: string, docVersion: string): Promise<ChatResponse> {
  return request<ChatResponse>("/chat", {
    method: "POST",
    body: JSON.stringify({ question, doc_version: docVersion }),
  });
}

// ── Sources ───────────────────────────────────────────────────────────────────

export async function getSource(ref: string): Promise<SourceResponse> {
  return request<SourceResponse>(`/sources/${encodeURIComponent(ref)}`);
}

// ── Sessions ──────────────────────────────────────────────────────────────────

export async function createSession(docVersion: string): Promise<SessionResponse> {
  const body: CreateSessionRequest = { doc_version: docVersion };
  return request<SessionResponse>("/sessions", {
    method: "POST",
    body: JSON.stringify(body),
  });
}

export async function getSession(id: string): Promise<SessionResponse> {
  return request<SessionResponse>(`/sessions/${encodeURIComponent(id)}`);
}

export async function getSessionHistory(id: string): Promise<SessionHistoryResponse> {
  return request<SessionHistoryResponse>(`/sessions/${encodeURIComponent(id)}/history`);
}

export async function sessionChat(id: string, question: string): Promise<ChatResponse> {
  const body: SessionChatRequest = { question };
  return request<ChatResponse>(`/sessions/${encodeURIComponent(id)}/chat`, {
    method: "POST",
    body: JSON.stringify(body),
  });
}

/** Callbacks for consuming a streamed session-chat response. */
export interface StreamCallbacks {
  /** Called for each incremental token segment (already reassembles losslessly). */
  onToken?: (text: string) => void;
}

/**
 * Stream a session chat turn over SSE.
 *
 * Yields incremental tokens through `callbacks.onToken` and resolves with the
 * terminal `final` payload (citations + source_classes + abstained). Consumes a
 * streamed `fetch` body directly (the endpoint is POST, so the browser
 * `EventSource` — GET-only — cannot be used).
 */
export async function streamSessionChat(
  id: string,
  question: string,
  callbacks: StreamCallbacks = {},
  signal?: AbortSignal,
): Promise<StreamFinalPayload> {
  const body: SessionChatRequest = { question };
  const res = await fetch(`${API_BASE}/sessions/${encodeURIComponent(id)}/chat/stream`, {
    method: "POST",
    headers: { "Content-Type": "application/json", Accept: "text/event-stream" },
    body: JSON.stringify(body),
    signal,
  });
  if (!res.ok) throw await toApiError(res);
  if (!res.body) {
    throw new ApiError(502, "no_stream", "Streaming response had no body.");
  }

  const reader = res.body.getReader();
  const decoder = new TextDecoder();
  const parser = new SSEParser();
  let final: StreamFinalPayload | null = null;

  const handle = (events: ReturnType<SSEParser["push"]>): boolean => {
    for (const event of events) {
      if (isTokenEvent(event)) {
        callbacks.onToken?.(event.data.text);
      } else if (isFinalEvent(event)) {
        final = event.data;
      } else if (isDoneEvent(event)) {
        return true; // stream closed cleanly
      }
    }
    return false;
  };

  let done = false;
  while (!done) {
    const { value, done: streamDone } = await reader.read();
    if (value) {
      const closed = handle(parser.push(decoder.decode(value, { stream: true })));
      if (closed) done = true;
    }
    if (streamDone) break;
  }
  // Flush any trailing frame (e.g. a `done` with no blank-line terminator).
  handle(parser.flush());

  if (final === null) {
    throw new ApiError(
      502,
      "incomplete_stream",
      `Chat stream closed without a terminal '${EVENT_DONE}'/final event.`,
    );
  }
  return final;
}
