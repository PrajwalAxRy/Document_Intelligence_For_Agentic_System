// TypeScript projections of the backend HTTP contract.
//
// These types mirror `backend/app/models/api.py` and
// `backend/app/models/conversation.py` field-for-field. The contract invariants
// they encode are load-bearing for the UI:
//   - every chat citation carries a `source_class` (document vs web) and
//     resolvable provenance (page/section/bbox/excerpt OR url);
//   - abstention is a first-class flag on answers/turns;
//   - web-sourced facts are a distinct source class and must never be conflated
//     with document facts.

/** Provenance class of a citation (backend `SourceClass` StrEnum). */
export type SourceClass = "document" | "web";

// ── Ingest ──────────────────────────────────────────────────────────────────

export interface IngestResponse {
  doc_id: string;
  doc_version: string;
  filename: string;
  parser: string;
  total_pages: number;
  idempotent_hit: boolean;
}

// ── Summary ─────────────────────────────────────────────────────────────────

export interface SummaryClaim {
  text: string;
  page: number | null;
  section: string | null;
  excerpt: string | null;
}

export interface SummarySection {
  title: string;
  text: string;
  cited_claims: SummaryClaim[];
  source_node_ids: string[];
}

export interface SummaryResponse {
  doc_version: string;
  text: string;
  sections: SummarySection[];
  cited_claims: SummaryClaim[];
  citation_coverage: number;
}

// ── Chat ────────────────────────────────────────────────────────────────────

export interface ChatRequest {
  question: string;
  doc_version: string;
}

/**
 * A resolvable citation on a chat answer. Document facts carry
 * page/section/bbox/excerpt; web facts carry a `url`. `source_class`
 * disambiguates the two — the UI must render them distinctly.
 */
export interface ChatCitation {
  chunk_id: string;
  source_class: SourceClass;
  page_start: number | null;
  page_end: number | null;
  section: string | null;
  section_path: string | null;
  bbox: number[] | null;
  excerpt: string | null;
  url: string | null;
}

export interface ChatResponse {
  question: string;
  answer: string;
  abstained: boolean;
  citations: ChatCitation[];
  source_classes: SourceClass[];
  tool_calls_used: number;
  budget_exceeded: boolean;
}

// ── Sessions (multi-turn) ─────────────────────────────────────────────────────

export interface CreateSessionRequest {
  doc_version: string;
}

export interface SessionResponse {
  conversation_id: string;
  doc_version: string;
  turn_count: number;
}

export interface SessionMessage {
  role: string;
  content: string;
  abstained: boolean;
  citations: ChatCitation[];
  source_classes: SourceClass[];
}

export interface SessionHistoryResponse {
  conversation_id: string;
  doc_version: string;
  messages: SessionMessage[];
}

export interface SessionChatRequest {
  question: string;
}

// ── Source resolution ─────────────────────────────────────────────────────────

export interface SourceResponse {
  ref: string;
  source_class: SourceClass;
  doc_version: string | null;
  page_start: number | null;
  page_end: number | null;
  section: string | null;
  section_path: string | null;
  bbox: number[] | null;
  excerpt: string | null;
  url: string | null;
}

// ── Errors ────────────────────────────────────────────────────────────────────

export interface ErrorResponse {
  error: string;
  detail: string;
  status_code: number;
}

// ── SSE streaming (POST /sessions/{id}/chat/stream) ───────────────────────────

/** Terminal `final` event payload of the chat stream. */
export interface StreamFinalPayload {
  abstained: boolean;
  citations: ChatCitation[];
  source_classes: SourceClass[];
  tool_calls_used: number;
  budget_exceeded: boolean;
}
