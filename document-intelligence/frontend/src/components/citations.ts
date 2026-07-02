// Shared helpers for rendering citations with a hard document-vs-web distinction.
//
// The document/web split is a non-negotiable of the system: web-sourced facts
// are a distinct cited source class and must never be conflated with document
// facts. These helpers centralise the label/class-name logic so every view
// renders the distinction identically.

import type { ChatCitation, SourceClass } from "../api/types";

/** Stable CSS class suffix per source class (drives colour/badge styling). */
export function sourceClassName(sc: SourceClass): string {
  return sc === "web" ? "source-web" : "source-document";
}

/** Human-readable badge label for a source class. */
export function sourceClassLabel(sc: SourceClass): string {
  return sc === "web" ? "Web" : "Document";
}

/**
 * A short, human-readable locator for a citation:
 * - document → "p.212 · Risk Factors"
 * - web      → the URL
 */
export function citationLocator(c: ChatCitation): string {
  if (c.source_class === "web") {
    return c.url ?? "(web source)";
  }
  const parts: string[] = [];
  if (c.page_start != null) {
    parts.push(
      c.page_end != null && c.page_end !== c.page_start
        ? `p.${c.page_start}–${c.page_end}`
        : `p.${c.page_start}`,
    );
  }
  if (c.section) parts.push(c.section);
  return parts.length > 0 ? parts.join(" · ") : c.chunk_id;
}
