// A minimal, dependency-free Server-Sent-Events parser tuned to the backend's
// chat stream contract (see `backend/app/conversation/streaming.py`):
//
//   event: token\n  data: {"text": "..."}\n\n   (zero or more)
//   event: final\n  data: {abstained, citations, source_classes, ...}\n\n (once)
//   event: done\n   data: {}\n\n                (terminal sentinel)
//
// We deliberately re-implement framing rather than use the browser
// `EventSource`, because the stream is delivered over a POST (EventSource is
// GET-only) and because a hand-rolled parser is trivially unit-testable against
// a fake byte stream — no live backend needed.

import type { StreamFinalPayload } from "./types";

/** One parsed SSE event: an event name plus its JSON-decoded data. */
export interface SSEEvent {
  event: string;
  data: unknown;
}

export const EVENT_TOKEN = "token";
export const EVENT_FINAL = "final";
export const EVENT_DONE = "done";

/** Payload of a `token` event. */
export interface TokenData {
  text: string;
}

/**
 * Incremental SSE frame parser. Feed it raw text chunks (as they arrive from a
 * streamed fetch body); it buffers partial frames across chunk boundaries and
 * emits complete events. A frame is terminated by a blank line ("\n\n").
 */
export class SSEParser {
  private buffer = "";

  /** Push a raw text chunk; returns any complete events it completed. */
  public push(chunk: string): SSEEvent[] {
    this.buffer += chunk.replace(/\r\n/g, "\n");
    const events: SSEEvent[] = [];
    let sep = this.buffer.indexOf("\n\n");
    while (sep !== -1) {
      const rawFrame = this.buffer.slice(0, sep);
      this.buffer = this.buffer.slice(sep + 2);
      const parsed = parseFrame(rawFrame);
      if (parsed) events.push(parsed);
      sep = this.buffer.indexOf("\n\n");
    }
    return events;
  }

  /** Flush any trailing frame not terminated by a blank line (best effort). */
  public flush(): SSEEvent[] {
    const remainder = this.buffer.trim();
    this.buffer = "";
    if (!remainder) return [];
    const parsed = parseFrame(remainder);
    return parsed ? [parsed] : [];
  }
}

/** Parse a single raw SSE frame into an {event, data} pair, or null if empty. */
function parseFrame(rawFrame: string): SSEEvent | null {
  let event = "message";
  const dataLines: string[] = [];
  for (const line of rawFrame.split("\n")) {
    if (line === "" || line.startsWith(":")) continue; // blank / comment
    const colon = line.indexOf(":");
    const field = colon === -1 ? line : line.slice(0, colon);
    // Per spec, a single leading space after the colon is stripped.
    let value = colon === -1 ? "" : line.slice(colon + 1);
    if (value.startsWith(" ")) value = value.slice(1);
    if (field === "event") event = value;
    else if (field === "data") dataLines.push(value);
  }
  if (dataLines.length === 0 && event === "message") return null;
  const dataText = dataLines.join("\n");
  let data: unknown = dataText;
  if (dataText) {
    try {
      data = JSON.parse(dataText);
    } catch {
      data = dataText; // leave as raw string if not JSON
    }
  }
  return { event, data };
}

/** Type guard: is this event a `token` event with a string `text`? */
export function isTokenEvent(e: SSEEvent): e is { event: "token"; data: TokenData } {
  return (
    e.event === EVENT_TOKEN &&
    typeof e.data === "object" &&
    e.data !== null &&
    typeof (e.data as TokenData).text === "string"
  );
}

/** Type guard: is this event the terminal `final` event? */
export function isFinalEvent(
  e: SSEEvent,
): e is { event: "final"; data: StreamFinalPayload } {
  return (
    e.event === EVENT_FINAL &&
    typeof e.data === "object" &&
    e.data !== null &&
    typeof (e.data as StreamFinalPayload).abstained === "boolean"
  );
}

/** Type guard: is this event the `done` sentinel? */
export function isDoneEvent(e: SSEEvent): boolean {
  return e.event === EVENT_DONE;
}
