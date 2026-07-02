import { describe, expect, it } from "vitest";
import {
  SSEParser,
  isDoneEvent,
  isFinalEvent,
  isTokenEvent,
} from "./sse";

describe("SSEParser", () => {
  it("parses a token/token/final/done sequence into ordered events", () => {
    const parser = new SSEParser();
    const raw =
      'event: token\ndata: {"text": "Hello "}\n\n' +
      'event: token\ndata: {"text": "world."}\n\n' +
      'event: final\ndata: {"abstained": false, "citations": [], "source_classes": [], "tool_calls_used": 1, "budget_exceeded": false}\n\n' +
      "event: done\ndata: {}\n\n";

    const events = parser.push(raw);

    expect(events).toHaveLength(4);
    expect(isTokenEvent(events[0]!)).toBe(true);
    expect(isTokenEvent(events[1]!)).toBe(true);
    expect(isFinalEvent(events[2]!)).toBe(true);
    expect(isDoneEvent(events[3]!)).toBe(true);

    // Tokens reassemble losslessly.
    const text = events
      .filter(isTokenEvent)
      .map((e) => e.data.text)
      .join("");
    expect(text).toBe("Hello world.");
  });

  it("buffers frames split across chunk boundaries", () => {
    const parser = new SSEParser();
    // Feed a frame in three pieces, splitting mid-data and mid-terminator.
    const first = parser.push('event: token\ndata: {"te');
    expect(first).toHaveLength(0);
    const second = parser.push('xt": "partial"}\n');
    expect(second).toHaveLength(0);
    const third = parser.push("\n"); // completes the blank-line terminator
    expect(third).toHaveLength(1);
    const frame = third[0]!;
    expect(isTokenEvent(frame)).toBe(true);
    if (isTokenEvent(frame)) {
      expect(frame.data.text).toBe("partial");
    }
  });

  it("normalizes CRLF line endings", () => {
    const parser = new SSEParser();
    const events = parser.push('event: done\r\ndata: {}\r\n\r\n');
    expect(events).toHaveLength(1);
    expect(isDoneEvent(events[0]!)).toBe(true);
  });

  it("carries the final payload's citations and source_classes", () => {
    const parser = new SSEParser();
    const payload = {
      abstained: false,
      citations: [
        {
          chunk_id: "c1",
          source_class: "document",
          page_start: 212,
          page_end: 212,
          section: "Risk Factors",
          section_path: "Risk Factors",
          bbox: [0.1, 0.2, 0.3, 0.4],
          excerpt: "…",
          url: null,
        },
      ],
      source_classes: ["document"],
      tool_calls_used: 2,
      budget_exceeded: false,
    };
    const events = parser.push(
      `event: final\ndata: ${JSON.stringify(payload)}\n\n`,
    );
    expect(events).toHaveLength(1);
    const frame = events[0]!;
    expect(isFinalEvent(frame)).toBe(true);
    if (isFinalEvent(frame)) {
      expect(frame.data.citations[0]?.page_start).toBe(212);
      expect(frame.data.source_classes).toEqual(["document"]);
    }
  });

  it("flush() emits a trailing frame missing its blank-line terminator", () => {
    const parser = new SSEParser();
    expect(parser.push("event: done\ndata: {}")).toHaveLength(0);
    const flushed = parser.flush();
    expect(flushed).toHaveLength(1);
    expect(isDoneEvent(flushed[0]!)).toBe(true);
  });
});
