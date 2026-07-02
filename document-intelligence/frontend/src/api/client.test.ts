import { afterEach, describe, expect, it, vi } from "vitest";
import { streamSessionChat } from "./client";

/** Build a mock streamed Response from a sequence of SSE frame strings. */
function sseResponse(frames: string[]): Response {
  const encoder = new TextEncoder();
  const body = new ReadableStream<Uint8Array>({
    start(controller) {
      for (const frame of frames) {
        controller.enqueue(encoder.encode(frame));
      }
      controller.close();
    },
  });
  return new Response(body, {
    status: 200,
    headers: { "Content-Type": "text/event-stream" },
  });
}

afterEach(() => {
  vi.restoreAllMocks();
});

describe("streamSessionChat", () => {
  it("yields incremental tokens and resolves with the final citations payload", async () => {
    const frames = [
      'event: token\ndata: {"text": "The revenue "}\n\n',
      'event: token\ndata: {"text": "was 100cr."}\n\n',
      'event: final\ndata: {"abstained": false, "citations": [{"chunk_id":"c1","source_class":"document","page_start":42,"page_end":42,"section":"Financials","section_path":"Financials","bbox":null,"excerpt":"Revenue 100cr","url":null}], "source_classes": ["document"], "tool_calls_used": 3, "budget_exceeded": false}\n\n',
      "event: done\ndata: {}\n\n",
    ];
    vi.spyOn(globalThis, "fetch").mockResolvedValue(sseResponse(frames));

    const tokens: string[] = [];
    const final = await streamSessionChat("sess-1", "What is revenue?", {
      onToken: (t) => tokens.push(t),
    });

    expect(tokens.join("")).toBe("The revenue was 100cr.");
    expect(final.abstained).toBe(false);
    expect(final.citations).toHaveLength(1);
    expect(final.citations[0]?.page_start).toBe(42);
    expect(final.source_classes).toEqual(["document"]);
    expect(final.tool_calls_used).toBe(3);
  });

  it("resolves an abstention (empty citations, abstained=true) cleanly", async () => {
    const frames = [
      'event: token\ndata: {"text": "I don\'t know."}\n\n',
      'event: final\ndata: {"abstained": true, "citations": [], "source_classes": [], "tool_calls_used": 1, "budget_exceeded": false}\n\n',
      "event: done\ndata: {}\n\n",
    ];
    vi.spyOn(globalThis, "fetch").mockResolvedValue(sseResponse(frames));

    const final = await streamSessionChat("sess-1", "Unknowable?", {});
    expect(final.abstained).toBe(true);
    expect(final.citations).toHaveLength(0);
  });

  it("throws a descriptive error on a non-2xx stream response", async () => {
    vi.spyOn(globalThis, "fetch").mockResolvedValue(
      new Response(JSON.stringify({ error: "session_not_found", detail: "gone" }), {
        status: 404,
        headers: { "Content-Type": "application/json" },
      }),
    );
    await expect(streamSessionChat("nope", "q", {})).rejects.toThrow("gone");
  });
});
