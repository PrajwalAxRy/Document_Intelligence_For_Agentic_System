// Chat view (Part B): multi-turn chat that consumes the SSE stream, rendering
// incremental tokens and then the terminal citations. Abstention ("I don't
// know") is a first-class, clearly-distinguished UI state — rendered as a
// neutral, informative panel, never as an error/failure.

import { useCallback, useRef, useState } from "react";
import type { ChatCitation, SourceClass, StreamFinalPayload } from "../api/types";
import type { StreamCallbacks } from "../api/client";
import { CitationChip } from "./CitationChip";
import { sourceClassLabel } from "./citations";

/** A rendered chat turn (user or assistant). */
export interface ChatTurn {
  id: string;
  role: "user" | "assistant";
  text: string;
  /** True while an assistant turn is still streaming tokens. */
  streaming?: boolean;
  abstained?: boolean;
  citations?: ChatCitation[];
  sourceClasses?: SourceClass[];
  budgetExceeded?: boolean;
}

/** The streaming function contract (injected so tests supply a fake stream). */
export type StreamFn = (
  question: string,
  callbacks: StreamCallbacks,
) => Promise<StreamFinalPayload>;

interface ChatViewProps {
  /** Runs one streamed chat turn; yields tokens then resolves with citations. */
  stream: StreamFn;
  onOpenCitation: (citation: ChatCitation) => void;
}

let turnCounterSeed = 0;
function nextId(prefix: string): string {
  turnCounterSeed += 1;
  return `${prefix}-${turnCounterSeed}`;
}

export function ChatView({ stream, onOpenCitation }: ChatViewProps) {
  const [turns, setTurns] = useState<ChatTurn[]>([]);
  const [input, setInput] = useState("");
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const busyRef = useRef(false);

  const patchTurn = useCallback((id: string, patch: Partial<ChatTurn>) => {
    setTurns((prev) => prev.map((t) => (t.id === id ? { ...t, ...patch } : t)));
  }, []);

  const send = useCallback(async () => {
    const question = input.trim();
    if (!question || busyRef.current) return;

    const userTurn: ChatTurn = { id: nextId("user"), role: "user", text: question };
    const assistantId = nextId("assistant");
    const assistantTurn: ChatTurn = {
      id: assistantId,
      role: "assistant",
      text: "",
      streaming: true,
    };
    setTurns((prev) => [...prev, userTurn, assistantTurn]);
    setInput("");
    setError(null);
    setBusy(true);
    busyRef.current = true;

    let assembled = "";
    try {
      const final = await stream(question, {
        onToken: (text) => {
          assembled += text;
          patchTurn(assistantId, { text: assembled });
        },
      });
      patchTurn(assistantId, {
        text: assembled,
        streaming: false,
        abstained: final.abstained,
        citations: final.citations,
        sourceClasses: final.source_classes,
        budgetExceeded: final.budget_exceeded,
      });
    } catch (err: unknown) {
      const detail = err instanceof Error ? err.message : "Chat request failed.";
      setError(detail);
      // Surface the failure on the turn itself so partial text is not orphaned.
      patchTurn(assistantId, { streaming: false });
    } finally {
      setBusy(false);
      busyRef.current = false;
    }
  }, [input, stream, patchTurn]);

  const onSubmit = (e: React.FormEvent) => {
    e.preventDefault();
    void send();
  };

  return (
    <section className="chat-view" aria-label="Document chat">
      <div className="chat-transcript" data-testid="chat-transcript">
        {turns.map((turn) =>
          turn.role === "user" ? (
            <div key={turn.id} className="chat-turn chat-user" data-role="user">
              <p className="chat-bubble">{turn.text}</p>
            </div>
          ) : (
            <AssistantTurn key={turn.id} turn={turn} onOpenCitation={onOpenCitation} />
          ),
        )}
      </div>

      {error && (
        <p className="chat-error" role="alert">
          {error}
        </p>
      )}

      <form className="chat-input" onSubmit={onSubmit}>
        <input
          type="text"
          value={input}
          onChange={(e) => setInput(e.target.value)}
          placeholder="Ask a question about this document…"
          aria-label="Chat question"
          disabled={busy}
        />
        <button type="submit" disabled={busy || input.trim().length === 0}>
          {busy ? "Sending…" : "Send"}
        </button>
      </form>
    </section>
  );
}

function AssistantTurn({
  turn,
  onOpenCitation,
}: {
  turn: ChatTurn;
  onOpenCitation: (citation: ChatCitation) => void;
}) {
  if (turn.abstained) {
    return (
      <div
        className="chat-turn chat-assistant chat-abstention"
        data-role="assistant"
        data-abstained="true"
        role="status"
      >
        <span className="abstention-badge">I don&apos;t know</span>
        <p className="chat-bubble abstention-text" data-testid="abstention-text">
          {turn.text}
        </p>
        <p className="abstention-note">
          The retrieved evidence did not support a grounded answer. This is a valid
          outcome — no answer was fabricated.
        </p>
      </div>
    );
  }

  const sourceClasses = turn.sourceClasses ?? [];
  return (
    <div
      className="chat-turn chat-assistant"
      data-role="assistant"
      data-abstained="false"
    >
      <p className="chat-bubble">
        {turn.text}
        {turn.streaming && <span className="stream-cursor" aria-hidden="true">▋</span>}
      </p>

      {turn.budgetExceeded && (
        <p className="budget-warning" role="status">
          Tool-call budget was reached; the answer may be partial.
        </p>
      )}

      {!turn.streaming && sourceClasses.length > 0 && (
        <p className="source-class-summary" data-testid="source-class-summary">
          Sources:{" "}
          {sourceClasses.map((sc) => (
            <span key={sc} className={`source-badge source-${sc}`}>
              {sourceClassLabel(sc)}
            </span>
          ))}
        </p>
      )}

      {!turn.streaming && turn.citations && turn.citations.length > 0 && (
        <ul className="citation-list" data-testid="citation-list">
          {turn.citations.map((c, i) => (
            <li key={`${c.chunk_id}-${i}`}>
              <CitationChip citation={c} index={i + 1} onOpen={onOpenCitation} />
            </li>
          ))}
        </ul>
      )}
    </div>
  );
}
