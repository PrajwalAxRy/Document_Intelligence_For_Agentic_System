// Top-level app shell: tabs between the Summary view (Part A) and the Chat view
// (Part B), with a shared citation viewer panel opened by clicking any citation
// in either view. Data loading is guarded and degrades to clear status messages
// rather than crashing when the backend is unavailable.

import { useCallback, useEffect, useState } from "react";
import {
  ApiError,
  createSession,
  getSource,
  getSummary,
  streamSessionChat,
} from "./api/client";
import type { ChatCitation, SourceResponse, SummaryResponse } from "./api/types";
import type { StreamCallbacks } from "./api/client";
import { ChatView } from "./components/ChatView";
import { CitationViewer } from "./components/CitationViewer";
import { SummaryView } from "./components/SummaryView";
import "./App.css";

type Tab = "summary" | "chat";

// For this milestone the app targets a single ingested document; a fuller build
// would let the analyst pick from an ingested-document list. These identify the
// document the UI is bound to.
const DEFAULT_DOC_ID = import.meta.env.VITE_DOC_ID ?? "rhp";
const DEFAULT_DOC_VERSION = import.meta.env.VITE_DOC_VERSION ?? "";

export function App() {
  const [tab, setTab] = useState<Tab>("summary");
  const [summary, setSummary] = useState<SummaryResponse | null>(null);
  const [summaryError, setSummaryError] = useState<string | null>(null);
  const [sessionId, setSessionId] = useState<string | null>(null);
  const [sessionError, setSessionError] = useState<string | null>(null);
  const [activeCitation, setActiveCitation] = useState<ChatCitation | null>(null);

  const docVersion = summary?.doc_version || DEFAULT_DOC_VERSION;

  useEffect(() => {
    let cancelled = false;
    getSummary(DEFAULT_DOC_ID)
      .then((s) => {
        if (!cancelled) setSummary(s);
      })
      .catch((err: unknown) => {
        if (cancelled) return;
        setSummaryError(
          err instanceof ApiError ? err.message : "Could not load the summary.",
        );
      });
    return () => {
      cancelled = true;
    };
  }, []);

  // Lazily open a chat session when the analyst first switches to the chat tab.
  useEffect(() => {
    if (tab !== "chat" || sessionId || !docVersion) return;
    let cancelled = false;
    createSession(docVersion)
      .then((s) => {
        if (!cancelled) setSessionId(s.conversation_id);
      })
      .catch((err: unknown) => {
        if (cancelled) return;
        setSessionError(
          err instanceof ApiError ? err.message : "Could not start a chat session.",
        );
      });
    return () => {
      cancelled = true;
    };
  }, [tab, sessionId, docVersion]);

  const resolveSource = useCallback(
    (ref: string): Promise<SourceResponse> => getSource(ref),
    [],
  );

  const stream = useCallback(
    (question: string, callbacks: StreamCallbacks) => {
      if (!sessionId) {
        return Promise.reject(new Error("No active chat session."));
      }
      return streamSessionChat(sessionId, question, callbacks);
    },
    [sessionId],
  );

  return (
    <div className="app">
      <header className="app-header">
        <h1>RHP Document Intelligence</h1>
        <nav className="app-tabs" role="tablist">
          <button
            role="tab"
            aria-selected={tab === "summary"}
            className={tab === "summary" ? "active" : ""}
            onClick={() => setTab("summary")}
          >
            Summary
          </button>
          <button
            role="tab"
            aria-selected={tab === "chat"}
            className={tab === "chat" ? "active" : ""}
            onClick={() => setTab("chat")}
          >
            Chat
          </button>
        </nav>
      </header>

      <div className="app-body">
        <main className="app-main">
          {tab === "summary" &&
            (summary ? (
              <SummaryView summary={summary} onOpenCitation={setActiveCitation} />
            ) : summaryError ? (
              <p className="app-status" role="alert">
                {summaryError}
              </p>
            ) : (
              <p className="app-status">Loading summary…</p>
            ))}

          {tab === "chat" &&
            (sessionError ? (
              <p className="app-status" role="alert">
                {sessionError}
              </p>
            ) : sessionId ? (
              <ChatView stream={stream} onOpenCitation={setActiveCitation} />
            ) : (
              <p className="app-status">Starting chat session…</p>
            ))}
        </main>

        {activeCitation && (
          <CitationViewer
            citation={activeCitation}
            resolveSource={resolveSource}
            onClose={() => setActiveCitation(null)}
          />
        )}
      </div>
    </div>
  );
}

export default App;
