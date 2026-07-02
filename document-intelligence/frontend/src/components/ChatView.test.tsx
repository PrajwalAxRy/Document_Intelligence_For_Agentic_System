import { describe, expect, it, vi } from "vitest";
import { render, screen, waitFor } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { useState } from "react";
import { ChatView } from "./ChatView";
import type { StreamFn } from "./ChatView";
import { CitationViewer } from "./CitationViewer";
import type { ChatCitation, SourceResponse, StreamFinalPayload } from "../api/types";

/** A test harness wiring ChatView to a CitationViewer, mirroring App.tsx. */
function ChatHarness({
  stream,
  resolveSource,
}: {
  stream: StreamFn;
  resolveSource: (ref: string) => Promise<SourceResponse>;
}) {
  const [active, setActive] = useState<ChatCitation | null>(null);
  return (
    <>
      <ChatView stream={stream} onOpenCitation={setActive} />
      {active && (
        <CitationViewer
          citation={active}
          resolveSource={resolveSource}
          onClose={() => setActive(null)}
        />
      )}
    </>
  );
}

const docCitation: ChatCitation = {
  chunk_id: "chunk-42",
  source_class: "document",
  page_start: 42,
  page_end: 42,
  section: "Financials",
  section_path: "Financials",
  bbox: null,
  excerpt: "Revenue was 100cr.",
  url: null,
};

const webCitation: ChatCitation = {
  chunk_id: "web1",
  source_class: "web",
  page_start: null,
  page_end: null,
  section: null,
  section_path: null,
  bbox: null,
  excerpt: null,
  url: "https://example.com/filing",
};

describe("ChatView streaming", () => {
  it("assembles incremental tokens then renders the final citations", async () => {
    const final: StreamFinalPayload = {
      abstained: false,
      citations: [docCitation, webCitation],
      source_classes: ["document", "web"],
      tool_calls_used: 2,
      budget_exceeded: false,
    };
    // Emit the same token/token/final sequence the SSE stream would produce.
    const stream: StreamFn = vi.fn(async (_q, cbs) => {
      cbs.onToken?.("Revenue ");
      cbs.onToken?.("was 100cr.");
      return final;
    });

    render(<ChatHarness stream={stream} resolveSource={vi.fn()} />);

    await userEvent.type(screen.getByLabelText("Chat question"), "What is revenue?");
    await userEvent.click(screen.getByRole("button", { name: "Send" }));

    // Full assembled answer text is shown.
    await waitFor(() =>
      expect(screen.getByText("Revenue was 100cr.")).toBeInTheDocument(),
    );

    // Both citations render, and the source-class summary lists both classes.
    const list = await screen.findByTestId("citation-list");
    expect(list).toBeInTheDocument();
    const summary = screen.getByTestId("source-class-summary");
    expect(summary).toHaveTextContent("Document");
    expect(summary).toHaveTextContent("Web");
  });

  it("renders document vs web citations with visually distinct classes", async () => {
    const stream: StreamFn = vi.fn(async (_q, cbs) => {
      cbs.onToken?.("Answer.");
      const final: StreamFinalPayload = {
        abstained: false,
        citations: [docCitation, webCitation],
        source_classes: ["document", "web"],
        tool_calls_used: 1,
        budget_exceeded: false,
      };
      return final;
    });

    render(<ChatHarness stream={stream} resolveSource={vi.fn()} />);
    await userEvent.type(screen.getByLabelText("Chat question"), "q");
    await userEvent.click(screen.getByRole("button", { name: "Send" }));

    await screen.findByTestId("citation-list");
    const chips = screen.getAllByRole("button").filter((b) => b.classList.contains("citation-chip"));
    const doc = chips.find((c) => c.getAttribute("data-source-class") === "document");
    const web = chips.find((c) => c.getAttribute("data-source-class") === "web");

    expect(doc).toBeTruthy();
    expect(web).toBeTruthy();
    // Distinct CSS classes drive the distinct colours/badges.
    expect(doc).toHaveClass("source-document");
    expect(web).toHaveClass("source-web");
    expect(doc).not.toHaveClass("source-web");
    // The web chip surfaces its URL locator; the doc chip surfaces page/section.
    expect(web).toHaveTextContent("https://example.com/filing");
    expect(doc).toHaveTextContent("p.42");
  });

  it("clicking a citation opens the citation viewer with the correct source", async () => {
    const resolved: SourceResponse = {
      ref: "chunk-42",
      source_class: "document",
      doc_version: "v1",
      page_start: 42,
      page_end: 42,
      section: "Financials",
      section_path: "Financials",
      bbox: null,
      excerpt: "Revenue was 100cr.",
      url: null,
    };
    const resolveSource = vi.fn().mockResolvedValue(resolved);
    const stream: StreamFn = vi.fn(async (_q, cbs) => {
      cbs.onToken?.("Revenue was 100cr.");
      const final: StreamFinalPayload = {
        abstained: false,
        citations: [docCitation],
        source_classes: ["document"],
        tool_calls_used: 1,
        budget_exceeded: false,
      };
      return final;
    });

    render(<ChatHarness stream={stream} resolveSource={resolveSource} />);
    await userEvent.type(screen.getByLabelText("Chat question"), "q");
    await userEvent.click(screen.getByRole("button", { name: "Send" }));

    const chip = await screen.findByTitle(/Open source: p\.42/);
    await userEvent.click(chip);

    await waitFor(() => expect(resolveSource).toHaveBeenCalledWith("chunk-42"));
    expect(await screen.findByTestId("document-source-body")).toBeInTheDocument();
    expect(screen.getByTestId("source-page")).toHaveTextContent("42");
  });

  it("renders an abstention as a distinct first-class state, not an error", async () => {
    const stream: StreamFn = vi.fn(async (_q, cbs) => {
      cbs.onToken?.("I don't know — evidence does not support an answer.");
      const final: StreamFinalPayload = {
        abstained: true,
        citations: [],
        source_classes: [],
        tool_calls_used: 1,
        budget_exceeded: false,
      };
      return final;
    });

    render(<ChatHarness stream={stream} resolveSource={vi.fn()} />);
    await userEvent.type(screen.getByLabelText("Chat question"), "Unknowable?");
    await userEvent.click(screen.getByRole("button", { name: "Send" }));

    const abstention = await screen.findByText(/evidence does not support/i);
    expect(abstention).toHaveAttribute("data-testid", "abstention-text");

    // The turn is marked abstained and is NOT surfaced as an error (role=alert).
    const turn = abstention.closest(".chat-turn");
    expect(turn).toHaveAttribute("data-abstained", "true");
    expect(turn).toHaveClass("chat-abstention");
    expect(screen.getByText("I don't know")).toBeInTheDocument();
    expect(screen.queryByRole("alert")).not.toBeInTheDocument();
    // No citations are rendered for an abstention.
    expect(screen.queryByTestId("citation-list")).not.toBeInTheDocument();
  });
});
