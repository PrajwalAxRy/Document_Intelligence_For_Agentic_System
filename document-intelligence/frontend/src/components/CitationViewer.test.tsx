import { describe, expect, it, vi } from "vitest";
import { render, screen, waitFor } from "@testing-library/react";
import { CitationViewer, PageImageWithHighlight } from "./CitationViewer";
import type { ChatCitation, SourceResponse } from "../api/types";

const docCitation: ChatCitation = {
  chunk_id: "chunk-212",
  source_class: "document",
  page_start: 212,
  page_end: 212,
  section: "Risk Factors",
  section_path: "Risk Factors > Legal",
  bbox: [0.1, 0.2, 0.5, 0.6],
  excerpt: "The company faces material litigation.",
  url: null,
};

const webCitation: ChatCitation = {
  chunk_id: "abc123",
  source_class: "web",
  page_start: null,
  page_end: null,
  section: null,
  section_path: null,
  bbox: null,
  excerpt: "SEBI circular summary.",
  url: "https://sebi.gov.in/circular/123",
};

describe("CitationViewer", () => {
  it("resolves and shows the correct document source when a citation is opened", async () => {
    const resolved: SourceResponse = {
      ref: "chunk-212",
      source_class: "document",
      doc_version: "v1",
      page_start: 212,
      page_end: 212,
      section: "Risk Factors",
      section_path: "Risk Factors > Legal",
      bbox: [0.1, 0.2, 0.5, 0.6],
      excerpt: "The company faces material litigation.",
      url: null,
    };
    const resolveSource = vi.fn().mockResolvedValue(resolved);

    render(
      <CitationViewer citation={docCitation} resolveSource={resolveSource} onClose={() => {}} />,
    );

    await waitFor(() => expect(screen.getByTestId("document-source-body")).toBeInTheDocument());
    // The resolver was asked for this exact ref.
    expect(resolveSource).toHaveBeenCalledWith("chunk-212");
    expect(screen.getByTestId("source-page")).toHaveTextContent("212");
    expect(screen.getByTestId("source-section")).toHaveTextContent("Risk Factors > Legal");
    expect(screen.getByTestId("source-ref")).toHaveTextContent("chunk-212");
    // No page image available → graceful bbox placeholder with excerpt.
    expect(screen.getByTestId("bbox-placeholder")).toBeInTheDocument();
    expect(screen.getByTestId("source-excerpt")).toHaveTextContent("material litigation");
    expect(screen.queryByTestId("page-image")).not.toBeInTheDocument();
  });

  it("renders a web source distinctly (web ref, URL, distinct class) — never as a document", async () => {
    const resolved: SourceResponse = {
      ref: "web-abc123",
      source_class: "web",
      doc_version: null,
      page_start: null,
      page_end: null,
      section: null,
      section_path: null,
      bbox: null,
      excerpt: null,
      url: null,
    };
    const resolveSource = vi.fn().mockResolvedValue(resolved);

    const { container } = render(
      <CitationViewer citation={webCitation} resolveSource={resolveSource} onClose={() => {}} />,
    );

    // Web citations resolve via a `web-` prefixed ref.
    await waitFor(() => expect(resolveSource).toHaveBeenCalledWith("web-abc123"));
    await waitFor(() => expect(screen.getByTestId("web-source-body")).toBeInTheDocument());

    // The distinct source class is applied and the URL (from the citation) shows.
    const panel = container.querySelector(".citation-viewer");
    expect(panel).toHaveAttribute("data-source-class", "web");
    expect(panel).toHaveClass("source-web");
    expect(screen.getByText("https://sebi.gov.in/circular/123")).toBeInTheDocument();

    // It must NOT be rendered as a document source.
    expect(screen.queryByTestId("document-source-body")).not.toBeInTheDocument();
  });

  it("renders a page image with a positioned bbox highlight when both are available", () => {
    render(<PageImageWithHighlight imageUrl="/pages/212.png" bbox={[0.1, 0.2, 0.5, 0.6]} />);

    const img = screen.getByRole("img", { name: /cited source page/i });
    expect(img).toHaveAttribute("src", "/pages/212.png");

    const highlight = screen.getByTestId("bbox-highlight");
    // bbox [x0,y0,x1,y1]=[0.1,0.2,0.5,0.6] → left 10%, top 20%, width 40%, height 40%.
    expect(highlight.style.left).toBe("10%");
    expect(highlight.style.top).toBe("20%");
    expect(highlight.style.width).toBe("40%");
    expect(highlight.style.height).toBe("40%");
  });
});
