import { describe, expect, it, vi } from "vitest";
import { render, screen } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { SummaryView } from "./SummaryView";
import type { SummaryResponse } from "../api/types";

const summary: SummaryResponse = {
  doc_version: "v1",
  text: "The company operates in fintech.",
  citation_coverage: 0.92,
  cited_claims: [
    { text: "Revenue grew 30% YoY.", page: 118, section: "Financials", excerpt: "Revenue up 30%." },
  ],
  sections: [
    {
      title: "Risk Factors",
      text: "Material litigation is disclosed.",
      source_node_ids: ["n1"],
      cited_claims: [
        { text: "A tax dispute is pending.", page: 212, section: "Legal", excerpt: "Tax dispute." },
      ],
    },
  ],
};

describe("SummaryView", () => {
  it("renders the citation-coverage indicator", () => {
    render(<SummaryView summary={summary} onOpenCitation={vi.fn()} />);
    const coverage = screen.getByTestId("citation-coverage");
    expect(coverage).toHaveTextContent("92%");
    expect(coverage).toHaveClass("coverage-high");
  });

  it("opens the citation viewer with the claim's provenance when a claim citation is clicked", async () => {
    const onOpen = vi.fn();
    render(<SummaryView summary={summary} onOpenCitation={onOpen} />);

    await userEvent.click(screen.getByTitle(/Open source: p\.118/));

    expect(onOpen).toHaveBeenCalledTimes(1);
    const citation = onOpen.mock.calls[0]![0];
    expect(citation.source_class).toBe("document");
    expect(citation.page_start).toBe(118);
    expect(citation.section).toBe("Financials");
    expect(citation.excerpt).toBe("Revenue up 30%.");
  });

  it("renders section-level cited claims as clickable", () => {
    render(<SummaryView summary={summary} onOpenCitation={vi.fn()} />);
    expect(screen.getByText("A tax dispute is pending.")).toBeInTheDocument();
    expect(screen.getByTitle(/Open source: p\.212/)).toBeInTheDocument();
  });
});
