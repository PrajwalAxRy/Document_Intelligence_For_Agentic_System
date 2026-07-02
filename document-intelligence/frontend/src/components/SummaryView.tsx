// Summary view (Part A): renders an ExecutiveSummary — its sections, cited
// claims, and a citation-coverage indicator. Each cited claim is clickable and
// opens the citation viewer.
//
// Summary claims are document-sourced (page/section/excerpt); they are projected
// into the ChatCitation shape the viewer consumes so a single citation-viewer
// path serves both summary and chat.

import type { ChatCitation, SummaryClaim, SummaryResponse } from "../api/types";

interface SummaryViewProps {
  summary: SummaryResponse;
  onOpenCitation: (citation: ChatCitation) => void;
}

/** Project a summary claim into the ChatCitation the viewer consumes. */
function claimToCitation(claim: SummaryClaim, key: string): ChatCitation {
  return {
    chunk_id: key,
    source_class: "document",
    page_start: claim.page,
    page_end: claim.page,
    section: claim.section,
    section_path: claim.section,
    bbox: null,
    excerpt: claim.excerpt,
    url: null,
  };
}

/** A short label for a claim's source location. */
function claimLocator(claim: SummaryClaim): string {
  const parts: string[] = [];
  if (claim.page != null) parts.push(`p.${claim.page}`);
  if (claim.section) parts.push(claim.section);
  return parts.length > 0 ? parts.join(" · ") : "source";
}

function CitedClaim({
  claim,
  ckey,
  onOpenCitation,
}: {
  claim: SummaryClaim;
  ckey: string;
  onOpenCitation: (citation: ChatCitation) => void;
}) {
  const hasCitation = claim.page != null || claim.section != null || claim.excerpt != null;
  return (
    <li className="cited-claim">
      <span className="claim-text">{claim.text}</span>
      {hasCitation && (
        <button
          type="button"
          className="claim-citation source-document"
          onClick={() => onOpenCitation(claimToCitation(claim, ckey))}
          data-source-class="document"
          title={`Open source: ${claimLocator(claim)}`}
        >
          {claimLocator(claim)}
        </button>
      )}
    </li>
  );
}

export function SummaryView({ summary, onOpenCitation }: SummaryViewProps) {
  const coveragePct = Math.round(summary.citation_coverage * 100);
  const coverageLevel =
    summary.citation_coverage >= 0.9
      ? "high"
      : summary.citation_coverage >= 0.6
        ? "medium"
        : "low";

  return (
    <section className="summary-view" aria-label="Executive summary">
      <header className="summary-header">
        <h2>Executive Summary</h2>
        <span
          className={`coverage-indicator coverage-${coverageLevel}`}
          data-testid="citation-coverage"
          title="Share of substantive claims that carry a citation"
        >
          Citation coverage: {coveragePct}%
        </span>
      </header>

      <p className="summary-overview">{summary.text}</p>

      {summary.cited_claims.length > 0 && (
        <div className="summary-claims">
          <h3>Key cited claims</h3>
          <ul>
            {summary.cited_claims.map((claim, i) => (
              <CitedClaim
                key={`top-${i}`}
                ckey={`top-${i}`}
                claim={claim}
                onOpenCitation={onOpenCitation}
              />
            ))}
          </ul>
        </div>
      )}

      {summary.sections.map((section, si) => (
        <article className="summary-section" key={`section-${si}`}>
          <h3>{section.title}</h3>
          <p>{section.text}</p>
          {section.cited_claims.length > 0 && (
            <ul className="summary-claims">
              {section.cited_claims.map((claim, ci) => (
                <CitedClaim
                  key={`s${si}-c${ci}`}
                  ckey={`s${si}-c${ci}`}
                  claim={claim}
                  onOpenCitation={onOpenCitation}
                />
              ))}
            </ul>
          )}
        </article>
      ))}
    </section>
  );
}
