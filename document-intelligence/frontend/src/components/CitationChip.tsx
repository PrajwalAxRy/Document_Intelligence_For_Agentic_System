// A clickable citation chip. Renders a source-class badge (document vs web —
// visually distinct via CSS class) and a short locator, and calls `onOpen` when
// activated so the parent can open the citation viewer panel.

import type { ChatCitation } from "../api/types";
import { citationLocator, sourceClassLabel, sourceClassName } from "./citations";

interface CitationChipProps {
  citation: ChatCitation;
  /** Sequential display index (1-based) shown as [n]. */
  index: number;
  onOpen: (citation: ChatCitation) => void;
}

export function CitationChip({ citation, index, onOpen }: CitationChipProps) {
  const scClass = sourceClassName(citation.source_class);
  return (
    <button
      type="button"
      className={`citation-chip ${scClass}`}
      onClick={() => onOpen(citation)}
      data-source-class={citation.source_class}
      title={`Open source: ${citationLocator(citation)}`}
    >
      <span className="citation-index">[{index}]</span>
      <span className={`source-badge ${scClass}`}>{sourceClassLabel(citation.source_class)}</span>
      <span className="citation-locator">{citationLocator(citation)}</span>
    </button>
  );
}
