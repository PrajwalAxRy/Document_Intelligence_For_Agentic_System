// The citation viewer panel: click a citation → resolve it via GET /sources/{ref}
// → show the exact source.
//
// Rendering rules (per M5.3 DoD):
//   - Document source: if a page image URL AND a bbox are available, render the
//     page image with the cited region highlighted. The current HTML-ingestion
//     path has NO page images, so we must degrade gracefully: show page number,
//     section, and excerpt, with the bbox region indicated as a placeholder box.
//     Never crash, never fabricate an image.
//   - Web source: show the URL as a distinct, separately-styled web source (a
//     document location is never invented for a web citation).

import { useEffect, useState } from "react";
import { ApiError } from "../api/client";
import type { ChatCitation, SourceResponse } from "../api/types";
import { sourceClassLabel, sourceClassName } from "./citations";

interface CitationViewerProps {
  /** The citation to display, or null when the panel is closed. */
  citation: ChatCitation | null;
  /** Resolver for the source ref (injected so tests mock the sources API). */
  resolveSource: (ref: string) => Promise<SourceResponse>;
  onClose: () => void;
}

/** Reference used to resolve a citation: web citations use a `web-` ref. */
function refForCitation(c: ChatCitation): string {
  return c.source_class === "web" ? `web-${c.chunk_id}` : c.chunk_id;
}

/** The page-image URL for a resolved document source, if the backend has one. */
function pageImageUrl(_source: SourceResponse): string | null {
  // The current backend (HTML ingestion) does not expose page images. This hook
  // is where a real page-image URL would be threaded once the backend serves
  // them; until then we deliberately return null and render the graceful
  // fallback rather than fabricate an image.
  return null;
}

export function CitationViewer({ citation, resolveSource, onClose }: CitationViewerProps) {
  const [source, setSource] = useState<SourceResponse | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [loading, setLoading] = useState(false);

  useEffect(() => {
    if (!citation) {
      setSource(null);
      setError(null);
      return;
    }
    let cancelled = false;
    setLoading(true);
    setError(null);
    setSource(null);
    resolveSource(refForCitation(citation))
      .then((resolved) => {
        if (!cancelled) setSource(resolved);
      })
      .catch((err: unknown) => {
        if (cancelled) return;
        const detail =
          err instanceof ApiError ? err.message : "Could not resolve this source.";
        setError(detail);
      })
      .finally(() => {
        if (!cancelled) setLoading(false);
      });
    return () => {
      cancelled = true;
    };
  }, [citation, resolveSource]);

  if (!citation) return null;

  const scClass = sourceClassName(citation.source_class);

  return (
    <aside
      className={`citation-viewer ${scClass}`}
      role="complementary"
      aria-label="Citation source viewer"
      data-source-class={citation.source_class}
    >
      <header className="viewer-header">
        <span className={`source-badge ${scClass}`}>
          {sourceClassLabel(citation.source_class)} source
        </span>
        <button type="button" className="viewer-close" onClick={onClose} aria-label="Close source panel">
          ×
        </button>
      </header>

      {loading && <p className="viewer-status">Resolving source…</p>}
      {error && (
        <p className="viewer-error" role="alert">
          {error}
        </p>
      )}

      {source && <SourceBody citation={citation} source={source} />}
    </aside>
  );
}

function SourceBody({
  citation,
  source,
}: {
  citation: ChatCitation;
  source: SourceResponse;
}) {
  if (source.source_class === "web") {
    return <WebSourceBody citation={citation} source={source} />;
  }
  return <DocumentSourceBody citation={citation} source={source} />;
}

function WebSourceBody({
  citation,
  source,
}: {
  citation: ChatCitation;
  source: SourceResponse;
}) {
  // Prefer the resolved URL; fall back to the URL carried on the citation.
  const url = source.url ?? citation.url;
  return (
    <div className="viewer-body web-source-body" data-testid="web-source-body">
      <p className="viewer-note">
        This is a <strong>web source</strong>, distinct from the document. It does not
        override document facts.
      </p>
      {url ? (
        <a className="web-source-link" href={url} target="_blank" rel="noreferrer noopener">
          {url}
        </a>
      ) : (
        <p className="viewer-status">No URL was supplied for this web citation.</p>
      )}
      {citation.excerpt && <blockquote className="viewer-excerpt">{citation.excerpt}</blockquote>}
    </div>
  );
}

function DocumentSourceBody({
  citation,
  source,
}: {
  citation: ChatCitation;
  source: SourceResponse;
}) {
  const bbox = source.bbox ?? citation.bbox;
  const excerpt = source.excerpt ?? citation.excerpt;
  const imageUrl = pageImageUrl(source);

  return (
    <div className="viewer-body document-source-body" data-testid="document-source-body">
      <dl className="source-meta">
        {source.page_start != null && (
          <>
            <dt>Page</dt>
            <dd data-testid="source-page">
              {source.page_end != null && source.page_end !== source.page_start
                ? `${source.page_start}–${source.page_end}`
                : source.page_start}
            </dd>
          </>
        )}
        {source.section && (
          <>
            <dt>Section</dt>
            <dd data-testid="source-section">{source.section_path ?? source.section}</dd>
          </>
        )}
        <dt>Reference</dt>
        <dd data-testid="source-ref">{source.ref}</dd>
      </dl>

      {imageUrl && bbox ? (
        <PageImageWithHighlight imageUrl={imageUrl} bbox={bbox} />
      ) : (
        <BboxPlaceholder bbox={bbox} excerpt={excerpt} />
      )}
    </div>
  );
}

/** Renders the page image with the cited bbox region highlighted. */
export function PageImageWithHighlight({ imageUrl, bbox }: { imageUrl: string; bbox: number[] }) {
  // bbox is [x0, y0, x1, y1] in normalized (0..1) page coordinates.
  const [x0, y0, x1, y1] = bbox;
  const style: React.CSSProperties = {
    left: `${(x0 ?? 0) * 100}%`,
    top: `${(y0 ?? 0) * 100}%`,
    width: `${Math.max(0, (x1 ?? 0) - (x0 ?? 0)) * 100}%`,
    height: `${Math.max(0, (y1 ?? 0) - (y0 ?? 0)) * 100}%`,
  };
  return (
    <div className="page-image-wrap" data-testid="page-image">
      <img className="page-image" src={imageUrl} alt="Cited source page" />
      <div className="bbox-highlight" style={style} data-testid="bbox-highlight" />
    </div>
  );
}

/**
 * Graceful fallback when no page image is available (current HTML ingestion).
 * Shows the excerpt and indicates the bbox region with a placeholder box —
 * never fabricates an image.
 */
function BboxPlaceholder({ bbox, excerpt }: { bbox: number[] | null; excerpt: string | null }) {
  return (
    <div className="bbox-placeholder" data-testid="bbox-placeholder">
      <p className="viewer-note">
        No page image is available for this document. Showing the cited text and
        region below.
      </p>
      {excerpt ? (
        <blockquote className="viewer-excerpt" data-testid="source-excerpt">
          {excerpt}
        </blockquote>
      ) : (
        <p className="viewer-status">No excerpt was captured for this citation.</p>
      )}
      {bbox && (
        <p className="bbox-coords" data-testid="bbox-coords">
          Region (normalized): [{bbox.map((n) => n.toFixed(3)).join(", ")}]
        </p>
      )}
    </div>
  );
}
