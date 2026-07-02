# RHP Document Intelligence — Frontend (M5.3)

React + Vite + TypeScript UI where analysts read cited summaries, chat over the
document (streamed), and click any citation to inspect its exact source.

## Views

- **Summary** — renders the executive summary (sections, cited claims, and a
  citation-coverage indicator). Every cited claim is clickable.
- **Chat** — multi-turn chat consuming the SSE stream
  (`POST /sessions/{id}/chat/stream`): incremental tokens then a terminal
  citations payload. An **abstention** ("I don't know") answer renders as a
  distinct, first-class state — never an error.
- **Citation viewer** — clicking any citation resolves it via
  `GET /sources/{ref}` and shows the source. When a page image + bbox are
  available it renders the page with the cited region highlighted; the current
  HTML-ingestion path has no page images, so it degrades gracefully to
  page/section/excerpt with the bbox region indicated. **Document and web
  sources are visually distinct** (badge + colour) and are never conflated.

## Setup

```bash
npm install
cp .env.example .env   # set VITE_API_BASE if the backend is not on :8000
```

## Scripts

```bash
npm run dev     # start the Vite dev server
npm run build   # type-check (tsc -b) + production build
npm test        # run the Vitest suite once
npm run lint    # ESLint
```

## Configuration

| Var | Default | Purpose |
|---|---|---|
| `VITE_API_BASE` | `http://localhost:8000` | Backend base URL |
| `VITE_DOC_ID` | `rhp` | Document the UI is bound to |
| `VITE_DOC_VERSION` | (from summary) | Optional explicit chat scope |

## Architecture notes

- `src/api/types.ts` mirrors the backend Pydantic contract field-for-field.
- `src/api/sse.ts` is a standalone, unit-tested SSE frame parser (the stream is
  a POST, so the browser `EventSource` cannot be used).
- `src/api/client.ts` holds typed endpoint functions and the streaming consumer.
