# User Action Items

Things you need to do before the next phase can start. Check off each item when done.

---

## Before Phase 1 (Parsing & Ingestion)

- [ ] **Review and sign off the golden set**
  Open `eval/golden/seed_v0.1.json` and scan the 17 labeled items.
  Check that questions, expected answers, and source spans look correct.
  Tell Claude to fix anything that looks wrong, then confirm sign-off.

- [ ] **Create your `.env` file**
  ```bash
  cp .env.example .env
  # fill in your API keys
  ```
  Minimum keys needed for Phase 1:

  | Key | Used for |
  |---|---|
  | `ANTHROPIC_API_KEY` | App startup (required) |
  | `MISTRAL_API_KEY` | Milestone 1.2 — primary OCR parser |
  | `POSTGRES_DSN` | Milestone 1.1 — document/version storage |

- [ ] **Verify CI is green**
  Visit https://github.com/PrajwalAxRy/document-intelligence/actions
  Confirm the last pushed commit shows a green check.

- [ ] **Ensure Docker is running**
  Required for Postgres (Milestone 1.1) and Qdrant (Phase 3).
  ```bash
  docker info
  ```

---

## Before Phase 3 (Indexing & Retrieval)

- [ ] **Add new API keys to `.env`**

  | Key | Used for |
  |---|---|
  | `OPENAI_API_KEY` | Embeddings — `text-embedding-3-large` |
  | `COHERE_API_KEY` | Reranker — Cohere Rerank 3.5 |

- [ ] **Confirm Docker is running**
  Phase 3 spins up Qdrant + Postgres via docker-compose.
  ```bash
  docker info
  ```

- [ ] **Sign off the golden set (if not done before Phase 1)**
  The eval runner starts scoring real retrieval results in Phase 3.
  Open `eval/golden/seed_v0.1.json`, review all 17 items, and confirm sign-off.
  This gate must pass before retrieval metrics mean anything.

- [ ] **Verify CI is still green after Phase 2**
  Visit https://github.com/PrajwalAxRy/document-intelligence/actions
  Confirm the latest commit (Phase 2) shows a green check.

---

## Recurring (before each phase)

- [ ] Add any new API keys to `.env` as new providers are integrated (Cohere for Phase 3, etc.)
- [ ] Review new golden-set items added by Claude before sign-off
