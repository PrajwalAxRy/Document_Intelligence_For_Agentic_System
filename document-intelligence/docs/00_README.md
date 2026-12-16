# Documentation Index

The front door to all documentation for the **RHP Document Intelligence System**. Two sets
live here: a **beginner learning suite** (01–06, read in order) and the **architecture-decision
docs** the suite links into as deep references.

> **New here? Read [01 · Conceptual Foundations](01_CONCEPTUAL_FOUNDATIONS_AND_RAG_THEORY.md)
> first.** It includes an important reality check: this repo is a production-grade RAG system
> architected *around* a swappable OCR seam, with **Mistral OCR as the designed-but-deferred
> parser** — today it ships an HTML/text parser. The docs flag `[SHIPS TODAY]` vs
> `[DESIGNED / DEFERRED]` throughout.

---

## 📚 Beginner learning suite (read in order)

| # | Document | What you'll learn | Best for |
|---|----------|-------------------|----------|
| 01 | [Conceptual Foundations & RAG Theory](01_CONCEPTUAL_FOUNDATIONS_AND_RAG_THEORY.md) | What RAG is, why parsing is the "garbage in, garbage out" layer, core concepts, Mistral OCR deep dive, glossary | Total beginners |
| 02 | [Design Choices & Alternatives](02_THEORY_DESIGN_CHOICES_AND_ALTERNATIVES.md) | *Why* it's built this way; Mistral OCR vs. PyPDF/Unstructured/LlamaIndex/Marker/LayoutLM; trade-offs & roadmap | Understanding decisions |
| 03 | [Repository Architecture & Data Flow](03_REPOSITORY_ARCHITECTURE_AND_DATA_FLOW.md) | The layered pipeline, a Mermaid flowchart of the full document→answer path, config reference | The big picture |
| 04 | [File-by-File Explorer](04_FILE_BY_FILE_EXPLORER.md) | Every source file, its job, and its dependencies | Finding your way around |
| 05 | [Hot Functions & Code Deep Dive](05_HOT_FUNCTIONS_AND_CODE_DEEP_DIVE.md) | The ~13 functions that drive the system, line by line, with edge cases | Reading the code |
| 06 | [Onboarding, Debugging & Hands-On](06_ONBOARDING_DEBUGGING_AND_HANDS_ON_GUIDE.md) | Setup, breakpoints, 3 hands-on exercises | Getting productive |

**Suggested path:** 01 → 02 → 03 for the mental model, then 04/05 as reference while you read
code, and 06 when you're ready to run and modify things.

---

## 🏛️ Architecture-decision docs (deep references)

These predate the beginner suite and capture specific decisions in the authors' own words. The
suite links into them where relevant.

| Document | Topic |
|----------|-------|
| [embedding_selection.md](embedding_selection.md) | General-purpose vs. domain-specific embedding model choice |
| [eval_thresholds.md](eval_thresholds.md) | The exact quality floors the CI gate enforces, and why |
| [judge_calibration.md](judge_calibration.md) | Keeping the LLM-as-judge panel honest against human labels |
| [data_handling.md](data_handling.md) | Confidentiality, PII, redaction (RHPs are MNPI) |
| [redteam.md](redteam.md) | Adversarial testing of the guardrails |
| [runbook.md](runbook.md) | Operating the system |

---

## 🔎 Quick lookups

- **"What is a token / embedding / chunk / abstention?"** →
  [01 · Glossary](01_CONCEPTUAL_FOUNDATIONS_AND_RAG_THEORY.md#9-beginner-friendly-glossary)
- **"Where's the Mistral OCR code?"** →
  [01 · Reality check](01_CONCEPTUAL_FOUNDATIONS_AND_RAG_THEORY.md#️-important-reality-check-before-you-begin)
  and [05 · the OCR seam](05_HOT_FUNCTIONS_AND_CODE_DEEP_DIVE.md#hot-function-1-get_parser--resolve_parser_by_name)
- **"How does an answer avoid hallucinating?"** →
  [05 · `ground_answer`](05_HOT_FUNCTIONS_AND_CODE_DEEP_DIVE.md#hot-function-9-ground_answer)
- **"How do I run the tests?"** →
  [06 · Setup](06_ONBOARDING_DEBUGGING_AND_HANDS_ON_GUIDE.md#23-running-the-tests-the-important-part)
- **"What does file X do?"** → [04 · File-by-File Explorer](04_FILE_BY_FILE_EXPLORER.md)

---

*For running the system, building, and the full command reference, see the root
[`README.md`](../README.md).*
