# ForgeAI — Explained Simply

## What is it?
You give it **a one-paragraph brief + some documents** (PDF/CSV/TXT). It builds a document-grounded chatbot ("agent"), tests it with auto-generated questions, fixes what fails, and gives you an honest report. "The agent that builds agents."

## The pipeline (what happens, in order)
| Step | What | File | Output |
|---|---|---|---|
| 1 Intake | LLM asks up to 5 clarifying questions, writes requirements | `forgeai/intake.py` | `requirements.json` |
| 2 Groundability | Checks the documents can actually answer the required topics; blocks/narrows the ones they can't | `forgeai/pipeline.py`, `retrieval.py` | `groundability.json` |
| 3 Generator | Builds the agent: system prompt, retrieval settings, tools, answer contract | `forgeai/generator.py`, `prompts.py` | `agent_definition.json` |
| 4 Eval generator | Makes 20 test questions from the docs: 15 answerable, 4 out-of-scope, 1 edge | `forgeai/eval_generator.py` | `eval_set.json` |
| 5 Judge | Scores each answer: deterministic checks (facts, citations, refusals) + LLM judge run twice with swapped order (cancels position bias) | `forgeai/judge.py` | `scorecards.json` |
| 6 Optimizer | Classifies failures (retrieval miss / prompt defect / hallucination / wrong refusal), patches the agent, re-tests; max 3 rounds | `forgeai/optimizer.py` | `iteration_logs.json` |
| 7 Report | Final scores + what still fails and why | `forgeai/report.py` | `report.md` |
| 8 Runner | Loads any `agent_definition.json` and chats with it | `forgeai/runner.py`, `app.py`, `cli.py` | — |

## Key files
- `app.py` — the Streamlit web UI (3 pages: **Factory**, **Chat Runner**, **Artifacts & Demos**). Top of file is the CSS theme.
- `forgeai/pipeline.py` — orchestrates everything (`prepare_context`, `run_factory`).
- `forgeai/providers.py` — LLM wrappers: Gemini, Groq, and a **MockProvider** (works with no API key) + token/time budget tracker.
- `forgeai/retrieval.py` — chunks documents and finds relevant chunks (no vector DB; lexical retrieval).
- `forgeai/tools.py` — 4 tools: `csv_lookup`, `calculator` (safe AST, no `eval`), `open_meteo` (weather), `current_date`.
- `forgeai/document_loader.py` — reads PDF/CSV/TXT/MD/JSON.
- `forgeai/models.py` — dataclasses (AgentDefinition, EvalCase, scorecards…).
- `demos/` — two finished example runs (HR policy, ship spares) with all artifacts.
- `tests/test_core.py` — unit tests (`pytest`).

## How to run
```powershell
pip install -r requirements.txt
python -m streamlit run app.py        # opens http://localhost:8501
```
No API keys? It still runs using the mock provider / the committed demos. For real LLMs create `.env`:
```env
GEMINI_API_KEY=...
GROQ_API_KEY=...
```

## Questions you may be asked
- **Why two judge passes?** Swapping order removes position bias; length truncation reduces verbosity bias.
- **Why not just one chatbot?** The system *verifies* the agent works (eval set + judge + fix loop) instead of trusting a prompt.
- **How do you stop hallucination?** Groundability guard, citation checks, out-of-scope refusal test cases.
- **Why a safe calculator?** AST-based evaluation avoids `eval()` code injection.

## UI change made (frontend only, logic untouched)
- Full redesign in `app.py`: dark "command-center" theme (lime + cyan on near-black grid), monospace headings.
- Sidebar removed -> **top navigation bar** (brand | Factory / Chat Runner / Artifacts & Demos | Settings popover holding models, sliders, token budget).
- Old hero card -> compact page header + **6-step pipeline stepper** that lights up as you progress.
- `.streamlit/config.toml` sets the dark base theme. Original file kept as `app.py.orig`.
