# ForgeAI — The Agent That Builds Agents

**Author:** Aditya Khatri

ForgeAI is an autonomous agent-factory system that takes a one-paragraph brief and a folder of documents (`PDF`, `CSV`, `TXT`, `MD`, `JSON`) and produces a working, tested, declarative agent definition with an honest quality report.

Instead of hand-crafting a single chatbot, ForgeAI interviews the requester, verifies document groundability, generates the agent definition, synthesizes a grounded evaluation set from the documents, scores answers with bias-controlled judging, applies targeted critic–optimizer fixes, and runs any produced definition in a generic Chat Runner (Streamlit UI and CLI).

---

## Architecture & Pipeline

```text
One-Paragraph Brief + Document Folder
   │
   ▼
1. Intake Interviewer (max 5 clarifying questions) ──▶ requirements.json
   │
   ▼
2. Groundability Guard (lexical screen + LLM audit) ─▶ groundability.json
   │  (blocks or narrows unsupported must-answer topics)
   ▼
3. Agent Generator (prompt, retrieval, tools, contract) ─▶ agent_definition.json
   │
   ▼
4. Eval Generator (20+ grounded cases: answerable / out_of_scope / edge) ─▶ eval_set.json
   │
   ▼
5. Judge (deterministic checks + 2-pass swapped-order LLM judge) ─▶ scorecards.json
   │
   ▼
6. Critic–Optimizer Loop (max 3 iterations, targeted patches only) ─▶ iteration_logs.json
   │
   ▼
7. Honest Quality Report (scorecards + what still fails & why) ─▶ report.md
   │
   ▼
8. Generic Chat Runner (Streamlit UI + CLI)
```

---

## Pipeline Diagram

```mermaid
flowchart TD
    A[Brief + Documents] --> B[1 Intake<br/>requirements.json]
    B --> C[2 Groundability guard<br/>groundability.json]
    C --> D[3 Agent generator<br/>agent_definition.json]
    D --> E[4 Eval generator<br/>20 cases: 15 / 4 / 1]
    E --> F[5 Judge<br/>rules + 2 swapped LLM passes]
    F --> G{Target score<br/>reached?}
    G -- No, rounds left --> H[6 Critic-optimizer<br/>targeted patch]
    H --> F
    G -- Yes / limit hit --> I[7 Honest report<br/>report.md]
    I --> J[8 Chat Runner + Evaluation page]

    subgraph RAG[RAG: answering one question]
      direction LR
      Q[Question] --> R1[Retrieve top-k chunks] --> R2[Optional tool] --> R3[Prompt + contract] --> R4[LLM answer with citations]
    end
    F -. each case uses .-> RAG
    J -. uses .-> RAG
```

## Core Requirements Coverage

| # | Requirement | Implementation |
|---|---|---|
| 1 | **Intake interviewer** — reads brief & docs, asks at most 5 clarifying questions, writes structured requirements (`scope`, `audience`, `tone`, `must_answer`, `must_refuse`) | [`forgeai/intake.py`](forgeai/intake.py), [`forgeai/prompts.py`](forgeai/prompts.py), [`forgeai/cli.py`](forgeai/cli.py), [`app.py`](app.py) |
| 2 | **Groundability guard** — flags unsupported topics at requirements stage and blocks or narrows scope before generation | `check_groundability()` and `narrow_scope()` in [`forgeai/intake.py`](forgeai/intake.py) |
| 3 | **Agent generator** — produces declarative definition: `system_prompt`, `retrieval` params, `tools` from registry, `output_contract`, `refusal_policy` | [`forgeai/generator.py`](forgeai/generator.py), [`forgeai/tools.py`](forgeai/tools.py) |
| 4 | **Eval generator** — auto-generates exactly 20 cases from documents (`15` answerable, `4` out_of_scope, `1` edge; no category exceeds its quota) and commits generation prompts | [`forgeai/eval_generator.py`](forgeai/eval_generator.py), `eval_generation.json` |
| 5 | **Judge** — independent LLM judge + deterministic fact, citation, contract, and refusal checks; defends against position bias (2 swapped-order passes) and verbosity bias (length truncation + length-irrelevant instruction) | [`forgeai/judge.py`](forgeai/judge.py) |
| 6 | **Critic–optimizer loop** — classifies failures (`retrieval_miss`, `prompt_defect`, `hallucination`, `wrong_refusal`), applies targeted fixes (max 3 iterations), logs `what`, `why`, `addressed_failures`, `score_before`, `score_after` | [`forgeai/optimizer.py`](forgeai/optimizer.py), [`forgeai/pipeline.py`](forgeai/pipeline.py) |
| 7 | **Honest reporting** — outputs agent definition, per-iteration scorecards, remaining failures with reasons, judge controls, budget usage, and unseen-case caveat | [`forgeai/report.py`](forgeai/report.py) |
| 8 | **Runnable product** — generic Chat Runner (Streamlit UI and CLI) that loads any generated `agent_definition.json` | [`forgeai/runner.py`](forgeai/runner.py), [`app.py`](app.py), [`forgeai/cli.py`](forgeai/cli.py) |
| 9 | **Two full demonstrations** — complete committed runs on two distinct domains | [`demos/hr_policy/`](demos/hr_policy/), [`demos/ship_spares/`](demos/ship_spares/) |

---

## Tool Registry

`forgeai/tools.py` provides four tools:
- `csv_lookup`: filters uploaded CSV rows by `column=value` pairs.
- `calculator`: safe AST-based arithmetic evaluator (no `eval`).
- `open_meteo`: keyless geocoding and weather forecast HTTP API.
- `current_date`: current UTC or IANA timezone date/time.

Tool attachment is validated against the brief, `must_answer` requirements, and document types. Topics listed in `must_refuse` (e.g., `"Weather forecasts"`) never trigger tool attachment.

---

## Committed Demonstration Results

Two full end-to-end runs are committed with all artifacts (`requirements.json`, `groundability.json`, `agent_definition.json`, `eval_set.json`, `eval_generation.json`, `iteration_logs.json`, `scorecards.json`, `remaining_failures.json`, `report.md`, `run.json`):

| Demo | Documents | Tools Attached | Groundability Guard | Eval Cases | Final Score | Passed Cases | Remaining Failures |
|---|---|---|---|---:|---:|---:|---|
| **HR Policy Assistant** (`demos/hr_policy`) | `code_of_conduct.pdf`, `shore_leave_policy.pdf`, `travel_expense_policy.pdf` | `none` | All 5 topics supported (`Blocking: False`) | 20 (`15` answerable, `4` out_of_scope, `1` edge) | **97.2%** | **20 / 20** | none (`remaining_failures.json` is empty) |
| **Ship-Spares Procurement Assistant** (`demos/ship_spares`) | `spares_catalogue.csv`, `supplier_a_terms.pdf`, `supplier_b_terms.pdf` | `csv_lookup`, `calculator` | All 6 topics supported (`Blocking: False`) | 20 (`15` answerable, `4` out_of_scope, `1` edge) | **93.0%** | **20 / 20** | none (`remaining_failures.json` is empty) |

Reproduce the committed demos offline:

```powershell
python scripts/make_demo_docs.py
python scripts/generate_demo.py hr_policy
python scripts/generate_demo.py ship_spares
```

---

## Setup & Usage

### 1. Install dependencies
```powershell
pip install -r requirements.txt
```

### 2. Configure `.env`
API keys are loaded automatically from `.env` (or environment variables) and are never exposed in the UI:
```env
GEMINI_API_KEY=your_gemini_key
GROQ_API_KEY=your_groq_key
FORGE_GEMINI_MODEL=gemini-3.5-flash-lite
FORGE_GROQ_MODEL=openai/gpt-oss-120b
FORGE_TARGET_SCORE=0.90
FORGE_MAX_ITERATIONS=2
FORGE_EVAL_COUNT=20
```

### 3. Run the Streamlit Web UI
```powershell
streamlit run app.py
```
The UI includes:
- **Factory**: brief + document upload, 5-question intake, human checkpoint, groundability guard, build/test/optimize loop, and a **Test Cases & Scores** viewer showing every case's question, answer, score, and judge reason.
- **Chat Runner**: load any generated or demo `agent_definition.json` and chat with it.
- **Artifacts & Demos**: inspect committed demos, view all test case scores, and download `.zip` artifact bundles.

### 4. Run via CLI
```powershell
python -m forgeai.cli run --brief "..." --docs "./my_docs" --output "./my_run"
python -m forgeai.cli run --brief "..." --docs "./my_docs" --output "./my_run" --unattended
python -m forgeai.cli chat --definition "./my_run/agent_definition.json" --docs "./my_docs" --question "..."
```

---

## Automated Tests

```powershell
pytest -v
```

All 20 tests in [`tests/test_core.py`](tests/test_core.py) verify safe calculation, tool inference, PDF/CSV ingestion, the exact 15/4/1 eval quota with grounding, refusal/hallucination judging, two-pass LLM judge averaging, targeted optimization patching, and full offline factory artifact generation.

---

## Deploying to Streamlit Community Cloud

1. Push this repository to a public or private GitHub repository (ensure `.env` stays gitignored via `.gitignore`).
2. Go to [share.streamlit.io](https://share.streamlit.io/), sign in with GitHub, and click **New app**.
3. Select your repository, branch, and main file path `app.py`.
4. Under **Advanced settings -> Secrets**, add:
   ```toml
   GEMINI_API_KEY = "your_gemini_key"
   GROQ_API_KEY = "your_groq_key"
   FORGE_GEMINI_MODEL = "gemini-3.5-flash-lite"
   FORGE_GROQ_MODEL = "openai/gpt-oss-120b"
   ```
5. Click **Deploy** to get your live `https://<app-name>.streamlit.app` URL.
