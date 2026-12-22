# ForgeAI — Showcase & Tech Guide (by Aditya Khatri)

## 1. The 30-second pitch
> "ForgeAI is an *agent factory*. You give it a paragraph describing the chatbot you want plus your documents. It interviews you, checks the documents can really answer the topics, builds the agent, **tests it with 20 auto-generated questions**, **fixes what fails**, and hands you an honest report. It's not a chatbot — it's a system that builds *and verifies* chatbots."

## 2. Demo script (5 minutes)
1. **Factory page** — show the 6-step pipeline bar. Explain it in one sentence.
2. **Artifacts & Demos** — open the HR demo: score ring (97%, 20/20), category bars, click *View all test case results* → green/red tiles. Say: "Every score is backed by a real test case; open one to see question, answer, judge reason."
3. **Evaluation page** — pick an agent: *Stored evaluation* (scores, tiles), *Eval question set* (the 20 tests), *Re-evaluate (live)* (re-run the judge, see Before vs After per case, download JSON).
4. **Chat Runner** — pick *Demo · hr_policy*, ask an in-scope question (shows sources) and an out-of-scope one (agent refuses). This proves grounding + refusal.
5. **Settings** — show target score, iterations, token budget ("cost control").
6. **Code tour** (1 min): `pipeline.py` (orchestrator), `judge.py`, `optimizer.py`.
7. **Tests**: run `pytest -v` → 20 passed.
8. **Honesty**: open `report.md` → "score is on the generated set only, not a claim of universal correctness".

## 3. What was done in this project (by you)
- Complete frontend redesign (dark command-center theme, top navigation, pipeline stepper, score ring, category bars, test-case tiles).
- Author/branding changed to Aditya Khatri; metadata `__author__`.
- Secrets handled via `.env` (gitignored).
- Layout fixes, responsive rules, GitHub push.
- Core logic (pipeline, judge, optimizer) untouched — it's what the assignment specifies.

## 4. Tech terms, plain English
| Term | Meaning |
|---|---|
| **LLM** | Large Language Model (Gemini, Llama). Predicts text; powers answers. |
| **Agent** | An LLM + instructions + documents + tools, packaged as a config. Here: `agent_definition.json`. |
| **Prompt / System prompt** | Instructions telling the LLM how to behave. |
| **RAG (Retrieval-Augmented Generation)** | Fetch relevant document chunks first, then let the LLM answer *using them* so it doesn't invent facts. |
| **Chunking** | Cutting documents into ~900-character pieces (with 140 overlap) so they can be searched. |
| **Retrieval / top_k** | Finding the best `k` (=5) chunks for a question. |
| **Grounded** | Answer is supported by the documents. |
| **Hallucination** | LLM confidently states something not in the documents. |
| **Groundability guard** | Pre-check that documents actually cover the required topics; blocks/narrows ones they don't. |
| **Re-evaluation** | Running the same eval questions again (after a change) and comparing before/after scores to prove improvement or catch regressions. |
| **Eval set** | Test questions with expected facts. Here 20: 15 answerable, 4 out-of-scope, 1 edge case. |
| **Out-of-scope** | Question the agent must *refuse* (not in documents). |
| **LLM-as-judge** | A second LLM scores answers. |
| **Position bias** | Judges favor whichever answer is shown first → fixed by running **two passes with swapped order**. |
| **Verbosity bias** | Judges favor longer answers → fixed by length truncation + instruction. |
| **Deterministic checks** | Plain code checks (fact present? citation present? correct refusal?) — no LLM needed. |
| **Critic–optimizer loop** | Classify failures → patch the agent (prompt/retrieval) → re-test; max 3 rounds. |
| **Failure types** | `retrieval_miss`, `prompt_defect`, `hallucination`, `wrong_refusal`. |
| **Tool** | A function the agent can call: `csv_lookup`, `calculator`, `open_meteo`, `current_date`. |
| **AST calculator** | Math evaluated by parsing the expression tree, never `eval()` → no code injection. |
| **Provider** | LLM backend: Gemini, Groq, or Mock (offline, for tests). |
| **Token** | Piece of text (~¾ word). Cost/limits are counted in tokens → **token budget**. |
| **Streamlit** | Python library that turns a script into a web app (`app.py`). |
| **Session state** | Streamlit's memory between clicks. |
| **CLI** | Command-line interface (`forgeai/cli.py`). |
| **Artifacts** | Output files of a run: requirements, groundability, agent definition, eval set, scorecards, report. |
| **`.env`** | Local file holding API keys; never committed to git. |
| **pytest** | Test runner; 20 unit tests. |

## 5. Likely questions & answers
- **Why not one big prompt?** No proof it works. ForgeAI measures quality and iterates.
- **How do you reduce hallucination?** Retrieval + citations + groundability guard + refusal test cases.
- **How is the judge fair?** Swapped-order double pass, length control, plus code-based checks.
- **Limits?** Score is on generated tests only; lexical retrieval (not embeddings); free-tier rate limits.
- **How would you improve it?** Embedding-based retrieval, more tools, human-labelled eval sets.

## 6. Run it
```powershell
pip install -r requirements.txt
# create .env with GEMINI_API_KEY=... and GROQ_API_KEY=...
python -m streamlit run app.py
pytest -v
```
