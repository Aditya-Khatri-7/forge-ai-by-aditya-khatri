# Learn: GitHub, Showcasing & the RAG Pipeline (ForgeAI by Aditya Khatri)

## Part 1 — GitHub, what is what
| Term | Meaning (with your project) |
|---|---|
| **Git** | Version-control tool on your PC. Saves snapshots of your project. |
| **GitHub** | Website that stores your Git project online so others can see it. |
| **Repository (repo)** | The project folder on GitHub: `Aditya-Khatri-7/forge-ai-by-aditya-khatri`. |
| **Commit** | One saved snapshot with a message ("Add Evaluation page"). You have 2. |
| **Branch** | A line of work. `main` is the default/official one. |
| **Push** | Upload your local commits to GitHub. |
| **Pull / Clone** | Download from GitHub (`git clone <url>` gets the whole project on any PC). |
| **README.md** | The front page of the repo. Examiners read this first. |
| **.gitignore** | List of files NOT uploaded (your `.env` with API keys!). |
| **Issues / Pull Requests** | Task tracker / proposal to merge changes. Optional for solo work. |
| **Release** | A named version (v1.0) people can download. |

Updating later:
```powershell
git add -A
git commit -m "what you changed"
git push
```

## Part 2 — What to show / upload for the showcase
**On GitHub (already there):** code (`forgeai/`, `app.py`), `README.md`, `requirements.txt`, `tests/`, both `demos/` with all artifacts, `SHOWCASE_GUIDE.md`, this file.
**Never upload:** `.env`, API keys.
**Worth adding before submitting:**
1. **Screenshots** of the app (Factory, Evaluation, Artifacts) → put in a `screenshots/` folder and embed in README.
2. A **2–3 min demo video** (screen recording) linked in README.
3. **Repo description + topics** (Settings → "About"): `rag`, `llm`, `streamlit`, `agents`, `evaluation`.
4. Optionally deploy free on **Streamlit Community Cloud** (keys go in *Secrets*, not in code) and put the live link in README.

**What to hand the evaluator:** GitHub link, live/app link or video, the assignment PDF requirement checklist (README's "Core Requirements Coverage" table), and the two demo reports (`demos/*/artifacts/report.md`).

**Live demo order:** pitch → Artifacts (score ring, tiles) → Evaluation (before/after) → Chat Runner (answer + refusal) → code tour → `pytest`.

## Part 2b — Frontend mein kaunse documents upload karne hain
**Factory page** par 2 cheezein chahiye: *brief* + *documents*.

**HR demo (easy):** upload karo `demos/hr_policy/documents/` ki 3 files: `code_of_conduct.pdf`, `shore_leave_policy.pdf`, `travel_expense_policy.pdf`. Brief = `demos/hr_policy/brief.txt` ka text.
**Ship-spares demo (tools wala):** `demos/ship_spares/documents/` ki 3 files: `spares_catalogue.csv`, `supplier_a_terms.pdf`, `supplier_b_terms.pdf`. Brief = `demos/ship_spares/brief.txt`.

| Page | Upload chahiye? |
|---|---|
| Factory | Haan, brief + documents (live run ke liye Gemini + Groq keys chahiye) |
| Chat Runner | Nahi, "Demo · hr_policy" chuno, documents auto-load |
| Evaluation | Nahi, agent chuno, stored/re-evaluate dekho |
| Artifacts & Demos | Nahi, sab pehle se committed hai |

## Part 3 — RAG pipeline in THIS project
RAG = **Retrieval-Augmented Generation**: look up facts first, then let the LLM write the answer *from those facts only*.

```
Documents (PDF/CSV/TXT)
  │ document_loader.py  → extract text
  ▼
Chunking (900 chars, 140 overlap)         ← pieces small enough to search
  ▼
Index (retrieval.py): for every chunk, the set of stemmed keywords + how rare each word is (IDF)
  ▼
Question comes in (runner.py → retrieve)
  ▼
Search: score each chunk
   score = sum(weight of query words found) / total weight
         + bonus if exact phrase appears
         + bonus if document name is mentioned
         + small bonus per matched word
   keep chunks ≥ threshold 0.12, take top_k = 5
  ▼
Context = "[SOURCE: file | chunk id | score] text…"
  ▼
(Optional) tool call: csv_lookup / calculator / weather / date
  ▼
Prompt = system prompt + context + tool result + output contract + refusal policy
  ▼
LLM (primary: Groq) writes answer with citations → AnswerResult
  ▼
Judge (secondary: Gemini) scores it
```
**Key terms here**
- **Lexical retrieval (keyword/TF-IDF style)**: matches words, not meaning. Simple, no vector DB. *Weakness:* synonyms ("holiday" vs "leave"). *Upgrade:* embeddings + vector search.
- **Stemming**: "approvals/approved" → same root so they match.
- **IDF**: rare words count more than common ones.
- **Chunk overlap**: 140 chars repeated so a sentence cut at a boundary isn't lost.
- **Score threshold**: if nothing scores ≥ 0.12 → "No relevant context found" → agent should refuse (this prevents hallucination).
- **Citations**: the agent must name `[SOURCE: …]`; the judge checks it.
- **Primary vs secondary model**: one writes answers, the *other* judges → independent grading.

## Part 4 — Whole project in one paragraph
Brief + documents → intake questions → groundability check → agent definition (prompt, retrieval settings, tools, contract) → 20 auto-made test questions (75% answerable, 20% out-of-scope, 5% edge) → run each through the RAG agent → judge (rules + 2 swapped-order LLM passes) → classify failures → patch agent (≤3 rounds) → honest report → chat runner/Evaluation page to inspect and re-evaluate.

## Part 5 — Be ready to say honestly
- Scores are on **generated** tests, not proof for unseen questions.
- Retrieval is keyword-based; embeddings would improve recall.
- Free API tiers are rate-limited; a token budget protects cost.
- The core pipeline came from the provided base project; your contribution is the UI redesign, Evaluation/Re-evaluation page, results visuals, branding, docs and deployment. (Say this plainly — it's the honest and safest answer if asked.)
