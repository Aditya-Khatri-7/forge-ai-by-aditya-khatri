# ForgeAI — Complete Study Guide (Aditya Khatri)
*Ek hi doc mein: project samajhna, showcase karna, aur interview tackle karna.*

---
## 1. Project ek line mein
**ForgeAI = "agent that builds agents".** Tum ek paragraph (brief) + documents do. Woh ek document-based chatbot (agent) banata hai, **khud test karta hai (20 questions)**, **jo fail ho use fix karta hai**, aur **honest report** deta hai.

**Problem jo solve karta hai:** normally chatbot ek prompt likh ke bana dete hain aur pata nahi chalta woh sahi hai ya nahi. ForgeAI *measure* karta hai.

## 2. Poori pipeline (8 steps)
| # | Step | Kya hota hai | File | Output |
|---|---|---|---|---|
| 1 | Intake | Max 5 sawaal puchta hai, requirements likhta hai | `intake.py` | requirements.json |
| 2 | Groundability guard | Check: kya documents required topics cover karte hain? | `pipeline.py`, `retrieval.py` | groundability.json |
| 3 | Generator | Agent banata hai: system prompt, retrieval settings, tools, refusal policy | `generator.py`, `prompts.py` | agent_definition.json |
| 4 | Eval generator | 20 test questions: 15 answerable, 4 out-of-scope, 1 edge | `eval_generator.py` | eval_set.json |
| 5 | Judge | Har answer score: code checks + LLM judge 2 baar (order swap) | `judge.py` | scorecards.json |
| 6 | Optimizer | Failures classify karke targeted fix, max 3 rounds | `optimizer.py` | iteration_logs.json |
| 7 | Report | Final scores + jo abhi fail hai aur kyun | `report.py` | report.md |
| 8 | Runner | Koi bhi agent_definition.json load karke chat | `runner.py`, `app.py` | — |

**Loop:** 5 Judge → 6 Optimize → 5 Judge… jab tak target score (90%) ya 3 rounds ya token budget khatam.

## 3. RAG ek question ke liye kaise chalta hai
1. Documents → text nikalo (`document_loader.py`)
2. **Chunking:** 900 characters ke tukde, 140 overlap
3. **Index:** har chunk ke keywords (stemmed) + kaun sa word rare hai (IDF)
4. Question aaya → har chunk ko score: matched words ka weight, exact phrase bonus, doc-name bonus
5. Score ≥ 0.12 wale chunks, top **5** (top_k)
6. Context banta hai: `[SOURCE: file | chunk | score] text`
7. (Optional) Tool: csv_lookup / calculator / open_meteo / current_date
8. Prompt = system prompt + context + tool result + output contract + refusal policy
9. **Primary LLM (Groq)** answer likhta hai with citations
10. **Secondary LLM (Gemini)** judge karta hai (alag model = independent grading)

Agar koi chunk threshold cross na kare → "No relevant context" → agent ko refuse karna hai (hallucination se bachav).

## 4. Frontend (tumhara kaam)
- Dark "command-center" theme, **top navigation** (Factory / Evaluation / Chat Runner / Artifacts & Demos / Settings)
- Pipeline stepper (6 boxes jo progress ke saath light up hote hain)
- Score ring + category bars + pass/fail tiles
- **Evaluation page:** Stored evaluation, Eval question set, **Re-evaluate (live)** with Before vs After comparison
- Pipeline + RAG diagram (Artifacts page aur README mein)
- Files: `app.py` (UI + CSS), `.streamlit/config.toml` (dark theme)

## 5. Kaunse documents upload karne hain
**Factory page = brief + documents.**
- **HR demo:** `demos/hr_policy/documents/` ki 3 PDFs (code_of_conduct, shore_leave_policy, travel_expense_policy) + `demos/hr_policy/brief.txt` ka text.
- **Ship spares demo:** `demos/ship_spares/documents/` (spares_catalogue.csv, supplier_a_terms.pdf, supplier_b_terms.pdf) + `brief.txt`.
- **Chat Runner / Evaluation / Artifacts:** upload nahi karna, demo select karo.
- Live Factory run ke liye `.env` mein `GEMINI_API_KEY` **aur** `GROQ_API_KEY` dono chahiye.

## 5b. Frontend ke har button / control ka matlab

### Top bar (har page par)
| Control | Kya karta hai |
|---|---|
| **Factory** | Naya agent banane ka page (brief + documents) |
| **Evaluation** | Kisi bhi agent ke scores dekho, dobara evaluate karo, before/after compare |
| **Chat Runner** | Bane hue agent se chat karo |
| **Artifacts & Demos** | Pipeline diagram + 2 committed demo runs, reports, zip download |
| **Settings** (popover) | Models aur run limits (neeche) |

### Settings popover
| Control | Matlab |
|---|---|
| Groq model / Gemini model | Kaunsa LLM use ho (Groq = answers, Gemini = judge) |
| Groq / Gemini ready-missing badge | API key mili ya nahi (`.env` se) |
| **Pass target** (0.50-1.00, default 0.90) | Itna score aane par optimizer ruk jata hai |
| **Max optimization iterations** (1-3) | Maximum kitne fix rounds |
| **Generated eval cases** (20-40) | Kitne test questions banne chahiye |
| **Token budget** | Total token limit; cost aur infinite loop se bachav |

### Factory page
| Control | Kya karta hai |
|---|---|
| **Agent brief** (text box) | Ek paragraph: kaisa assistant chahiye |
| **Document folder** (uploader) | PDF/CSV/TXT/MD/JSON files jinse agent answer dega |
| **Interview & draft requirements** (Step 1) | LLM max 5 sawaal puchta aur requirements + groundability check banata hai |
| **Approve requirements before generation** (checkbox) | ON = tum review karke aage badho (human checkpoint); OFF = unattended |
| **Clarifying questions** (text boxes) | Tumhare jawab; khali chodo to conservative default |
| **Save answers & re-audit** | Jawab daalke requirements aur groundability dobara check |
| **Build, test & optimize agent** (green) | Poori factory: generate, 20 evals, judge, optimize loop, report |
| **Narrow unsupported topics & continue** | Sirf tab dikhta jab documents kuch topics cover nahi karte; wo topics hata ke agent ko unhe refuse karne ko kehta |
| **Run end-to-end unattended** | Bina rukke poora run, koi checkpoint nahi |
| Results tabs: Test Cases & Scores / Agent / Eval Config & Prompts / Failures / Changes / Full report | Scores, agent JSON + system prompt, eval prompts, bache fail cases, optimizer ke changes, poori report |

### Evaluation page
| Control | Kya karta hai |
|---|---|
| **Agent to evaluate** (dropdown) | Demo ya "Latest factory run" chuno |
| Tab **Stored evaluation** | Pehle se saved scores, tiles, per-case reasons |
| Tab **Eval question set** | Wo 20 test questions, category, must-refuse, key facts |
| Tab **Re-evaluate (live)** | Same tests live dobara chalao |
| Cases multiselect / "first N" slider | Kaunse cases dobara chalane (kam = kam tokens) |
| **Re-evaluate now** (green) | Agent se jawab + judge scoring dobara, phir Before vs After table |
| **Download re-evaluation JSON** | Naye result ki file save |

### Chat Runner page
| Control | Kya karta hai |
|---|---|
| **Or upload an agent_definition.json** | Apni agent file load karo |
| **Agent definition** (dropdown) | Demo ya latest run ka agent chuno |
| **Attach documents / Override documents** | Agent ke documents (demo mein auto-load) |
| Badges (name/version, tools, top_k) | Agent ki info |
| **Ask the generated agent...** (chat box) | Sawaal poocho; answer, Sources, Tools aur "Retrieved context" expander milta hai |

### Artifacts & Demos page
| Control | Kya karta hai |
|---|---|
| Pipeline + RAG diagram | Poora flow ek nazar mein |
| **View all test case results** (expander) | Demo ke saare 20 cases tiles + table mein |
| **Download <demo> artifacts** | Demo ki saari output files zip mein |

## 6. Showcase script (5 min)
1. Pitch (30 sec): "agent factory jo agents banata aur verify karta hai."
2. Artifacts & Demos: pipeline diagram dikhao, phir HR demo: 97% score, 20/20, tiles.
3. Evaluation: Stored → Eval question set → Re-evaluate (Before vs After).
4. Chat Runner: HR demo, ek in-scope sawaal (sources dikhenge), ek out-of-scope (refuse karega).
5. Settings: target score, iterations, token budget = cost control.
6. Code tour: `pipeline.py` → `judge.py` → `optimizer.py` → `retrieval.py`.
7. Terminal: `pytest -v` → 20 passed.
8. `report.md` dikhao: "score sirf generated tests par hai, universal correctness ka claim nahi."

## 7. Tech terms (glossary)
| Term | Matlab |
|---|---|
| LLM | Large Language Model (Gemini, Llama) — text predict karta hai |
| Agent | LLM + instructions + documents + tools, ek config mein |
| System prompt | LLM ko behavior batane wale instructions |
| RAG | Pehle documents se facts dhundo, phir LLM unhi se answer likhe |
| Chunk / overlap | Document ka tukda / tukdon ke beech repeat taaki sentence na kate |
| top_k | Kitne best chunks lene hain (5) |
| TF-IDF / IDF | Rare words ko zyada weight dene ka tareeka |
| Stemming | approved/approval → same root |
| Lexical vs semantic search | Word-match vs meaning-match (embeddings) |
| Embedding / Vector DB | Text ko numbers mein badalna / unhe search karne wala DB (project mein use nahi) |
| Grounded | Answer documents se supported hai |
| Hallucination | LLM ne confidently jhooth/invent kiya |
| Groundability guard | Pehle check ki documents topics cover karte hain |
| Eval set | Test questions (answerable / out_of_scope / edge) |
| Re-evaluation | Same tests dobara chalake before/after compare |
| LLM-as-judge | Dusra LLM answers ko score karta hai |
| Position bias | Judge pehle dikhaye answer ko favor karta hai → 2 passes swapped order |
| Verbosity bias | Lamba answer zyada number → length truncation |
| Deterministic checks | Plain code checks (fact, citation, refusal) |
| Critic–optimizer | Failure classify → patch → retest |
| Failure types | retrieval_miss, prompt_defect, hallucination, wrong_refusal |
| Output contract | Answer ka format/rules (citations, tone) |
| Refusal policy | Kab mana karna hai |
| Tool | Agent ka function: csv_lookup, calculator, open_meteo, current_date |
| AST calculator | Math expression tree parse karke, `eval()` nahi → secure |
| Provider / Mock | LLM backend (Gemini/Groq) / offline fake (tests ke liye) |
| Token / budget | Text ka unit; cost limit |
| Rate limit | API ek time mein kitni requests allow karti hai (free tier) |
| Streamlit | Python se web app banane ki library |
| Session state | Streamlit ki memory clicks ke beech |
| Artifacts | Run ki output files |
| pytest | Test runner (20 tests) |
| .env | Local secret keys file (gitignored) |
| Git/GitHub/commit/push/branch | Version control / hosting / snapshot / upload / alag line of work |

## 8. Interview questions & answers
**Project basics**
1. *Project kya hai?* — Agent factory: brief + docs se chatbot banata, test karta, fix karta, report deta.
2. *Normal chatbot se kaise alag?* — Verification loop: eval set, judge, optimizer; quality measured hai.
3. *Real-world use?* — HR policy bot, procurement assistant, kisi bhi company ke documents par support bot.
4. *Tech stack?* — Python, Streamlit, Gemini + Groq APIs, pypdf, pandas, pytest.

**RAG / AI**
5. *RAG kya hai, kyun?* — Retrieval + Generation; hallucination kam, answer sources se.
6. *Embeddings kyun nahi?* — Simple, no extra cost/DB, explainable; weakness: synonyms. Upgrade: embeddings + vector search.
7. *Chunk size 900 / overlap 140 kyun?* — Itna bada ki context mile, itna chhota ki precise ho; overlap boundary loss rokta hai.
8. *Hallucination kaise rokte?* — Groundability guard, threshold se "no context" → refuse, citations, out-of-scope test cases, judge checks.
9. *Out-of-scope question par kya?* — Agent refuse karta hai; 4 test cases isi ko check karte hain.

**Evaluation**
10. *LLM judge par bharosa kaise?* — 2 swapped-order passes + length control + code-based checks.
11. *Position / verbosity bias?* — Upar glossary.
12. *Optimizer kya karta?* — Failure type classify karke sirf targeted patch (prompt/retrieval), max 3 rounds, har change logged.
13. *97% ka matlab kya?* — Generated 20 cases par average score; unseen questions ka guarantee nahi.
14. *Re-evaluation kyun?* — Change ke baad improvement ya regression pakadne ke liye.

**Engineering**
15. *Safe calculator kyun?* — `eval()` code injection de sakta hai; AST sirf allowed math chalata.
16. *API keys safe kaise?* — `.env` + gitignore; Streamlit Secrets deploy par.
17. *Budget kya?* — Token aur time limit, taaki cost/loop na bhage.
18. *Do LLM kyun?* — Primary answer likhe, secondary judge kare → independent.
19. *Testing?* — 20 pytest tests: calculator, tools, loaders, quotas, judge, optimizer, full offline run (Mock provider).
20. *Limitations?* — Lexical retrieval, generated tests, free-tier limits, English-focused.
21. *Improve kaise karte?* — Embeddings, human-labelled evals, more tools, caching, auth.

**Honest ownership (zaroor yaad rakho)**
22. *Tumne kya kiya?* — "Core pipeline given base project tha. Maine poora frontend redesign kiya (dark theme, top nav, stepper), Evaluation/Re-evaluation page, score ring/tiles/diagrams, branding, docs/guides, layout fixes, GitHub push, aur pura flow samjha." Jhooth mat bolo ki sab scratch se banaya.

## 9. Run commands
```powershell
pip install -r requirements.txt
python -m streamlit run app.py
pytest -v
git add -A ; git commit -m "msg" ; git push
```
GitHub: https://github.com/Aditya-Khatri-7/forge-ai-by-aditya-khatri
