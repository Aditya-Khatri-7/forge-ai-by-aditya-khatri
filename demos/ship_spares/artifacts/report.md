# ForgeAI quality report

Run ID: `forge_20261221T185203Z_00`  
Created: 2026-12-21T18:52:03+00:00  
Status: **completed**

## Executive summary

> I need a procurement assistant for ship spares that answers questions from the catalogue and supplier terms, compares suppliers, looks up SKUs and stock, calculates total costs or discounts, and reports hazardous-item rules. It may also check emergency contact numbers if the documents provide them. Use a clear purchasing tone and refuse to invent prices, suppliers, or delivery guarantees that are not in the documents.

Final eval score: **93.0%** against a target of **90.0%**.
Passed cases: **20/20**.

This score is evidence on the generated eval set only. It is not a claim of universal correctness on unseen questions.

## Groundability guard

Method: llm-audit+lexical-verification

| Topic | Status | Reason |
|---|---|---|
| SKU prices, stock, and lead times in the catalogue | supported | The topic is directly covered by the supplied documents. |
| Supplier A minimum order quantity, payment terms, and warranty | supported | The topic is directly covered by the supplied documents. |
| Supplier B minimum order quantity, payment terms, and warranty | supported | The topic is directly covered by the supplied documents. |
| Return windows for both suppliers | supported | The topic is directly covered by the supplied documents. |
| Hazardous item documentation requirements | supported | The topic is directly covered by the supplied documents. |
| Emergency contact numbers for each supplier | supported | The topic is directly covered by the supplied documents. |

Blocking: **False**. 

## Requirements

- Scope: Answer ship-spares procurement questions from the catalogue and supplier terms, including lookups and calculations.
- Audience: Procurement officers and vessel superintendents.
- Tone: clear, precise, and purchasing-focused
- Must answer: SKU prices, stock, and lead times in the catalogue, Supplier A minimum order quantity, payment terms, and warranty, Supplier B minimum order quantity, payment terms, and warranty, Return windows for both suppliers, Hazardous item documentation requirements, Emergency contact numbers for each supplier
- Must refuse: Weather forecasts, Legal advice, Prices absent from the catalogue, Delivery guarantees not stated by suppliers
- Tools inferred: csv_lookup, calculator
- Assumptions: Catalogue prices are in USD and supplier terms are authoritative.

## Generated agent

- Name: Answer ship-spares procurement questions from th
- Version: v1
- Tools: csv_lookup, calculator
- Retrieval: `{'chunk_size': 900, 'chunk_overlap': 140, 'top_k': 5, 'score_threshold': 0.12, 'retrieval_note': 'BM25-style lexical retrieval over document chunks.'}`
- Output contract: `{'format': 'markdown', 'required_sections': ['Answer', 'Sources'], 'max_words': 220, 'citation_rule': 'Cite exact source document names for every factual claim.', 'refusal_format': 'State that the information is not in the supplied documents.'}`

### System prompt

```text
You are a grounded assistant. Answer strictly from retrieved document context and attached tool results. If evidence is missing or out of scope, refuse. Never fabricate citations, numbers, dates, or policy language.
```

## Evaluation generation

- provider: `gemini-offline-demo`
- model: `deterministic-emulator`
- target_count: `20`
- raw_case_count: `0`
- validated_case_count: `0`
- final_case_count: `20`
- category_counts: `{'answerable': 15, 'out_of_scope': 4, 'edge': 1}`
- quota_strategy: `15 answerable, 4 out_of_scope, 1 edge (total 20)`
- validation: `source existence, distinct comparison sources, question-fact relevance, key-fact lexical grounding, refusal flags, unique ids and questions`

## Scorecards

| Iteration | Agent | Score | Passed | Failures | Stopped |
|---|---|---:|---:|---|---|
| 1 | v1 | 93.0% | 20/20 | none | target score reached |

## Change log

| Iteration | Component | Change | Why | Failures addressed | Before | After |
|---|---|---|---|---|---:|---:|

## What still fails

Every generated eval case passed. This still does not prove unseen-case correctness.

## Judge bias controls

- independent Gemini judge (not the Groq generator)
- evidence/candidate order swapped across two passes
- candidate truncated and length declared irrelevant
- deterministic fact, citation, and refusal checks
- Independent judge available for 16/20 cases in the final scorecard.

## Budget and provider usage

- Estimated tokens: 52515
- Provider calls: 83
- Model latency: 0.0s
- Stopped early: False 
- Provider roles: `{'primary': {'provider': 'gemini-offline-demo', 'model': 'deterministic-emulator'}, 'secondary': {'provider': 'groq-offline-demo', 'model': 'deterministic-judge'}, 'roles': {'primary': 'intake, requirements, generation, eval generation, answers, tool planning', 'secondary': 'independent judging and failure diagnosis'}}`

## Artifacts

- `requirements.json`
- `groundability.json`
- `agent_definition.json`
- `eval_set.json`
- `eval_generation.json`
- `iteration_logs.json`
- `scorecards.json`
- `run.json`
- `report.md`
