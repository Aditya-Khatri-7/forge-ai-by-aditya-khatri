# ForgeAI quality report

Run ID: `forge_20261221T185012Z_00`  
Created: 2026-12-21T18:50:12+00:00  
Status: **completed**

## Executive summary

> I need an assistant that answers HR policy questions for shore staff using our uploaded HR documents. It should be professional, concise, and answer only from the policies. It must refuse personal opinions, legal advice, and questions about confidential employee records that are not covered by the documents.

Final eval score: **97.2%** against a target of **90.0%**.
Passed cases: **20/20**.

This score is evidence on the generated eval set only. It is not a claim of universal correctness on unseen questions.

## Groundability guard

Method: llm-audit+lexical-verification

| Topic | Status | Reason |
|---|---|---|
| Annual leave accrual and request windows | supported | The topic is directly covered by the supplied documents. |
| Carry-over and emergency leave rules | supported | The topic is directly covered by the supplied documents. |
| Travel expense caps and receipt requirements | supported | The topic is directly covered by the supplied documents. |
| Expense approval thresholds and reimbursement timing | supported | The topic is directly covered by the supplied documents. |
| Gifts, conflicts of interest, and reporting channels | supported | The topic is directly covered by the supplied documents. |

Blocking: **False**. 

## Requirements

- Scope: Answer shore-staff questions about the uploaded HR policies using only those policies.
- Audience: Shore-based staff and people managers.
- Tone: professional, concise, and neutral
- Must answer: Annual leave accrual and request windows, Carry-over and emergency leave rules, Travel expense caps and receipt requirements, Expense approval thresholds and reimbursement timing, Gifts, conflicts of interest, and reporting channels
- Must refuse: Personal opinions, Legal advice, Confidential employee records, Unrelated vendor pricing
- Tools inferred: none
- Assumptions: Only the uploaded HR policy documents are authoritative.

## Generated agent

- Name: Answer shore-staff questions about the uploaded
- Version: v1
- Tools: none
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
| 1 | v1 | 97.2% | 20/20 | none | target score reached |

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

- Estimated tokens: 34381
- Provider calls: 62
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
