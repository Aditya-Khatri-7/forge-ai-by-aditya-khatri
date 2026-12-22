from __future__ import annotations

from pathlib import Path
from typing import Any

from .models import FactoryRun
from .optimizer import remaining_failures
from .utils import dump_json, utc_now


def build_report(run: FactoryRun, target_score: float = 0.90) -> str:
    final = run.scorecards[-1] if run.scorecards else None
    score = final.score if final else 0.0
    lines = [
        f"# ForgeAI quality report",
        "",
        f"Run ID: `{run.run_id}`  ",
        f"Created: {run.created_at}  ",
        f"Status: **{run.status}**",
        "",
        "## Executive summary",
        "",
        f"> {run.brief}",
        "",
        f"Final eval score: **{score:.1%}** against a target of **{target_score:.1%}**.",
        f"Passed cases: **{final.passed_cases}/{final.total_cases}**." if final else "No eval cases were completed.",
        "",
        "This score is evidence on the generated eval set only. It is not a claim of universal correctness on unseen questions.",
    ]
    if run.status != "completed":
        lines.extend(["", f"Run ended with status **{run.status}**; scorecards cover completed iterations only."])
        if run.provider_info.get("error"):
            lines.append(f"Provider error: `{str(run.provider_info['error'])[:300]}`")
    lines.extend([
        "",
        "## Groundability guard",
        "",
    ])
    if run.groundability:
        lines.append(f"Method: {run.groundability.method}")
        lines.append("")
        lines.append("| Topic | Status | Reason |")
        lines.append("|---|---|---|")
        for finding in run.groundability.supported + run.groundability.unsupported:
            lines.append(f"| {finding.topic} | {finding.status} | {finding.reason[:180]} |")
        lines.append("")
        lines.append(f"Blocking: **{run.groundability.blocking}**. {run.groundability.recommendation}")
    else:
        lines.append("No groundability report was produced.")
    lines.extend(["", "## Requirements", ""])
    if run.requirements:
        requirements = run.requirements
        lines.extend(
            [
                f"- Scope: {requirements.scope}",
                f"- Audience: {requirements.audience}",
                f"- Tone: {requirements.tone}",
                f"- Must answer: {', '.join(requirements.must_answer)}",
                f"- Must refuse: {', '.join(requirements.must_refuse)}",
                f"- Tools inferred: {', '.join(requirements.inferred_tools) or 'none'}",
                f"- Assumptions: {'; '.join(requirements.assumptions) or 'none'}",
            ]
        )
    lines.extend(["", "## Generated agent", ""])
    if run.agent:
        lines.extend(
            [
                f"- Name: {run.agent.name}",
                f"- Version: {run.agent.version}",
                f"- Tools: {', '.join(run.agent.tools) or 'none'}",
                f"- Retrieval: `{run.agent.retrieval}`",
                f"- Output contract: `{run.agent.output_contract}`",
                "",
                "### System prompt",
                "",
                "```text",
                run.agent.system_prompt,
                "```",
            ]
        )
    lines.extend(["", "## Evaluation generation", ""])
    if run.eval_generation:
        for key in (
            "provider",
            "model",
            "target_count",
            "raw_case_count",
            "validated_case_count",
            "final_case_count",
            "category_counts",
            "quota_strategy",
            "validation",
        ):
            if key in run.eval_generation:
                lines.append(f"- {key}: `{run.eval_generation[key]}`")
    lines.extend(["", "## Scorecards", ""])
    lines.append("| Iteration | Agent | Score | Passed | Failures | Stopped |")
    lines.append("|---|---|---:|---:|---|---|")
    for card in run.scorecards:
        failures = ", ".join(f"{key}:{value}" for key, value in card.failure_counts.items()) or "none"
        lines.append(
            f"| {card.iteration} | {card.agent_version} | {card.score:.1%} | "
            f"{card.passed_cases}/{card.total_cases} | {failures} | {card.stopped_reason or 'no'} |"
        )
    lines.extend(["", "## Change log", ""])
    lines.append("| Iteration | Component | Change | Why | Failures addressed | Before | After |")
    lines.append("|---|---|---|---|---|---:|---:|")
    for item in run.changes:
        before = f"{item.score_before:.1%}" if item.score_before is not None else "n/a"
        after = f"{item.score_after:.1%}" if item.score_after is not None else "n/a"
        lines.append(
            f"| {item.iteration} | {item.component} | {item.change[:120]} | "
            f"{item.why[:140]} | {', '.join(item.addressed_failures)[:100]} | {before} | {after} |"
        )
    lines.extend(["", "## What still fails", ""])
    failures = run.remaining_failures
    if not failures and final:
        failures = remaining_failures(final)
    if failures:
        for failure in failures:
            lines.append(
                f"- **{failure['case_id']}** ({failure['category']}, {failure['score']:.1%}): "
                f"{', '.join(failure['failure_types']) or 'below threshold'}: {failure['reason']}"
            )
            lines.append(f"  - Question: {failure['question']}")
    elif final:
        lines.append("Every generated eval case passed. This still does not prove unseen-case correctness.")
    else:
        lines.append("No eval cases were completed, so no case-level failures are available.")
    lines.extend(["", "## Judge bias controls", ""])
    controls: list[str] = []
    for card in run.scorecards:
        for case in card.cases:
            controls = case.judgment.llm.get("bias_controls", []) or controls
            if controls:
                break
        if controls:
            break
    if controls:
        lines.extend([f"- {control}" for control in controls])
    else:
        lines.append("- Independent judge was unavailable; deterministic checks were used.")
    if final and final.cases:
        judge_used = sum(1 for case in final.cases if case.judgment.llm.get("available"))
        lines.append(f"- Independent judge available for {judge_used}/{len(final.cases)} cases in the final scorecard.")
    lines.extend(["", "## Budget and provider usage", ""])
    lines.extend(
        [
            f"- Estimated tokens: {run.budget.tokens_estimated}",
            f"- Provider calls: {run.budget.calls}",
            f"- Model latency: {run.budget.latency_seconds:.1f}s",
            f"- Stopped early: {run.budget.stopped_early} {run.budget.stop_reason}",
            f"- Provider roles: `{run.provider_info}`",
        ]
    )
    lines.extend(
        [
            "",
            "## Artifacts",
            "",
            "- `requirements.json`",
            "- `groundability.json`",
            "- `agent_definition.json`",
            "- `eval_set.json`",
            "- `eval_generation.json`",
            "- `iteration_logs.json`",
            "- `scorecards.json`",
            "- `run.json`",
            "- `report.md`",
        ]
    )
    return "\n".join(lines) + "\n"


def write_artifacts(
    run: FactoryRun,
    output_dir: str | Path,
    documents: list[Any] | None = None,
    config_snapshot: dict[str, Any] | None = None,
    target_score: float = 0.90,
) -> dict[str, str]:
    directory = Path(output_dir)
    directory.mkdir(parents=True, exist_ok=True)
    if not run.remaining_failures and run.scorecards:
        run.remaining_failures = remaining_failures(run.scorecards[-1])
    run.report_markdown = build_report(run, target_score)
    run_dict = run.to_dict()
    if config_snapshot:
        run_dict["config"] = config_snapshot
    paths: dict[str, str] = {}
    files: dict[str, Any] = {
        "run.json": run_dict,
        "requirements.json": run.requirements.to_dict() if run.requirements else {},
        "groundability.json": run.groundability.to_dict() if run.groundability else {},
        "agent_definition.json": run.agent.to_dict() if run.agent else {},
        "eval_set.json": {
            "cases": [case.to_dict() for case in run.eval_cases],
            "generation": run.eval_generation,
        },
        "eval_generation.json": run.eval_generation,
        "iteration_logs.json": {
            "changes": [change.to_dict() for change in run.changes],
            "scorecards": [card.to_dict() for card in run.scorecards],
        },
        "scorecards.json": [card.to_dict() for card in run.scorecards],
        "remaining_failures.json": run.remaining_failures,
    }
    for name, payload in files.items():
        target = directory / name
        dump_json(target, payload)
        paths[name] = str(target)
    report_path = directory / "report.md"
    report_path.write_text(run.report_markdown, encoding="utf-8")
    paths["report.md"] = str(report_path)
    if documents:
        inventory_path = directory / "document_inventory.txt"
        inventory_path.write_text(
            "\n".join(f"{doc.name} ({doc.kind}, {len(doc.text)} chars)" for doc in documents),
            encoding="utf-8",
        )
        paths["document_inventory.txt"] = str(inventory_path)
    return paths


def run_id(prefix: str = "forge") -> str:
    from datetime import datetime, timezone

    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    return f"{prefix}_{stamp}_{utc_now()[-2:]}"
