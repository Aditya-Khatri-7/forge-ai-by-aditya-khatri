from __future__ import annotations

from dataclasses import asdict
from typing import Any, Callable

from . import generator, intake
from .config import FactoryConfig
from .document_loader import document_inventory
from .eval_generator import generate_eval_cases
from .judge import run_evaluation
from .models import FactoryRun, GroundabilityReport, Requirements
from .optimizer import apply_targeted_fixes, remaining_failures
from .providers import BudgetExceeded, ProviderBundle, ProviderError
from .report import build_report, run_id, write_artifacts
from .utils import utc_now

Progress = Callable[[str, str], None]


def default_progress(stage: str, detail: str) -> None:
    return None


def prepare_context(
    brief: str,
    documents: list[Any],
    bundle: ProviderBundle,
    answers: dict[str, str] | None = None,
    questions: list[str] | None = None,
    progress: Progress = default_progress,
) -> dict[str, Any]:
    progress("intake", "Reading the brief and document folder")
    if questions is None:
        try:
            questions = intake.ask_clarifying_questions(brief, documents, bundle)
        except Exception:
            questions = intake.fallback_questions(brief, documents)
    questions = questions[:5]
    progress("requirements", f"Writing structured requirements from {len(questions)} questions")
    requirements = intake.build_requirements(
        brief,
        documents,
        questions,
        answers or {},
        bundle,
    )
    progress("groundability", "Auditing must-answer topics against the documents")
    groundability = intake.check_groundability(requirements, documents, bundle)
    return {
        "questions": questions,
        "requirements": requirements,
        "groundability": groundability,
        "document_inventory": document_inventory(documents),
    }


def run_factory(
    brief: str,
    documents: list[Any],
    bundle: ProviderBundle,
    config: FactoryConfig | None = None,
    prepared: dict[str, Any] | None = None,
    output_dir: str | None = None,
    progress: Progress = default_progress,
) -> FactoryRun:
    config = config or FactoryConfig()
    run = FactoryRun(
        run_id=run_id(),
        created_at=utc_now(),
        brief=brief,
        status="running",
        provider_info=bundle.info(),
    )
    requirements: Requirements
    groundability: GroundabilityReport
    try:
        if prepared:
            requirements = prepared["requirements"]
            groundability = prepared["groundability"]
            run.requirements = requirements
            run.groundability = groundability
            progress("groundability", "Using the approved requirements document")
        else:
            context = prepare_context(brief, documents, bundle, progress=progress)
            requirements = context["requirements"]
            groundability = context["groundability"]
            run.requirements = requirements
            run.groundability = groundability

        if groundability.blocking:
            if not config.allow_narrowed_scope:
                run.status = "blocked_groundability"
                run.report_markdown = build_report(run, config.target_score)
                if output_dir:
                    write_artifacts(
                        run,
                        output_dir,
                        documents,
                        asdict(config),
                        config.target_score,
                    )
                return run
            requirements = intake.narrow_scope(requirements, groundability)
            progress("groundability", "Narrowed unsupported topics before generation")

        progress("generation", "Generating the declarative agent definition")
        agent = generator.generate_agent(requirements, documents, bundle)
        generator.validate_agent(agent)
        run.agent = agent

        progress("evals", f"Generating at least {config.eval_count} grounded test cases")
        cases, eval_metadata = generate_eval_cases(
            requirements,
            documents,
            bundle,
            target_count=max(20, config.eval_count),
        )
        run.eval_cases = cases
        run.eval_generation = eval_metadata

        scorecard = None
        previous_score = 0.0
        iteration = 1
        while iteration <= config.max_iterations:
            progress("evaluation", f"Running evaluation iteration {iteration}/{config.max_iterations}")
            scorecard = run_evaluation(
                agent=agent,
                cases=cases,
                bundle=bundle,
                documents=documents,
                iteration=iteration,
                progress=lambda done, total, it=iteration: (
                    progress("evaluation", f"Iteration {it}/{config.max_iterations}: evaluated {done}/{total} cases")
                    if done == total or done % 6 == 0
                    else None
                ),
            )
            run.scorecards.append(scorecard)
            pending_changes = [change for change in run.changes if change.iteration == iteration - 1 and change.score_after is None]
            if pending_changes:
                for change in pending_changes:
                    change.score_after = scorecard.score
                for entry in agent.change_log:
                    if entry.get("iteration") == iteration - 1 and entry.get("score_after") is None:
                        entry["score_after"] = scorecard.score
                if len(run.scorecards) >= 2:
                    run.scorecards[-2].stopped_reason = "targeted fix applied"
            if scorecard.score >= config.target_score:
                scorecard.stopped_reason = "target score reached"
                break
            if iteration == config.max_iterations:
                scorecard.stopped_reason = "maximum iterations reached"
                break
            if run.scorecards and iteration > 1 and scorecard.score - previous_score < 0.01:
                scorecard.stopped_reason = "iteration stopped paying for itself"
                break
            if bundle.budget.stopped_early:
                scorecard.stopped_reason = bundle.budget.stop_reason
                break
            previous_score = scorecard.score
            progress("critic", f"Classifying failures and applying targeted fixes after iteration {iteration}")
            changes, _ = apply_targeted_fixes(agent, scorecard, bundle)
            run.changes.extend(changes)
            iteration += 1

        if scorecard:
            run.remaining_failures = remaining_failures(scorecard)
        run.status = "completed"
    except BudgetExceeded as exc:
        bundle.budget.stopped_early = True
        bundle.budget.stop_reason = str(exc)
        run.status = "budget_stopped"
        if run.scorecards:
            run.remaining_failures = remaining_failures(run.scorecards[-1])
    except ProviderError as exc:
        run.provider_info["error"] = str(exc)
        if run.scorecards:
            run.status = "partial"
            run.scorecards[-1].stopped_reason = f"provider error: {str(exc)[:160]}"
            run.remaining_failures = remaining_failures(run.scorecards[-1])
        else:
            run.status = "failed"
    finally:
        run.budget = FactoryRun.from_dict(
            {
                "run_id": run.run_id,
                "created_at": run.created_at,
                "brief": run.brief,
                "status": run.status,
                "budget": bundle.budget.to_dict(),
            }
        ).budget
        run.report_markdown = build_report(run, config.target_score)
        if output_dir:
            write_artifacts(
                run,
                output_dir,
                documents,
                asdict(config),
                config.target_score,
            )
    return run
