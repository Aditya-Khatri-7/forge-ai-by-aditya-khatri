from __future__ import annotations

import argparse
import os
from pathlib import Path

from .config import FactoryConfig, load_env_file
from .document_loader import load_documents
from .intake import ask_clarifying_questions, fallback_questions
from .pipeline import prepare_context, run_factory
from .providers import build_bundle
from .runner import AgentRunner


def document_paths(folder: str) -> list[str]:
    path = Path(folder)
    if not path.exists():
        raise FileNotFoundError(folder)
    suffixes = {".pdf", ".csv", ".txt", ".md", ".json"}
    return [str(item) for item in sorted(path.rglob("*")) if item.suffix.lower() in suffixes]


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="forgeai")
    sub = parser.add_subparsers(dest="command", required=True)

    factory = sub.add_parser("run", help="Run the full factory")
    factory.add_argument("--brief", required=True)
    factory.add_argument("--docs", required=True)
    factory.add_argument("--output", required=True)
    factory.add_argument("--unattended", action="store_true")

    chat = sub.add_parser("chat", help="Run a generated agent definition")
    chat.add_argument("--definition", required=True)
    chat.add_argument("--docs", required=False)
    chat.add_argument("--question", required=True)
    return parser


def main() -> None:
    load_env_file()
    args = build_parser().parse_args()
    config = FactoryConfig.from_env()
    bundle = build_bundle(
        os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY"),
        os.getenv("GROQ_API_KEY"),
        config,
    )

    if args.command == "run":
        documents = load_documents(document_paths(args.docs))
        questions = []
        answers: dict[str, str] = {}
        if not args.unattended:
            try:
                questions = ask_clarifying_questions(args.brief, documents, bundle)
            except Exception:
                questions = fallback_questions(args.brief, documents)
            print("ForgeAI intake (up to 5 questions; press Enter to accept a conservative default)")
            for question in questions[:5]:
                print(f"\n- {question}")
                answers[question] = input("  Answer: ").strip()
        prepared = prepare_context(
            args.brief,
            documents,
            bundle,
            answers=answers,
            questions=questions or None,
        )
        run = run_factory(
            args.brief,
            documents,
            bundle,
            config,
            prepared=prepared,
            output_dir=args.output,
            progress=lambda stage, detail: print(f"[{stage}] {detail}"),
        )
        print(f"\nStatus: {run.status}")
        if run.scorecards:
            print(f"Final score: {run.scorecards[-1].score:.1%}")
        print(f"Artifacts: {args.output}")
        return

    docs = document_paths(args.docs) if args.docs else None
    runner = AgentRunner.from_definition(args.definition, docs, bundle)
    result = runner.answer(args.question)
    print(result.answer)
    if result.sources:
        print("\nSources: " + ", ".join(result.sources))
    if result.tools_used:
        print("Tools: " + ", ".join(result.tools_used))


if __name__ == "__main__":
    main()
