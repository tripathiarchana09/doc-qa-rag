import argparse
import json
from dataclasses import asdict
from pathlib import Path

from openai import OpenAIError

from .answering import DEFAULT_THRESHOLD, answer_question
from .evaluation import evaluate
from .retrieval import DEFAULT_DOCS, DEFAULT_TOP_K, DocumentIndex, ingest


def _positive_int(value: str) -> int:
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError("must be at least one")
    return number


def main() -> None:
    parser = argparse.ArgumentParser(prog="doc-qa", description="Search and ask your documents")
    parser.add_argument("--docs", type=Path, default=DEFAULT_DOCS, help="directory to index")
    commands = parser.add_subparsers(dest="command", required=True)
    ask = commands.add_parser("ask", help="answer a question and cite passages")
    search = commands.add_parser("search", help="return ranked passages and scores as JSON")
    evaluation = commands.add_parser("eval", help="measure source retrieval on sample queries")
    commands.add_parser("serve", help="start the FastMCP server over stdio")
    for command in (ask, search, evaluation):
        command.add_argument("--top-k", type=_positive_int, default=DEFAULT_TOP_K)
    for command in (ask, search):
        command.add_argument("question")
    ask.add_argument("--threshold", type=float, default=DEFAULT_THRESHOLD)
    args = parser.parse_args()

    try:
        index = DocumentIndex(ingest(args.docs))
        if args.command == "ask":
            result = answer_question(index, args.question, args.top_k, args.threshold)
            print(result.answer)
            if result.citations:
                print("Sources:", ", ".join(result.citations))
        elif args.command == "search":
            print(json.dumps([asdict(hit) for hit in index.search(args.question, args.top_k)], indent=2))
        elif args.command == "eval":
            evaluate(index, args.top_k)
        else:
            from .server import create_server

            create_server(index).run(transport="stdio")
    except (OSError, ValueError, OpenAIError) as error:
        parser.exit(1, f"doc-qa: {error}\n")


if __name__ == "__main__":
    main()
