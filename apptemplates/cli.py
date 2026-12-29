"""Command line entry point: ``python -m apptemplates <command>``."""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import List, Optional

from .chatbot import Chatbot, run_cli
from .classify import DEFAULT_LABELS, classify
from .extract import extract
from .llm import LLMError, get_llm
from .rag import VectorIndex, answer

PACKAGE_ROOT = Path(__file__).resolve().parent.parent
SAMPLE_TICKETS = PACKAGE_ROOT / "data" / "tickets.csv"


def _docs_dir(value: Optional[str]) -> Path:
    if value:
        return Path(value)
    bundled = PACKAGE_ROOT / "data" / "docs"
    return bundled if bundled.exists() else Path("data/docs")


def _read_text(text: Optional[str], path: Optional[str]) -> str:
    if text:
        return text
    if path:
        return Path(path).read_text(encoding="utf-8")
    data = sys.stdin.read()
    if not data.strip():
        raise SystemExit("nothing to read: pass --text, --file or pipe text on stdin")
    return data


def _print_json(data: object) -> None:
    print(json.dumps(data, ensure_ascii=False, indent=2))


def cmd_providers(args: argparse.Namespace) -> int:
    llm = get_llm(args.provider)
    print(f"active provider : {llm.name}")
    print(f"offline demo    : {'yes' if llm.is_mock else 'no'}")
    for name in ("OPENAI_API_KEY", "ANTHROPIC_API_KEY", "AI_PROVIDER"):
        print(f"{name:<16}: {'set' if os.environ.get(name) else 'not set'}")
    return 0


def cmd_chat(args: argparse.Namespace) -> int:
    bot = Chatbot(llm=get_llm(args.provider), system=args.system)
    if args.message:
        print(bot.reply(args.message))
        return 0
    run_cli(bot)
    return 0


def cmd_rag(args: argparse.Namespace) -> int:
    folder = _docs_dir(args.docs)
    index = VectorIndex.from_folder(folder)
    if len(index) == 0:
        raise SystemExit(f"no .md or .txt documents found in {folder}")
    result = answer(args.question, index, get_llm(args.provider), k=args.k)
    if args.json:
        _print_json(result)
    else:
        print(result["answer"])
        print()
        for source in result["sources"]:
            print(f"  - {source['source']} (chunk {source['position']}, score {source['score']})")
    return 0


def cmd_classify(args: argparse.Namespace) -> int:
    labels = tuple(x.strip() for x in args.labels.split(",") if x.strip()) or DEFAULT_LABELS
    result = classify(_read_text(args.text, args.file), labels, get_llm(args.provider))
    if args.json:
        _print_json(result.as_dict())
    else:
        print(f"{result.label}  (confidence {result.confidence:.2f}, method {result.method})")
        print(f"  {result.reason}")
    return 0


def cmd_extract(args: argparse.Namespace) -> int:
    fields = [x.strip() for x in args.fields.split(",") if x.strip()]
    if not fields:
        raise SystemExit("--fields needs at least one field name, e.g. email,amount,date")
    result = extract(_read_text(args.text, args.file), fields, get_llm(args.provider))
    _print_json(result)
    return 0


DEMO_TEXT = (
    "Hello, I was charged twice for order ORD-5521 on 2026-12-24. "
    "The invoice INV-2291 shows 1,450 EGP but my card was debited twice. "
    "Please refund the duplicate charge. You can reach me on +20 100 001 9101 "
    "or sara@example.com."
)


def cmd_demo(args: argparse.Namespace) -> int:
    llm = get_llm(args.provider)
    print(f"provider: {llm.name}{' (offline demo mode)' if llm.is_mock else ''}\n")

    print("1) chatbot")
    bot = Chatbot(llm=llm)
    print("   " + bot.reply("Hi, my order has not arrived yet.").replace("\n", "\n   "))

    print("\n2) RAG over data/docs")
    index = VectorIndex.from_folder(_docs_dir(args.docs))
    result = answer("How long does delivery take inside Cairo?", index, llm, k=2)
    print("   " + result["answer"].replace("\n", "\n   "))
    for source in result["sources"]:
        print(f"   source: {source['source']} (score {source['score']})")

    print("\n3) classification")
    for text in (
        "I was charged twice, please refund the duplicate payment.",
        "The app crashes every time I try to log in.",
        "Where is my shipment? The courier tracking has not moved in four days.",
    ):
        result_c = classify(text, DEFAULT_LABELS, llm)
        print(f"   {result_c.label:<12} {result_c.confidence:.2f}  <- {text[:58]}")

    print("\n4) extraction")
    extracted = extract(DEMO_TEXT, ["invoice_id", "order_id", "date", "amount", "email", "phone"], llm)
    print("   " + json.dumps(extracted, ensure_ascii=False))
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="ai-app-templates",
        description="Four working AI app templates: chatbot, RAG, classification, extraction.",
    )
    parser.add_argument("--provider", help="mock | openai | anthropic (default: from AI_PROVIDER)")
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("providers", help="show which provider is active")
    p.set_defaults(func=cmd_providers)

    p = sub.add_parser("chat", help="chat with the bot (interactive unless --message)")
    p.add_argument("--message", help="single message, print the reply and exit")
    p.add_argument("--system", default=None, help="override the system prompt")
    p.set_defaults(func=cmd_chat)

    p = sub.add_parser("rag", help="answer a question from a folder of documents")
    p.add_argument("--question", required=True)
    p.add_argument("--docs", help="folder with .md/.txt files (default: data/docs)")
    p.add_argument("-k", type=int, default=3, help="passages to retrieve (default 3)")
    p.add_argument("--json", action="store_true")
    p.set_defaults(func=cmd_rag)

    p = sub.add_parser("classify", help="label a piece of text")
    p.add_argument("--text")
    p.add_argument("--file")
    p.add_argument("--labels", default=",".join(DEFAULT_LABELS))
    p.add_argument("--json", action="store_true")
    p.set_defaults(func=cmd_classify)

    p = sub.add_parser("extract", help="pull fields out of text as JSON")
    p.add_argument("--text")
    p.add_argument("--file")
    p.add_argument("--fields", required=True, help="comma separated, e.g. email,amount,date")
    p.set_defaults(func=cmd_extract)

    p = sub.add_parser("demo", help="run all four templates offline")
    p.add_argument("--docs")
    p.set_defaults(func=cmd_demo)
    return parser


def main(argv: Optional[List[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        return args.func(args)
    except LLMError as exc:
        print(f"provider error: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
