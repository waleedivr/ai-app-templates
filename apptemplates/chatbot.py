"""A chat loop you can hold in your head: history in, one reply out."""

from __future__ import annotations

from typing import List, Optional, Sequence

from .llm import LLM, Message, get_llm

DEFAULT_SYSTEM = (
    "You are a concise support assistant for a small business in Egypt. "
    "Answer in the language the customer writes in. Never invent order data; "
    "if you do not know, ask for the order number."
)


class Chatbot:
    """Stateful conversation with a bounded history."""

    def __init__(
        self,
        llm: Optional[LLM] = None,
        system: str = DEFAULT_SYSTEM,
        history_limit: int = 12,
    ) -> None:
        self.llm = llm or get_llm()
        self.system = system
        self.history_limit = history_limit
        self.history: List[Message] = []

    def messages(self) -> List[Message]:
        return [Message("system", self.system)] + self.history

    def reply(self, text: str) -> str:
        self.history.append(Message("user", text))
        answer = self.llm.complete(self.messages())
        self.history.append(Message("assistant", answer))
        if len(self.history) > self.history_limit:
            self.history = self.history[-self.history_limit:]
        return answer

    def reset(self) -> None:
        self.history = []


def run_cli(chatbot: Optional[Chatbot] = None, stdin=None, stdout=None) -> None:
    """Minimal REPL: ``/reset`` clears, ``/quit`` leaves."""
    import sys

    bot = chatbot or Chatbot()
    stdin = stdin or sys.stdin
    stdout = stdout or sys.stdout
    stdout.write(f"chatbot ready (provider: {bot.llm.name}). /quit to leave, /reset to clear.\n")
    while True:
        stdout.write("you> ")
        stdout.flush()
        line = stdin.readline()
        if not line:
            break
        text = line.strip()
        if not text:
            continue
        if text in ("/quit", "/exit"):
            break
        if text == "/reset":
            bot.reset()
            stdout.write("history cleared\n")
            continue
        stdout.write(f"bot> {bot.reply(text)}\n")
