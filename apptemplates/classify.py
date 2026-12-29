"""Text classification with a rule-based floor and an optional model on top.

Two modes, same return type:

* rules only (default, offline): keyword scoring over a label set you pass in.
* with a real provider: the model picks a label and explains why; if the reply
  is not parseable, the rules answer instead. A classifier that falls back is
  worth more than one that raises at 3am.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence

from .llm import LLM, Message

DEFAULT_LABELS = ("billing", "shipping", "technical", "cancellation", "general")

KEYWORDS: Dict[str, List[str]] = {
    "billing": ["invoice", "refund", "charged", "charge", "payment", "price", "receipt",
                "vat", "overpaid", "فاتورة", "استرجاع", "دفع", "سعر"],
    "shipping": ["delivery", "deliver", "shipment", "shipped", "courier", "tracking",
                 "package", "arrived", "late", "توصيل", "شحن", "تأخير", "طلب"],
    "technical": ["error", "bug", "crash", "login", "password", "app", "broken", "freeze",
                  "install", "update", "خطأ", "مشكلة", "تسجيل", "تطبيق"],
    "cancellation": ["cancel", "cancelled", "unsubscribe", "terminate", "close my account",
                     "إلغاء", "الغاء", "إيقاف"],
}


@dataclass
class Classification:
    label: str
    confidence: float
    method: str
    reason: str
    scores: Dict[str, int]

    def as_dict(self) -> dict:
        return {
            "label": self.label,
            "confidence": round(self.confidence, 3),
            "method": self.method,
            "reason": self.reason,
            "scores": self.scores,
        }


def _words(text: str) -> List[str]:
    return re.findall(r"[0-9a-z\u0600-\u06FF]+", text.lower())


def classify_rules(text: str, labels: Sequence[str] = DEFAULT_LABELS) -> Classification:
    """Count keyword hits per label; ties and misses fall to the last label."""
    words = _words(text)
    haystack = " ".join(words)
    scores: Dict[str, int] = {}
    for label in labels:
        patterns = KEYWORDS.get(label, [label.lower()])
        scores[label] = sum(haystack.count(pattern.lower()) for pattern in patterns)
    fallback = labels[-1] if labels else "general"
    best = max(scores, key=lambda label: scores[label]) if scores else fallback
    total = sum(scores.values())
    if total == 0 or scores.get(best, 0) == 0:
        return Classification(fallback, 0.0, "rules", "no keyword matched, used fallback", scores)
    confidence = scores[best] / total
    return Classification(best, confidence, "rules", f"keyword hits: {scores[best]}", scores)


PROMPT = """Classify the message into exactly one of these labels: {labels}.

Reply with JSON only: {{"label": "<one of the labels>", "confidence": 0.0-1.0, "reason": "<one short sentence>"}}

Message:
{text}"""


def _parse(reply: str, labels: Sequence[str]) -> Optional[Classification]:
    match = re.search(r"\{.*\}", reply, re.DOTALL)
    if not match:
        return None
    try:
        data = json.loads(match.group(0))
    except json.JSONDecodeError:
        return None
    label = str(data.get("label", "")).strip().lower()
    if label not in labels:
        return None
    try:
        confidence = float(data.get("confidence", 0.0))
    except (TypeError, ValueError):
        confidence = 0.0
    return Classification(
        label=label,
        confidence=max(0.0, min(1.0, confidence)),
        method="llm",
        reason=str(data.get("reason", ""))[:200],
        scores={},
    )


def classify(
    text: str,
    labels: Sequence[str] = DEFAULT_LABELS,
    llm: Optional[LLM] = None,
) -> Classification:
    """Model first when a real provider is configured, rules otherwise."""
    labels = tuple(labels) or DEFAULT_LABELS
    if llm is not None and not llm.is_mock:
        prompt = PROMPT.format(labels=", ".join(labels), text=text.strip()[:4000])
        try:
            parsed = _parse(llm.complete([Message("user", prompt)], temperature=0.0), labels)
        except Exception:  # a failed call must not lose the classification
            parsed = None
        if parsed is not None:
            return parsed
    return classify_rules(text, labels)
