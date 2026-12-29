"""Turn messy text into JSON.

Field rules cover the common business fields (ids, amounts, dates, emails,
phones) with regexes that work offline. Ask for any other field and a real
provider fills it; with the mock provider unknown fields come back as ``null``
so the output shape never changes.
"""

from __future__ import annotations

import json
import re
from typing import Dict, List, Optional, Sequence

from .llm import LLM, Message

PATTERNS: Dict[str, str] = {
    "email": r"[\w.+-]+@[\w-]+(?:\.[\w-]+)+",
    "amount": r"(?:EGP|USD|EUR|SAR|AED|\$|€|£)\s?\d[\d,]*(?:\.\d+)?|\d[\d,]*(?:\.\d+)?\s?(?:EGP|USD|EUR|SAR|AED)",
    "date": r"\b\d{4}-\d{2}-\d{2}\b|\b\d{1,2}/\d{1,2}/\d{2,4}\b",
    "invoice_id": r"(?-i:\b(?:INV|INVOICE)[- ]?[A-Z0-9]{3,}\b)",
    "order_id": r"(?-i:\b(?:ORD|ORDER)[- ]?[A-Z0-9]{3,}\b)",
    "customer_id": r"(?-i:\b(?:CUST|CUSTOMER)[- ]?[A-Z0-9]{2,}\b)",
    "currency": r"(?-i:\b(?:EGP|USD|EUR|SAR|AED)\b)",
}

PHONE_CANDIDATE = re.compile(r"\+?\d[\d\s\-()]{7,}\d")
DATE_LIKE = re.compile(r"^\d{4}-\d{2}-\d{2}$|^\d{1,2}/\d{1,2}/\d{2,4}$")


def find_phone(text: str) -> Optional[str]:
    """First candidate with at least 9 digits that is not a date."""
    for match in PHONE_CANDIDATE.finditer(text):
        value = match.group(0).strip()
        digits = re.sub(r"\D", "", value)
        if len(digits) >= 9 and not DATE_LIKE.match(value):
            return value
    return None


PROMPT = """Extract these fields from the text: {fields}.

Reply with JSON only, using exactly these keys. Use null for anything the text
does not state. Do not invent values.

Text:
{text}"""


def extract_rules(text: str, fields: Sequence[str]) -> Dict[str, Optional[str]]:
    """First regex match per requested field, ``None`` when absent."""
    result: Dict[str, Optional[str]] = {}
    for name in fields:
        if name == "phone":
            result[name] = find_phone(text)
            continue
        pattern = PATTERNS.get(name)
        match = re.search(pattern, text, re.IGNORECASE) if pattern else None
        result[name] = match.group(0).strip().rstrip(".,;") if match else None
    return result


def _parse(reply: str, fields: Sequence[str]) -> Optional[Dict[str, Optional[str]]]:
    match = re.search(r"\{.*\}", reply, re.DOTALL)
    if not match:
        return None
    try:
        data = json.loads(match.group(0))
    except json.JSONDecodeError:
        return None
    if not isinstance(data, dict):
        return None
    return {name: (None if data.get(name) in (None, "", "null") else str(data[name])) for name in fields}


def extract(
    text: str,
    fields: Sequence[str],
    llm: Optional[LLM] = None,
) -> Dict[str, object]:
    """Return the requested fields, plus which method filled them."""
    fields = list(fields)
    values = extract_rules(text, fields)
    missing = [name for name in fields if values.get(name) is None]
    method = "rules"
    if missing and llm is not None and not llm.is_mock:
        prompt = PROMPT.format(fields=", ".join(missing), text=text.strip()[:6000])
        try:
            filled = _parse(llm.complete([Message("user", prompt)], temperature=0.0), missing)
        except Exception:
            filled = None
        if filled:
            values.update({k: v for k, v in filled.items() if values.get(k) is None})
            method = "rules+llm"
    elif missing:
        method = "rules"
    values["_method"] = method
    return values
