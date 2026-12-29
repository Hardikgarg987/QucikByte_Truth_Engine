"""
conflict_detector.py — Tier 3: Truth Resolver
Updated for QuickBite Food Delivery domain.

Obvious contradictions between Source A (current manual) and Source C (2021 wiki):
  1. Minimum order: Rs. 100 (A) vs Rs. 50 (C)
  2. Free delivery threshold: Rs. 300 (A) vs Rs. 200 (C)
  3. Delivery charge: Rs. 30 (A) vs Rs. 20 (C)
  4. Late delivery credit: Rs. 50 auto (A) vs contact support, agent decides (C)
  5. Late threshold: 30 min late (A) vs 45 min late (C)
  6. Free cancellation window: 3 minutes (A) vs 5 minutes (C)
  7. Restaurant cancellation credit: Rs. 75 (A) vs Rs. 30 (C)
  8. Credit card refund: 5-7 days (A) vs 7-14 days (C)
  9. Pro monthly price: Rs. 149 (A) vs Rs. 99 (C)
  10. Pro annual price: Rs. 999 (A) vs Rs. 799 (C)
  11. Pro refund window: 7 days (A) vs 3 days (C)
  12. COD limit: Rs. 1,000 (A) vs Rs. 2,000 (C)
  13. COD handling fee: Rs. 10 (A) vs free (C)
  14. Delivery partner min age: 18 (A) vs 21 (C)
  15. Delivery partner base pay: Rs. 25 (A) vs Rs. 15 (C)
"""

import re
from dataclasses import dataclass
from typing import Optional


@dataclass
class ConflictReport:
    topic:           str
    source_winner:   str
    source_loser:    str
    winner_priority: int
    loser_priority:  int
    winner_label:    str
    loser_label:     str
    winner_value:    str
    loser_value:     str
    winner_snippet:  str
    loser_snippet:   str
    conflict_type:   str
    resolution:      str

    def to_dict(self) -> dict:
        return {
            "topic":         self.topic,
            "conflict_type": self.conflict_type,
            "authoritative": {"source": self.source_winner, "label": self.winner_label, "value": self.winner_value},
            "conflicting":   {"source": self.source_loser,  "label": self.loser_label,  "value": self.loser_value},
            "resolution":    self.resolution,
        }

    def to_cli_string(self) -> str:
        return (
            f"\n  ⚠  CONFLICT DETECTED\n"
            f"  Topic        : {self.topic}\n"
            f"  Source {self.source_winner} [Priority {self.winner_priority}] states : {self.winner_value}\n"
            f"  Source {self.source_loser} [Priority {self.loser_priority}] states : {self.loser_value}\n"
            f"  → {self.resolution}\n"
        )


# ─────────────────────────────────────────────────────────────────────────────
# PATTERNS — QuickBite Food Delivery domain
# ─────────────────────────────────────────────────────────────────────────────

NUMERIC_PATTERNS = [
    {
        "topic":   "Minimum Order Value",
        "pattern": re.compile(r'Rs\.\s*(\d+).*?minimum order|minimum order.*?Rs\.\s*(\d+)', re.IGNORECASE),
        "unit":    "Rs. minimum order",
        "exclude": None,
    },
    {
        "topic":   "Free Delivery Threshold",
        "pattern": re.compile(r'(?:above|over)\s*Rs\.\s*(\d+).*?free delivery|free delivery.*?(?:above|over)\s*Rs\.\s*(\d+)', re.IGNORECASE),
        "unit":    "Rs. order value",
        "exclude": None,
    },
    {
        "topic":   "Late Delivery Compensation Credit",
        "pattern": re.compile(r'Rs\.\s*(\d+).*?(?:credit|compensation).*?late|late.*?Rs\.\s*(\d+).*?credit', re.IGNORECASE),
        "unit":    "Rs. credit",
        "exclude": re.compile(r'Rs\.\s*75|Rs\.\s*100|Rs\.\s*150|Rs\.\s*50.*?goodwill', re.IGNORECASE),
    },
    {
        "topic":   "Free Cancellation Window",
        "pattern": re.compile(r'(?:within|cancel.*?free.*?)\s*(\d+)\s*minute', re.IGNORECASE),
        "unit":    "minutes",
        "exclude": re.compile(r'2 hour|scheduled', re.IGNORECASE),
    },
    {
        "topic":   "Restaurant Cancellation Compensation",
        "pattern": re.compile(r'Rs\.\s*(\d+).*?(?:compensation|sorry|restaurant cancel)|(?:restaurant cancel).*?Rs\.\s*(\d+)', re.IGNORECASE),
        "unit":    "Rs. credit",
        "exclude": re.compile(r'Rs\.\s*100|Rs\.\s*150|Rs\.\s*50', re.IGNORECASE),
    },
    {
        "topic":   "QuickBite Pro Monthly Price",
        "pattern": re.compile(r'Rs\.\s*(\d+)\s*per month', re.IGNORECASE),
        "unit":    "Rs. per month",
        "exclude": None,
    },
    {
        "topic":   "QuickBite Pro Annual Price",
        "pattern": re.compile(r'Rs\.\s*(\d+)\s*per year', re.IGNORECASE),
        "unit":    "Rs. per year",
        "exclude": None,
    },
    {
        "topic":   "Cash on Delivery (COD) Order Limit",
        "pattern": re.compile(r'(?:COD|cash on delivery).*?(?:up to|upto)\s*Rs\.\s*(\d+)|(?:up to|upto)\s*Rs\.\s*(\d+).*?(?:COD|cash)', re.IGNORECASE),
        "unit":    "Rs. COD limit",
        "exclude": None,
    },
    {
        "topic":   "Delivery Partner Minimum Age",
        "pattern": re.compile(r'(?:age|years old|above|least)\s*[:\-]?\s*(\d+)\s*years?|(\d+)\s*years?\s*(?:or above|old|minimum)', re.IGNORECASE),
        "unit":    "years old",
        "exclude": re.compile(r'30 consecutive|10 business|7 business|3 business|48 hours|24 hours', re.IGNORECASE),
    },
    {
        "topic":   "Delivery Partner Base Pay Per Delivery",
        "pattern": re.compile(r'Rs\.\s*(\d+)\s*per delivery', re.IGNORECASE),
        "unit":    "Rs. per delivery",
        "exclude": re.compile(r'Rs\.\s*15\s*extra|bonus', re.IGNORECASE),
    },
]

KEYWORD_PATTERNS = [
    {
        "topic":     "Late Delivery Credit — Automatic vs Manual",
        "keyword_a": re.compile(r'automatically added|applied automatically|no need to contact', re.IGNORECASE),
        "keyword_b": re.compile(r'contact support.*?credit|credit.*?decided by.*?agent|goodwill credit', re.IGNORECASE),
        "value_a":   "Rs. 50 credit is automatically added to your account — no need to contact support",
        "value_b":   "Contact support for a goodwill credit — amount decided by the support agent",
    },
    {
        "topic":     "COD Handling Fee",
        "keyword_a": re.compile(r'COD handling fee.*?Rs\.\s*10|Rs\.\s*10.*?COD handling', re.IGNORECASE),
        "keyword_b": re.compile(r'no extra charge.*?cash|no.*?charge.*?paying by cash', re.IGNORECASE),
        "value_a":   "A COD handling fee of Rs. 10 applies to all cash orders",
        "value_b":   "There is no extra charge for paying by cash",
    },
    {
        "topic":     "QuickBite Pro Refund Window",
        "keyword_a": re.compile(r'(?:within|cancel within)\s*7\s*days.*?(?:refund|pro)', re.IGNORECASE),
        "keyword_b": re.compile(r'(?:within|cancel within)\s*3\s*days.*?(?:refund|pro)', re.IGNORECASE),
        "value_a":   "Full refund if cancelled within 7 days without using any Pro benefits",
        "value_b":   "Full refund if cancelled within 3 days without using any Pro benefits",
    },
]

PROCEDURAL_PATTERNS = [
    {
        "topic":   "Credit Card Refund Timeline",
        "pattern": re.compile(r'credit card.*?(\d+)\s*to\s*(\d+)\s*business days|(\d+)\s*to\s*(\d+)\s*business days.*?credit card', re.IGNORECASE),
        "unit":    "business days",
        "exclude": None,
    },
]


# ─────────────────────────────────────────────────────────────────────────────
# CORE DETECTION ENGINE
# ─────────────────────────────────────────────────────────────────────────────

def detect_conflicts(retrieved_chunks: list[dict]) -> list[ConflictReport]:
    conflicts: list[ConflictReport] = []

    pairs = [
        (ci, cj)
        for idx_i, ci in enumerate(retrieved_chunks)
        for idx_j, cj in enumerate(retrieved_chunks)
        if idx_i < idx_j
        and ci["metadata"].get("source") != cj["metadata"].get("source")
    ]

    for chunk_x, chunk_y in pairs:
        if chunk_x["metadata"].get("priority", 9) > chunk_y["metadata"].get("priority", 9):
            chunk_x, chunk_y = chunk_y, chunk_x
        conflicts.extend(_check_numeric(chunk_x, chunk_y))
        conflicts.extend(_check_procedural(chunk_x, chunk_y))
        conflicts.extend(_check_keywords(chunk_x, chunk_y))

    seen: set[str] = set()
    unique: list[ConflictReport] = []
    for c in conflicts:
        if c.topic not in seen:
            seen.add(c.topic)
            unique.append(c)
    return unique


def _extract_flat(pattern, text, exclude=None):
    if exclude:
        for ex in (exclude.findall(text) or []):
            if isinstance(ex, str):
                text = text.replace(ex, "")
    matches = pattern.findall(text)
    flat = []
    for m in matches:
        if isinstance(m, tuple):
            flat.extend([x for x in m if x])
        else:
            flat.append(m)
    return list(set(flat))


def _format_value(values, unit):
    value = ", ".join(values)
    if unit.startswith("Rs. "):
        return f"Rs. {value} {unit[4:]}"
    return f"{value} {unit}"


def _check_numeric(high_auth, low_auth):
    results = []
    for spec in NUMERIC_PATTERNS:
        vals_h = _extract_flat(spec["pattern"], high_auth["text"], spec.get("exclude"))
        vals_l = _extract_flat(spec["pattern"], low_auth["text"],  spec.get("exclude"))
        if vals_h and vals_l and not set(vals_h).intersection(set(vals_l)):
            results.append(_build_report(
                topic=spec["topic"], conflict_type="numeric",
                high_auth=high_auth, low_auth=low_auth,
                winner_value=_format_value(vals_h, spec["unit"]),
                loser_value=_format_value(vals_l, spec["unit"]),
                meta_h=high_auth["metadata"], meta_l=low_auth["metadata"],
            ))
    return results


def _check_procedural(high_auth, low_auth):
    results = []
    for spec in PROCEDURAL_PATTERNS:
        vals_h = _extract_flat(spec["pattern"], high_auth["text"], spec.get("exclude"))
        vals_l = _extract_flat(spec["pattern"], low_auth["text"],  spec.get("exclude"))
        if vals_h and vals_l and not set(vals_h).intersection(set(vals_l)):
            results.append(_build_report(
                topic=spec["topic"], conflict_type="procedural",
                high_auth=high_auth, low_auth=low_auth,
                winner_value=f"{', '.join(vals_h)} {spec['unit']}",
                loser_value=f"{', '.join(vals_l)} {spec['unit']}",
                meta_h=high_auth["metadata"], meta_l=low_auth["metadata"],
            ))
    return results


def _check_keywords(high_auth, low_auth):
    results = []
    text_h, text_l = high_auth["text"], low_auth["text"]
    for spec in KEYWORD_PATTERNS:
        if spec["keyword_a"].search(text_h) and spec["keyword_b"].search(text_l):
            results.append(_build_report(
                topic=spec["topic"], conflict_type="keyword",
                high_auth=high_auth, low_auth=low_auth,
                winner_value=spec["value_a"], loser_value=spec["value_b"],
                meta_h=high_auth["metadata"], meta_l=low_auth["metadata"],
            ))
        elif spec["keyword_b"].search(text_h) and spec["keyword_a"].search(text_l):
            results.append(_build_report(
                topic=spec["topic"], conflict_type="keyword",
                high_auth=high_auth, low_auth=low_auth,
                winner_value=spec["value_a"], loser_value=spec["value_b"],
                meta_h=high_auth["metadata"], meta_l=low_auth["metadata"],
            ))
    return results


def _build_report(topic, conflict_type, high_auth, low_auth,
                  winner_value, loser_value, meta_h, meta_l):
    src_w = meta_h.get("source", "?")
    src_l = meta_l.get("source", "?")
    pri_w = meta_h.get("priority", 9)
    note  = " The wiki is from 2021 and is outdated." if src_l == "C" else f" Source {src_l} entry may be outdated."
    return ConflictReport(
        topic=topic, conflict_type=conflict_type,
        source_winner=src_w, source_loser=src_l,
        winner_priority=pri_w, loser_priority=meta_l.get("priority", 9),
        winner_label=meta_h.get("label", "Unknown"),
        loser_label=meta_l.get("label", "Unknown"),
        winner_value=winner_value, loser_value=loser_value,
        winner_snippet=high_auth["text"][:200],
        loser_snippet=low_auth["text"][:200],
        resolution=f"Applying Source {src_w} (Priority {pri_w}).{note}",
    )
