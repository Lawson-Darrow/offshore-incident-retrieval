"""Extract description, causes and recommendations from BSEE alert text."""
from __future__ import annotations

import re

BOILERPLATE = re.compile(
    r"^(?:SAFETY ALERT|\s*[-–—]\s*(?:BSEE|MMA)\s*[-–—]\s*|"
    r"Safety Alert No\.?\s*\d+.*|"
    r"(?:Bureau of Safety and Environmental Enforcement|Marine Minerals Administration|"
    r"U\.?S\.? Department of the Interior)\s*|"
    r"Contact\s*:\s*.+|Phone\s*:\s*.+|Date\s*:\s*.+|"
    r"CATEGORY\s*:\s*.+)$",
    re.IGNORECASE,
)
# The first capture group (possibly empty) holds text after a heading colon.
HEADINGS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("description", re.compile(
        r"^(?:background|incident(?:\s+(?:#?\d+|description|overview|summary|details))?|"
        r"overview|incident details)\s*:\s*(.*)$", re.I)),
    ("causes", re.compile(
        r"^(?:(?:incident\s+#?\d+\s+)?(?:incident findings?|investigation findings?|"
        r"findings?|contributing factors?|contributing causes?(?: for [^:]+ include)?|root causes?|causal factors?|causes?)|"
        r"incident analysis)\s*(?::\s*(.*)|$)", re.I)),
    ("corrective_actions", re.compile(
        r"^(?:recommendations?|recommended actions?|corrective actions?|"
        r"preventive measures?|lessons learned)\s*:\s*(.*)$", re.I)),
)
ACTIONS_START = re.compile(
    r"^(?:"
    r"(?:to (?:help )?prevent (?:similar|future) incidents[^\n]*?)?"
    r"(?:BSEE|MMA|the Bureau of Safety and Environmental Enforcement) recommends\b.*|"
    r"(?:therefore,?\s*)?(?:BSEE|MMA|the Bureau of Safety and Environmental Enforcement) recommends\b.*|"
    r"(?:therefore,?\s*)?(?:operators?\s+(?:and\s+their\s+contractors?\s+)?"
    r"should\s+consider\b.*)|"
    r"(?:the following )?recommendations are provided\b.*"
    r")\s*$", re.I,
)
OTHER_SECTION_HEADING = re.compile(r"^(?:additional resources|references|resources)\s*:?\s*$", re.I)
CAUSE_CUES = re.compile(
    r"\b(?:investigat(?:ion|ors?) (?:found|revealed|determined|identified)|"
    r"(?:root|primary|contributing) cause|caused by|resulted from|due to|"
    r"failure to|failed to|contribut(?:ed|ing) to|inadequate|lack of|"
    r"fatigue crack|corrosion)\b", re.I,
)
CLEAN_FOOTER = re.compile(
    r"^(?:A Safety Alert is a tool used by|"
    r"circumstances surrounding a potential safety issue|"
    r"As of July 10, 2026, the Department of (?:the )?Interior)", re.I,
)


def _non_boilerplate_lines(text: str) -> list[str]:
    text = re.sub(r"(Bureau of Safety and Environmental)\s+(Enforcement recommends)", r"\1 \2", text, flags=re.I)
    lines = []
    for raw in text.replace("\f", "\n").splitlines():
        line = re.sub(r"\s+", " ", raw).strip()
        if line and not BOILERPLATE.match(line):
            lines.append(line)
    return lines


def extract_fields(text: str) -> tuple[dict[str, str], dict[str, str]]:
    lines = _non_boilerplate_lines(text)
    sections: dict[str, list[str]] = {"description": [], "causes": [], "corrective_actions": []}
    provenance = {field: "missing" for field in sections}
    current: str | None = "description"
    for line in lines:
        if CLEAN_FOOTER.search(line):
            break
        if OTHER_SECTION_HEADING.match(line):
            current = None
            continue
        heading_found = False
        for field, pattern in HEADINGS:
            match = pattern.match(line)
            if match:
                current, heading_found = field, True
                provenance[field] = "explicit_heading"
                if match.group(1):
                    sections[field].append(match.group(1))
                break
        if heading_found:
            continue
        if ACTIONS_START.match(line):
            current = "corrective_actions"
            provenance["corrective_actions"] = "explicit_recommendation_phrase"
            continue
        if current is None:
            continue
        sections[current].append(line)
        if current == "description" and provenance[current] == "missing":
            provenance[current] = "body_before_sections"

    # Without a findings section, retain only sentences with causal cues.
    if not sections["causes"]:
        narrative = " ".join(sections["description"])
        sentences = re.split(r"(?<=[.!?])\s+(?=[A-Z\u2022])", narrative)
        evidence = [s.strip() for s in sentences if CAUSE_CUES.search(s)]
        if evidence:
            sections["causes"] = evidence[:8]
            provenance["causes"] = "heuristic_cue_sentences"
    for field in sections:
        if not sections[field]:
            provenance[field] = "missing"
    return {f: "\n".join(v).strip() for f, v in sections.items()}, provenance



def enrich_fields(doc: dict) -> dict:
    result = dict(doc)
    fields, methods = extract_fields(result.get("text", ""))
    result["fields"] = fields
    result["field_provenance"] = methods
    return result


def audit(docs: list[dict]) -> dict:
    if not docs:
        raise ValueError("No documents")
    from collections import Counter
    counts = {f: Counter() for f in ("description", "causes", "corrective_actions")}
    for doc in docs:
        methods = doc.get("field_provenance", {})
        for field in counts:
            counts[field][methods.get(field, "missing")] += 1
    return {"documents": len(docs), "field_provenance": {k: dict(v) for k, v in counts.items()}}
