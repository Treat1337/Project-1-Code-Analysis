from __future__ import annotations

import html
import re
from html.parser import HTMLParser
from pathlib import Path
from typing import Any


class _StatementParser(HTMLParser):
    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self._heading: str | None = None
        self._pre = 0
        self._capture_heading = False
        self.heading_parts: list[str] = []
        self.sections: dict[str, list[str]] = {}
        self.current_pre: list[str] = []
        self.pre_blocks: list[tuple[str, str]] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if re.match(r"h[1-6]", tag, re.IGNORECASE):
            self._capture_heading = True
            self.heading_parts = []
        elif tag.lower() == "pre":
            self._pre += 1
            self.current_pre = []

    def handle_endtag(self, tag: str) -> None:
        if re.match(r"h[1-6]", tag, re.IGNORECASE) and self._capture_heading:
            heading = re.sub(r"\s+", " ", "".join(self.heading_parts)).strip()
            self._heading = heading
            self.sections.setdefault(heading.lower(), [])
            self._capture_heading = False
        elif tag.lower() == "pre" and self._pre:
            text = re.sub(r"\n{3,}", "\n\n", "".join(self.current_pre)).strip()
            self.pre_blocks.append((self._heading or "", text))
            self._pre -= 1

    def handle_data(self, data: str) -> None:
        if self._capture_heading:
            self.heading_parts.append(data)
        if self._pre:
            self.current_pre.append(data)


def _plain_text(raw_html: str) -> str:
    parser = _StatementParser()
    parser.feed(raw_html)
    text = re.sub(r"<[^>]+>", " ", raw_html)
    text = html.unescape(text)
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def parse_description(path: Path) -> dict[str, Any]:
    raw = path.read_text(encoding="utf-8", errors="replace") if path.is_file() else ""
    parser = _StatementParser()
    parser.feed(raw)

    sections: dict[str, str] = {}
    current_heading = ""
    # Reuse heading/pre associations without assuming one fixed HTML template.
    for heading, text in parser.pre_blocks:
        if heading:
            sections.setdefault(heading.lower(), text)

    lower_text = _plain_text(raw).lower()
    constraint_text = ""
    for key, value in sections.items():
        if "constraint" in key or "restr" in key:
            constraint_text = value
            break
    if not constraint_text:
        match = re.search(
            r"(?:constraints?|制約)\s*(.{0,2500}?)(?=(?:input|output|sample|example)\b)",
            lower_text,
            re.IGNORECASE | re.DOTALL,
        )
        if match:
            constraint_text = match.group(1).strip()

    samples: list[tuple[str, str]] = []
    input_number: dict[int, str] = {}
    output_number: dict[int, str] = {}
    for heading, text in parser.pre_blocks:
        input_match = re.search(r"sample\s*input\s*(\d+)", heading, re.IGNORECASE)
        output_match = re.search(
            r"(?:output.*?sample\s*input|sample\s*output)\s*(\d+)",
            heading,
            re.IGNORECASE,
        )
        if input_match:
            input_number[int(input_match.group(1))] = text
        elif output_match:
            output_number[int(output_match.group(1))] = text
    for number in sorted(set(input_number) & set(output_number)):
        samples.append((input_number[number], output_number[number]))
    if not samples:
        heading_text = [(h, t) for h, t in parser.pre_blocks]
        for index, (heading, text) in enumerate(heading_text):
            if re.search(r"(?:sample\s*input|input\s*format)", heading, re.IGNORECASE) and "output" not in heading.lower():
                for next_heading, next_text in heading_text[index + 1 :]:
                    if re.search(r"output", next_heading, re.IGNORECASE) and re.search(r"sample", next_heading, re.IGNORECASE):
                        samples.append((text, next_text))
                        break
    samples = list(dict.fromkeys(samples))

    integer_ranges = re.findall(
        r"(?<![\w])(-?\d+)\s*(?:<=|≦|≤)\s*[A-Za-z_][A-Za-z0-9_]*\s*(?:<=|≦|≤)\s*(-?\d+)",
        constraint_text,
    )
    ranges = [{"min": int(a), "max": int(b)} for a, b in integer_ranges]
    max_numbers = re.findall(r"\b(?:<=?|<|maximum|max(?:imum)?|up to)\s*(10\s*\^?\s*\{?\d+\}?|\d{1,18})", constraint_text, re.IGNORECASE)

    return {
        "title": next((h for h in parser.sections if h and h not in {"input", "output", "constraints"}), path.stem),
        "text": _plain_text(raw),
        "constraints": constraint_text,
        "ranges": ranges,
        "sample_testcases": [{"stdin": i, "stdout": o} for i, o in samples],
        "has_specification": bool(raw.strip()),
    }
