from __future__ import annotations

import random
import re
from typing import Iterable


INTEGER_TOKEN_RE = re.compile(r"-?\d+")


def extract_integer_bounds(text: str) -> tuple[int, int]:
    numbers = [int(value) for value in re.findall(r"-?\d+", text)]
    positive = [value for value in numbers if value >= 0]
    if positive:
        maximum = min(max(positive), 10**6)
    else:
        maximum = 100
    minimum = 0
    if re.search(r"\bnegative|âm\b", text, re.IGNORECASE):
        negative = [value for value in numbers if value < 0]
        if negative:
            minimum = max(min(negative), -(10**6))
    return minimum, maximum


def _bounded_random(rng: random.Random, minimum: int, maximum: int) -> int:
    if minimum > maximum:
        minimum, maximum = 0, maximum
    return rng.randint(minimum, maximum)


def _replace_integer_tokens(template: str, replacements: Iterable[int]) -> str:
    values = iter(replacements)
    return INTEGER_TOKEN_RE.sub(lambda _: str(next(values, 0)), template)


class DeterministicTestcaseGenerator:
    def __init__(self, seed: int = 42) -> None:
        self.seed = seed
        self.rng = random.Random(seed)

    def generate(self, description: dict[str, object]) -> list[dict[str, str]]:
        samples = description.get("sample_testcases") or []
        if not isinstance(samples, list) or not samples:
            return []
        first = samples[0]
        if not isinstance(first, dict):
            return []
        template = str(first.get("stdin") or "").strip()
        if not template:
            return []

        constraints = str(description.get("constraints") or "")
        integer_tokens = [int(value) for value in INTEGER_TOKEN_RE.findall(template)]
        looks_like_string = bool(re.search(r"[A-Za-z]", template)) and (
            "\n" not in template and "," not in template and template.count(" ") == 0
        )
        if not integer_tokens or looks_like_string:
            length_limit = 20
            constraint_match = re.search(
                r"(?:size|length|len|độ dài|size)\s*(?:<=?|≤|maximum|max)\s*(\d+)",
                constraints,
                re.IGNORECASE,
            )
            if constraint_match:
                length_limit = min(int(constraint_match.group(1)), 1000)
            alpha = re.findall(r"[A-Za-z]+", template)
            normal = alpha[0] if alpha else "a"
            cases = [
                {"type": "normal", "stdin": template},
                {"type": "normal", "stdin": normal},
                {"type": "boundary", "stdin": "a"},
                {"type": "boundary", "stdin": "z" * length_limit},
                {"type": "edge", "stdin": "a" * length_limit},
                {"type": "edge", "stdin": normal.upper() if normal.islower() else normal.lower()},
                {"type": "random", "stdin": "".join(chr(97 + self.rng.randrange(26)) for _ in range(min(length_limit, 5)))},
                {"type": "random", "stdin": "".join(chr(97 + self.rng.randrange(26)) for _ in range(min(length_limit, 10)))},
                {"type": "random", "stdin": "".join(chr(97 + self.rng.randrange(26)) for _ in range(min(length_limit, 15)))},
                {"type": "stress", "stdin": "a" * length_limit},
            ]
            unique: list[dict[str, str]] = []
            used: set[str] = set()
            for case in cases:
                stdin = case["stdin"]
                if stdin not in used:
                    used.add(stdin)
                    unique.append(case)
            index = 1
            while len(unique) < 10:
                candidate = ("ab" * ((length_limit // 2) + 1))[:length_limit]
                candidate = (candidate[: max(0, length_limit - 4)] + f"{index:04d}")[-length_limit:]
                if candidate not in used:
                    used.add(candidate)
                    unique.append({"type": "random", "stdin": candidate})
                index += 1
            return unique[:10]

        minimum, maximum = extract_integer_bounds(constraints)

        cases: list[dict[str, str]] = []
        def add(case_type: str, values: list[int]) -> None:
            stdin = _replace_integer_tokens(template, values)
            cases.append({"type": case_type, "stdin": stdin})

        # Preserve a normal sample shape and vary values within stated/observed bounds.
        add("normal", integer_tokens)
        add(
            "normal",
            [_bounded_random(self.rng, minimum, maximum) for _ in integer_tokens],
        )

        add("boundary", [minimum for _ in integer_tokens])
        add("boundary", [maximum for _ in integer_tokens])

        add("edge", [integer_tokens[0] if integer_tokens else minimum for _ in integer_tokens])
        add("edge", [maximum if index % 2 == 0 else minimum for index in range(len(integer_tokens))])

        for _ in range(3):
            add(
                "random",
                [_bounded_random(self.rng, minimum, maximum) for _ in integer_tokens],
            )

        add(
            "stress",
            [maximum if index % 3 else minimum for index in range(len(integer_tokens))],
        )
        return cases[:10]
