from __future__ import annotations

import math
import random
import re
from typing import Iterable


INTEGER_TOKEN_RE = re.compile(r"-?\d+")
COUNT_VAR_RE = re.compile(
    r"\b(?:n|m|k|q|t|len|length|size)\b\s*(?:<=?|≤|<|=)\s*(\d+(?:\^\d+|\*\*\d+)?)",
    re.IGNORECASE,
)
RANGE_RE = re.compile(
    r"(-?\d+(?:\^\d+|\*\*\d+)?)\s*(?:<=?|≤|<)\s*[A-Za-z_][A-Za-z0-9_\[\]]*\s*(?:<=?|≤|<)\s*(-?\d+(?:\^\d+|\*\*\d+)?)"
)


def _parse_number_literal(token: str) -> int:
    token = token.strip()
    if "^" in token:
        base, exp = token.split("^", 1)
        return int(base) ** int(exp)
    if "**" in token:
        base, exp = token.split("**", 1)
        return int(base) ** int(exp)
    return int(token)


def extract_integer_bounds(text: str) -> tuple[int, int, int]:
    """Trả về (minimum, maximum, count_maximum) từ chuỗi constraints."""
    lowers: list[int] = []
    uppers: list[int] = []

    for low_str, high_str in RANGE_RE.findall(text):
        try:
            lowers.append(_parse_number_literal(low_str))
            uppers.append(_parse_number_literal(high_str))
        except ValueError:
            continue

    raw_numbers = [int(v) for v in INTEGER_TOKEN_RE.findall(text)]
    positive_all = [v for v in raw_numbers if v > 0]

    if uppers:
        maximum = min(max(uppers), 10**6)
    elif positive_all:
        maximum = min(max(positive_all), 10**6)
    else:
        maximum = 100

    has_negative = bool(re.search(r"\b(?:negative|âm)\b", text, re.IGNORECASE)) or any(
        v < 0 for v in lowers
    )
    if lowers:
        minimum = max(min(lowers), -(10**6))
    elif has_negative:
        negatives = [v for v in raw_numbers if v < 0]
        minimum = max(min(negatives), -(10**6)) if negatives else -100
    elif re.search(r"\b(?:positive|nguyên dương)\b", text, re.IGNORECASE):
        minimum = 1
    else:
        minimum = 0

    if minimum > maximum:
        minimum = 0 if maximum >= 0 else maximum

    # Giới hạn riêng cho biến đếm/kích thước (N, M, T, Q)
    count_limits: list[int] = []
    for cap_str in COUNT_VAR_RE.findall(text):
        try:
            count_limits.append(_parse_number_literal(cap_str))
        except ValueError:
            continue

    if count_limits:
        count_max = min(max(count_limits), 10**5)
    else:
        count_max = min(maximum, 10**4)

    return minimum, maximum, max(1, count_max)


def _bounded_random(rng: random.Random, minimum: int, maximum: int) -> int:
    if minimum >= maximum:
        return minimum
    return rng.randint(minimum, maximum)


def _replace_integer_tokens(template: str, replacements: Iterable[int]) -> str:
    values = iter(replacements)
    return INTEGER_TOKEN_RE.sub(lambda _: str(next(values, 0)), template)


class DeterministicTestcaseGenerator:
    def __init__(self, seed: int = 42) -> None:
        self.seed = seed
        self.rng = random.Random(seed)

    def _deduplicate_cases(
        self,
        candidates: list[dict[str, str]],
        target: int = 10,
    ) -> list[dict[str, str]]:
        unique: list[dict[str, str]] = []
        seen: set[str] = set()
        for item in candidates:
            stdin = item["stdin"].strip()
            if stdin and stdin not in seen:
                seen.add(stdin)
                unique.append({"type": item["type"], "stdin": stdin})
            if len(unique) >= target:
                break
        return unique

    def _generate_string_cases(
        self,
        samples: list[dict[str, object]],
        template: str,
        constraints: str,
    ) -> list[dict[str, str]]:
        length_limit = 20
        constraint_match = re.search(
            r"(?:size|length|len|độ dài)\s*(?:<=?|≤|<|maximum|max)\s*(\d+)",
            constraints,
            re.IGNORECASE,
        )
        if constraint_match:
            length_limit = max(1, min(int(constraint_match.group(1)), 1000))

        lines = template.splitlines()
        alpha_tokens = re.findall(r"[A-Za-z]+", template)
        base_word = alpha_tokens[0] if alpha_tokens else "abc"

        def random_word(length: int, alphabet: str = "abcdefghijklmnopqrstuvwxyz") -> str:
            return "".join(self.rng.choice(alphabet) for _ in range(max(1, length)))

        def adapt_shape(word_fn) -> str:
            if len(lines) > 1 or " " in template:
                out_lines: list[str] = []
                for line in lines:
                    parts = line.split(" ")
                    out_lines.append(
                        " ".join(
                            word_fn(max(1, min(len(p), length_limit))) if re.search(r"[A-Za-z]", p) else p
                            for p in parts
                        )
                    )
                return "\n".join(out_lines)
            return word_fn(length_limit)

        candidates: list[dict[str, str]] = [{"type": "normal", "stdin": template}]
        if len(samples) > 1 and isinstance(samples[1], dict):
            second_stdin = str(samples[1].get("stdin") or "").strip()
            if second_stdin:
                candidates.append({"type": "normal", "stdin": second_stdin})

        half = max(1, length_limit // 2)
        palindrome_half = random_word(half)
        palindrome = (palindrome_half + palindrome_half[::-1])[:length_limit]

        candidates.extend(
            [
                {"type": "normal", "stdin": adapt_shape(lambda _: base_word[:length_limit])},
                {"type": "boundary", "stdin": adapt_shape(lambda _: "a")},
                {"type": "boundary", "stdin": adapt_shape(lambda l: "z" * l)},
                {"type": "edge", "stdin": adapt_shape(lambda l: "a" * l)},
                {"type": "edge", "stdin": palindrome},
                {
                    "type": "edge",
                    "stdin": template.swapcase() if template.swapcase() != template else template.upper(),
                },
                {"type": "random", "stdin": adapt_shape(lambda l: random_word(min(l, 5)))},
                {"type": "random", "stdin": adapt_shape(lambda l: random_word(min(l, 12)))},
                {
                    "type": "random",
                    "stdin": adapt_shape(
                        lambda l: random_word(min(l, 18), "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ")
                    ),
                },
                {"type": "stress", "stdin": adapt_shape(lambda l: random_word(l))},
            ]
        )

        # Chọn ứng viên theo hạn mức từng nhóm (2 normal, 2 boundary, 2 edge, 3 random, 1 stress)
        quotas = [("normal", 2), ("boundary", 2), ("edge", 2), ("random", 3), ("stress", 1)]
        unique: list[dict[str, str]] = []
        seen: set[str] = set()
        for kind, limit in quotas:
            picked = 0
            for item in candidates:
                if item["type"] != kind:
                    continue
                stdin = item["stdin"].strip()
                if stdin and stdin not in seen:
                    seen.add(stdin)
                    unique.append({"type": kind, "stdin": stdin})
                    picked += 1
                    if picked >= limit:
                        break

        # Nếu nhóm nào thiếu mẫu duy nhất, lấy bù từ các ứng viên còn lại chưa trùng
        if len(unique) < 10:
            for item in candidates:
                stdin = item["stdin"].strip()
                if stdin and stdin not in seen:
                    seen.add(stdin)
                    unique.append({"type": item["type"], "stdin": stdin})
                    if len(unique) >= 10:
                        break
        index = 1
        while len(unique) < 10:
            filler = f"{random_word(max(1, length_limit - 3))}{index:03d}"[:length_limit]
            if all(c["stdin"] != filler for c in unique):
                unique.append({"type": "random", "stdin": filler})
            index += 1
        return unique[:10]

    def _build_ai_edge_candidates(
        self,
        edge_hints: list[str],
        template: str,
        token_count: int,
        minimum: int,
        maximum: int,
        finalize_vector,
    ) -> list[dict[str, str]]:
        """Convert AI-suggested edge_cases text hints into safe bounded integer candidates."""
        out: list[dict[str, str]] = []
        for raw_hint in edge_hints:
            hint = str(raw_hint or "").strip()
            if not hint:
                continue
            low = hint.lower()
            nums = [int(v) for v in INTEGER_TOKEN_RE.findall(hint)]
            clamped = [max(minimum, min(maximum, v)) for v in nums]
            if len(clamped) == token_count:
                out.append({"type": "edge", "stdin": _replace_integer_tokens(template, finalize_vector(clamped))})
                continue
            if any(k in low for k in ("all zero", "all 0", "zeros", "toàn 0")):
                if minimum <= 0 <= maximum:
                    out.append({"type": "edge", "stdin": _replace_integer_tokens(template, finalize_vector([0] * token_count))})
                    continue
            if any(k in low for k in ("all max", "maximum", "upper bound", "giá trị lớn nhất")):
                out.append({"type": "edge", "stdin": _replace_integer_tokens(template, finalize_vector([maximum] * token_count))})
                continue
            if any(k in low for k in ("all min", "minimum", "lower bound", "giá trị nhỏ nhất")):
                out.append({"type": "edge", "stdin": _replace_integer_tokens(template, finalize_vector([minimum] * token_count))})
                continue
            if any(k in low for k in ("equal", "duplicate", "same value", "bằng nhau")):
                val = clamped[0] if clamped else max(minimum, min(maximum, (minimum + maximum) // 2))
                out.append({"type": "edge", "stdin": _replace_integer_tokens(template, finalize_vector([val] * token_count))})
                continue
            if len(clamped) == 1:
                out.append({"type": "edge", "stdin": _replace_integer_tokens(template, finalize_vector([clamped[0]] * token_count))})
        return out

    def generate(
        self,
        description: dict[str, object],
        ai_analysis: dict[str, object] | None = None,
    ) -> list[dict[str, str]]:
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
        ai_edge_hints: list[str] = []
        if isinstance(ai_analysis, dict) and not ai_analysis.get("insufficient_specification"):
            ai_constraints = ai_analysis.get("constraints")
            if isinstance(ai_constraints, list):
                extra = "\n".join(str(c).strip() for c in ai_constraints if str(c).strip())
                if extra:
                    constraints = f"{constraints}\n{extra}".strip()
            raw_edges = ai_analysis.get("edge_cases")
            if isinstance(raw_edges, list):
                ai_edge_hints = [str(e).strip() for e in raw_edges if str(e).strip()]

        integer_tokens = [int(value) for value in INTEGER_TOKEN_RE.findall(template)]
        has_letters = bool(re.search(r"[A-Za-z]", template))

        if not integer_tokens or has_letters:
            return self._generate_string_cases(samples, template, constraints)

        minimum, maximum, count_max = extract_integer_bounds(constraints)
        token_count = len(integer_tokens)

        # Kiểm tra xem token đầu tiên có đóng vai trò là số lượng phần tử N (khớp số phần tử phía sau) không
        first_is_count = (
            token_count >= 3
            and integer_tokens[0] > 0
            and (
                integer_tokens[0] == token_count - 1
                or (token_count - 1) % integer_tokens[0] == 0
            )
        )

        def finalize_vector(raw_values: list[int]) -> list[int]:
            adjusted = list(raw_values)
            if first_is_count:
                # Bảo toàn nguyên vẹn token đếm N ở đầu để không phá vỡ cấu trúc đọc N phần tử của đề
                adjusted[0] = integer_tokens[0]
            return adjusted

        candidates: list[dict[str, str]] = [{"type": "normal", "stdin": template}]
        if len(samples) > 1 and isinstance(samples[1], dict):
            second_stdin = str(samples[1].get("stdin") or "").strip()
            if second_stdin:
                candidates.append({"type": "normal", "stdin": second_stdin})

        near_min = min(maximum, minimum + 1)
        near_max = max(minimum, maximum - 1)
        mid_val = (minimum + maximum) // 2

        def build_vec(fn) -> list[int]:
            return finalize_vector([fn(i) for i in range(token_count)])

        special_edges: list[list[int]] = [
            build_vec(lambda _: minimum),
            build_vec(lambda _: maximum),
            build_vec(lambda i: near_min if i % 2 == 0 else near_max),
            build_vec(lambda i: maximum if i % 2 == 0 else minimum),
            build_vec(lambda _: mid_val),
        ]

        # Bổ sung giá trị 0 / 1 / -1 nếu thuộc miền hợp lệ để bắt lỗi chia 0 hoặc off-by-one
        for pivot in (0, 1, -1):
            if minimum <= pivot <= maximum:
                special_edges.append(build_vec(lambda _: pivot))

        # Sắp xếp tăng dần / giảm dần để bắt lỗi giả định mảng đã sort
        sorted_asc = finalize_vector(
            sorted(_bounded_random(self.rng, minimum, maximum) for _ in range(token_count))
        )
        sorted_desc = finalize_vector(
            sorted((_bounded_random(self.rng, minimum, maximum) for _ in range(token_count)), reverse=True)
        )

        ai_edge_candidates = self._build_ai_edge_candidates(
            ai_edge_hints, template, token_count, minimum, maximum, finalize_vector
        )
        candidates.extend(ai_edge_candidates)
        candidates.extend(
            [
                {
                    "type": "normal",
                    "stdin": _replace_integer_tokens(
                        template, build_vec(lambda _: _bounded_random(self.rng, minimum, min(maximum, max(10, count_max))))
                    ),
                },
                {"type": "boundary", "stdin": _replace_integer_tokens(template, special_edges[0])},
                {"type": "boundary", "stdin": _replace_integer_tokens(template, special_edges[1])},
                {"type": "edge", "stdin": _replace_integer_tokens(template, special_edges[2])},
                {"type": "edge", "stdin": _replace_integer_tokens(template, special_edges[3])},
                {"type": "edge", "stdin": _replace_integer_tokens(template, sorted_desc)},
                {"type": "edge", "stdin": _replace_integer_tokens(template, sorted_asc)},
            ]
        )

        for vec in special_edges[4:]:
            candidates.append({"type": "edge", "stdin": _replace_integer_tokens(template, vec)})

        for _ in range(4):
            candidates.append(
                {
                    "type": "random",
                    "stdin": _replace_integer_tokens(
                        template, build_vec(lambda _: _bounded_random(self.rng, minimum, maximum))
                    ),
                }
            )

        candidates.append(
            {
                "type": "stress",
                "stdin": _replace_integer_tokens(
                    template, build_vec(lambda i: maximum if i % 3 != 0 else near_max)
                ),
            }
        )

        # Chọn ứng viên theo hạn mức từng nhóm (2 normal, 2 boundary, 2 edge, 3 random, 1 stress)
        quotas = [("normal", 2), ("boundary", 2), ("edge", 2), ("random", 3), ("stress", 1)]
        unique: list[dict[str, str]] = []
        seen: set[str] = set()
        for kind, limit in quotas:
            picked = 0
            for item in candidates:
                if item["type"] != kind:
                    continue
                stdin = item["stdin"].strip()
                if stdin and stdin not in seen:
                    seen.add(stdin)
                    unique.append({"type": kind, "stdin": stdin})
                    picked += 1
                    if picked >= limit:
                        break

        # Nếu nhóm nào thiếu mẫu duy nhất, lấy bù từ các ứng viên còn lại chưa trùng
        if len(unique) < 10:
            for item in candidates:
                stdin = item["stdin"].strip()
                if stdin and stdin not in seen:
                    seen.add(stdin)
                    unique.append({"type": item["type"], "stdin": stdin})
                    if len(unique) >= 10:
                        break

        # Fallback nếu miền [minimum, maximum] quá hẹp dẫn đến chưa đủ 10 testcase khác nhau
        attempts = 0
        while len(unique) < 10 and attempts < 40:
            attempts += 1
            vec = build_vec(lambda _: _bounded_random(self.rng, minimum, maximum))
            stdin = _replace_integer_tokens(template, vec)
            if all(c["stdin"] != stdin for c in unique):
                unique.append({"type": "random", "stdin": stdin})

        # Nếu miền giá trị cực hẹp (ví dụ chỉ có 1 biến duy nhất nhận 0 hoặc 1) thì giữ tối đa các case phân biệt
        if len(unique) < 10:
            for item in candidates:
                if len(unique) >= 10:
                    break
                unique.append(item)

        return unique[:10]