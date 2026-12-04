"""ISO 6346 check-digit arithmetic for container identification numbers.

A container number is 11 characters::

    CSQU 305438 3
    ^^^^ ^^^^^^ ^
    |    |      +-- check digit
    |    +--------- 6 serial digits
    +-------------- 4 letters (3 owner code + 1 equipment category)

The check digit is the weighted sum of the first ten characters modulo 11,
where letter values start at 10 and increment while skipping every multiple
of 11 (11, 22, 33 are never assigned).  Weights are ``2 ** i`` for the i-th
character.  A remainder of 10 is written as the digit ``0``.
"""

from __future__ import annotations

from dataclasses import dataclass, field

LETTERS = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
DIGITS = "0123456789"
CODE_LENGTH = 11
_WEIGHTS: tuple[int, ...] = tuple(2**i for i in range(10))


def _build_letter_values() -> dict[str, int]:
    """Return the ISO 6346 value of every letter, skipping multiples of 11."""
    values: dict[str, int] = {}
    value = 10
    for letter in LETTERS:
        while value % 11 == 0:
            value += 1
        values[letter] = value
        value += 1
    return values


LETTER_VALUES: dict[str, int] = _build_letter_values()

#: Characters allowed at each of the 11 positions.
POSITION_CHARSET: tuple[str, ...] = (LETTERS,) * 4 + (DIGITS,) * 7


def char_value(ch: str) -> int:
    """Return the ISO 6346 numeric value of a single character."""
    if ch in LETTER_VALUES:
        return LETTER_VALUES[ch]
    if ch in DIGITS:
        return int(ch)
    raise ValueError(f"character {ch!r} is not part of the ISO 6346 alphabet")


def check_digit(first_ten: str) -> int:
    """Compute the check digit for the first ten characters."""
    if len(first_ten) != 10:
        raise ValueError(f"expected 10 characters, got {len(first_ten)}")
    total = 0
    for ch, weight in zip(first_ten, _WEIGHTS, strict=True):
        total += char_value(ch) * weight
    remainder = total % 11
    return 0 if remainder == 10 else remainder


def is_valid(code: str) -> bool:
    """Return ``True`` when *code* is a well-formed ISO 6346 container number."""
    if len(code) != CODE_LENGTH:
        return False
    if not code[:4].isalpha() or not code[4:].isdigit():
        return False
    return check_digit(code[:10]) == int(code[10])


def is_valid_structure(code: str) -> bool:
    """Return ``True`` when *code* has the 4-letters + 7-digits shape."""
    return len(code) == CODE_LENGTH and code[:4].isalpha() and code[4:].isdigit()


def format_code(code: str) -> str:
    """Return the code in the human readable ``ABCU 123456 7`` form."""
    return f"{code[:4]} {code[4:10]} {code[10:]}"


@dataclass(frozen=True, slots=True)
class RepairResult:
    """Outcome of a checksum-aware repair attempt."""

    code: str
    changed: bool
    strategy: str
    n_valid_candidates: int = 0
    edits: tuple[tuple[int, str, str], ...] = field(default_factory=tuple)

    def as_dict(self) -> dict[str, object]:
        """Return a JSON serialisable view of the result."""
        return {
            "code": self.code,
            "changed": self.changed,
            "strategy": self.strategy,
            "n_valid_candidates": self.n_valid_candidates,
            "edits": [f"{i}:{a}->{b}" for i, a, b in self.edits],
        }


def repair_check_digit_only(code: str) -> RepairResult:
    """Force the eleventh character so that the code satisfies the checksum.

    This never guesses the six serial digits; it only trusts the constraint that
    the last character is fully determined by the first ten.
    """
    if len(code) != CODE_LENGTH:
        return RepairResult(code=code, changed=False, strategy="noop")
    body = code[:10]
    if not body[:4].isalpha() or not body[4:].isdigit():
        return RepairResult(code=code, changed=False, strategy="noop")
    expected = str(check_digit(body))
    if code[10] == expected:
        return RepairResult(code=code, changed=False, strategy="check_digit")
    edits = ((10, code[10], expected),)
    return RepairResult(
        code=body + expected,
        changed=True,
        strategy="check_digit",
        n_valid_candidates=1,
        edits=edits,
    )


def repair(
    code: str,
    scores: list[dict[str, float]] | None = None,
    force_valid: bool = False,
) -> RepairResult:
    """Repair *code* using the checksum constraint.

    Three strategies are tried in order of increasing aggressiveness:

    ``noop``
        The code is already valid.
    ``substitute``
        When *scores* are supplied, every single-position substitution that
        restores the checksum is enumerated and the one with the highest
        recogniser likelihood is kept -- but only if it beats the original
        reading.  Without *scores* the substitution is applied only when it is
        the unique candidate.
    ``check_digit``
        Force the eleventh character, which always yields a valid code.  This is
        only used when *force_valid* is set because rewriting the check digit can
        turn a single serial error into two errors.

    Returns a :class:`RepairResult`; ``changed`` is ``False`` when nothing was
    improved.
    """
    if len(code) != CODE_LENGTH:
        return RepairResult(code=code, changed=False, strategy="noop")
    if is_valid(code):
        return RepairResult(code=code, changed=False, strategy="noop")

    candidates = _enumerate_valid_candidates(code)
    if scores is not None and candidates:
        best = _pick_by_likelihood(code, candidates, scores)
        if best is not None and best != code:
            diff = [(i, code[i], best[i]) for i in range(CODE_LENGTH) if code[i] != best[i]]
            return RepairResult(
                code=best,
                changed=True,
                strategy="substitute",
                n_valid_candidates=len(candidates),
                edits=tuple(diff),
            )
    if len(candidates) == 1:
        best = candidates[0]
        diff = [(i, code[i], best[i]) for i in range(CODE_LENGTH) if code[i] != best[i]]
        return RepairResult(
            code=best,
            changed=True,
            strategy="substitute",
            n_valid_candidates=1,
            edits=tuple(diff),
        )
    if force_valid:
        return repair_check_digit_only(code)
    return RepairResult(
        code=code, changed=False, strategy="noop", n_valid_candidates=len(candidates)
    )


def _enumerate_valid_candidates(code: str) -> list[str]:
    """Return every single-character edit of *code* that satisfies the checksum."""
    if len(code) != CODE_LENGTH:
        return []
    out: list[str] = []
    for pos in range(CODE_LENGTH):
        allowed = POSITION_CHARSET[pos]
        for repl in allowed:
            if repl == code[pos]:
                continue
            candidate = code[:pos] + repl + code[pos + 1 :]
            if is_valid(candidate):
                out.append(candidate)
    return out


def _pick_by_likelihood(
    code: str, candidates: list[str], scores: list[dict[str, float]]
) -> str | None:
    """Return the checksum-valid candidate with the maximal log-likelihood gain.

    A candidate is only accepted when it beats the original reading, otherwise
    the recogniser itself is considered more reliable than the checksum.
    """
    if len(scores) != CODE_LENGTH:
        return None
    base = _log_likelihood(code, scores)
    best: str | None = None
    best_score = base
    for candidate in candidates:
        score = _log_likelihood(candidate, scores)
        if score > best_score:
            best_score = score
            best = candidate
    return best


def _log_likelihood(code: str, scores: list[dict[str, float]]) -> float:
    """Sum of log-probabilities of *code* under the per-position distributions."""
    import math

    total = 0.0
    for pos, ch in enumerate(code):
        p = max(float(scores[pos].get(ch, 1e-6)), 1e-6)
        total += math.log(p)
    return total
