"""Tests for the ISO 6346 check-digit implementation."""

from __future__ import annotations

import pytest

from ccr import iso6346


def test_letter_values_follow_the_spec() -> None:
    """The worked example in appendix C of the brief must be reproduced exactly."""
    assert iso6346.LETTER_VALUES["A"] == 10
    assert iso6346.LETTER_VALUES["B"] == 12
    assert iso6346.LETTER_VALUES["C"] == 13
    assert iso6346.LETTER_VALUES["J"] == 20
    assert iso6346.LETTER_VALUES["K"] == 21
    assert iso6346.LETTER_VALUES["L"] == 23
    assert iso6346.LETTER_VALUES["T"] == 31
    assert iso6346.LETTER_VALUES["U"] == 32
    assert iso6346.LETTER_VALUES["V"] == 34
    assert iso6346.LETTER_VALUES["Z"] == 38


@pytest.mark.parametrize("letter", list(iso6346.LETTERS))
def test_no_letter_uses_a_multiple_of_eleven(letter: str) -> None:
    """11, 22 and 33 are never assigned to a letter."""
    assert iso6346.LETTER_VALUES[letter] % 11 != 0


def test_check_digit_reproduces_the_worked_example() -> None:
    """CSQU305438 has a weighted sum of 6185, hence a check digit of 3."""
    total = sum(iso6346.char_value(ch) * (2**i) for i, ch in enumerate("CSQU305438"))
    assert total == 6185
    assert iso6346.check_digit("CSQU305438") == 3


@pytest.mark.parametrize(
    "code",
    ["CSQU3054383", "GLDU9758184", "TIIU5419484", "TRHU1647027"],
)
def test_valid_codes(code: str) -> None:
    """Codes taken from the training annotations are accepted."""
    assert iso6346.is_valid(code)
    assert iso6346.is_valid_structure(code)


def test_invalid_check_digit() -> None:
    """A wrong check digit is rejected."""
    assert not iso6346.is_valid("CSQU3054384")


def test_invalid_structure() -> None:
    """Wrong length or alphabet is rejected."""
    assert not iso6346.is_valid("CSQU305438")
    assert not iso6346.is_valid("1SQU3054383")
    assert not iso6346.is_valid("CSQU30543831")
    assert not iso6346.is_valid_structure("CSQU305438X")


def test_char_value_rejects_unknown_symbols() -> None:
    """Characters outside the alphabet raise."""
    with pytest.raises(ValueError, match="not part of"):
        iso6346.char_value("-")


def test_check_digit_requires_ten_characters() -> None:
    """The helper is explicit about its input length."""
    with pytest.raises(ValueError, match="expected 10"):
        iso6346.check_digit("ABC")


def test_format_code() -> None:
    """The pretty printer groups 4-6-1."""
    assert iso6346.format_code("CSQU3054383") == "CSQU 305438 3"


def test_repair_of_invalid_check_digit() -> None:
    """``force_valid`` rewrites the last character and nothing else."""
    result = iso6346.repair("CSQU3054384", force_valid=True)
    assert result.changed
    assert result.code == "CSQU3054383"
    assert result.strategy == "check_digit"


def test_repair_without_likelihood_is_conservative() -> None:
    """Without probabilities and without ``force_valid`` nothing is rewritten."""
    result = iso6346.repair("CSQU3054384")
    assert not result.changed
    assert result.code == "CSQU3054384"


def test_repair_unique_substitution_is_applied() -> None:
    """A single checksum-consistent substitution is accepted on its own merits."""
    code = "CSQU3054384"
    candidates = iso6346._enumerate_valid_candidates(code)
    assert candidates
    result = iso6346.repair(code, _only_candidate_scores(candidates[0]), force_valid=False)
    assert iso6346.is_valid(result.code)


def test_repair_does_not_touch_valid_codes() -> None:
    """Valid codes are returned unchanged."""
    result = iso6346.repair("CSQU3054383", force_valid=True)
    assert not result.changed
    assert result.code == "CSQU3054383"
    assert result.strategy == "noop"


def test_repair_likelihood_keeps_original_when_nothing_improves() -> None:
    """Without a likelihood gain the recogniser reading is preserved."""
    code = "CSQU3054384"
    scores = [{ch: 0.5} for ch in code]
    scores[10] = {"4": 0.99, "3": 0.01}
    result = iso6346.repair(code, scores, force_valid=False)
    assert result.code == code
    assert not result.changed


def test_repair_likelihood_accepts_a_clear_improvement() -> None:
    """A candidate that the recogniser prefers strongly is adopted."""
    code = "CSQU3054384"
    scores = [{ch: 0.9} for ch in code]
    scores[10] = {"4": 1e-3, "3": 0.99}
    result = iso6346.repair(code, scores, force_valid=False)
    assert result.changed
    assert result.code == "CSQU3054383"


def test_repair_forces_validity_when_requested() -> None:
    """``force_valid`` always yields a checksum-clean string."""
    result = iso6346.repair("CSQU3O54383", None, force_valid=True)
    assert iso6346.is_valid(result.code)


def test_repair_ignores_wrong_length() -> None:
    """Short strings cannot be repaired."""
    result = iso6346.repair("ABC")
    assert not result.changed
    assert result.code == "ABC"
    assert result.strategy == "noop"


def test_repair_result_serialises() -> None:
    """The dataclass exposes a JSON friendly view."""
    payload = iso6346.repair("CSQU3054384", force_valid=True).as_dict()
    assert payload["code"] == "CSQU3054383"
    assert payload["edits"] == ["10:4->3"]


def test_repair_check_digit_only_on_invalid_structure() -> None:
    """Structurally invalid bodies are left alone."""
    result = iso6346.repair_check_digit_only("CSQU30543O3")
    assert not result.changed


def _only_candidate_scores(candidate: str) -> list[dict[str, float]]:
    """Score distributions that strongly prefer *candidate*."""
    from ccr.charset import SLOT_VOCABS

    scores = []
    for position, ch in enumerate(candidate):
        row = dict.fromkeys(SLOT_VOCABS[position], 0.0001)
        row[ch] = 0.99
        scores.append(row)
    return scores
