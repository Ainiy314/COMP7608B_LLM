from __future__ import annotations

from agent.numbers import evidence_values, extract_numbers, is_supported


def _values(text: str) -> list[float]:
    return [m.value for m in extract_numbers(text)]


def test_extracts_plain_thousands_separated_and_negative_numbers():
    assert _values("total 1,234.5 and -7 and 42") == [1234.5, -7.0, 42.0]


def test_comma_separated_list_is_not_one_number():
    assert _values("values 3,4") == [3.0, 4.0]


def test_does_not_extract_digits_inside_identifiers():
    assert _values("order ORD00070 shipped") == []


def test_percent_and_scale_suffixes():
    [pct] = extract_numbers("up 12.5%")
    assert pct.is_percent and pct.value == 12.5

    [thousands] = extract_numbers("about $93.9k")
    assert thousands.value == 93900.0
    assert thousands.tolerance == 50.0  # half a unit of the last written digit, scaled


def test_supported_up_to_rounding():
    [rounded] = extract_numbers("93,937")
    assert is_supported(rounded, [93936.9])

    [wrong] = extract_numbers("93,900")
    assert not is_supported(wrong, [93936.9])


def test_percent_matches_fraction_evidence():
    [pct] = extract_numbers("12.5%")
    assert is_supported(pct, [0.125])


def test_evidence_values_reads_json_text():
    assert 93936.9 in evidence_values(['{"East": 93936.9, "North": 38943.64}'])
