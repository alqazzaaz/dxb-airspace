import pytest

from airspace.airlines import AirlineFilter, load_airline_codes, operator_prefix


@pytest.mark.parametrize("callsign,expected", [
    ("UAE5", "UAE"),
    ("FDB1AB", "FDB"),
    ("BAW9GR", "BAW"),
    ("  uae203 ", "UAE"),
    ("A6ABC", None),      # registration-style (UAE reg)
    ("DABCD", None),      # registration-style, letters only
    ("UAE", None),        # no flight number
    ("UAE12345678", None),
    ("", None),
    (None, None),
])
def test_operator_prefix(callsign, expected):
    assert operator_prefix(callsign) == expected


def test_filter_keeps_airlines_and_drops_others():
    f = AirlineFilter(frozenset({"UAE", "FDB"}))
    assert f.classify("UAE5") == (True, "UAE")
    assert f.classify("EJA123") == (False, "EJA")
    assert f.classify("A6ABC") == (False, None)
    assert f.classify(None) == (False, None)


def test_shipped_allowlist_has_local_airlines_and_no_denied_operators():
    codes = load_airline_codes()
    for c in ["UAE", "FDB", "ABY", "ETD", "QTR"]:
        assert c in codes
    for c in ["AUH", "DUB", "QAF", "EJA", "VJT", "DOJ"]:
        assert c not in codes
