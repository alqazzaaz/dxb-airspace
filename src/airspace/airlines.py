"""Airline allowlist: decide from the callsign whether a state vector is commercial airline traffic.

Shared by the collector and (later) the feature pipeline so both apply the same rule.
"""

import csv
import re
from importlib import resources

# Airline ATC callsigns: 3-letter ICAO operator code + flight number starting with a digit,
# optionally followed by letters/digits (e.g. UAE5, FDB1AB, BAW9GR). Registration-style
# callsigns (A6ABC, DABCD) and blanks do not match. Assumption to re-check on real data.
CALLSIGN_RE = re.compile(r"^([A-Z]{3})[0-9][A-Z0-9]{0,4}$")


def load_airline_codes() -> frozenset[str]:
    text = resources.files("airspace.data").joinpath("airlines.csv").read_text(encoding="utf-8")
    return frozenset(row["icao"] for row in csv.DictReader(text.splitlines()))


def operator_prefix(callsign: str | None) -> str | None:
    """Return the 3-letter operator code if the callsign looks like an airline callsign."""
    if not callsign:
        return None
    m = CALLSIGN_RE.match(callsign.strip().upper())
    return m.group(1) if m else None


class AirlineFilter:
    def __init__(self, codes: frozenset[str] | None = None):
        self.codes = codes if codes is not None else load_airline_codes()

    def classify(self, callsign: str | None) -> tuple[bool, str | None]:
        """(keep, prefix). prefix is set for airline-style callsigns, even if not allowlisted."""
        prefix = operator_prefix(callsign)
        return (prefix is not None and prefix in self.codes), prefix
