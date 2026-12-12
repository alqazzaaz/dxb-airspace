import json

from airspace.visits import MAX_VIEWS_PER_VISITOR, Counter, report


def test_counts_aggregates_only(tmp_path):
    c = Counter(tmp_path / "v.json")
    c.hit("1.2.3.4", "UA", "replay", "www.linkedin.com", "de-DE")
    c.hit("1.2.3.4", "UA", "replay")                       # same visitor, second page load
    c.hit("1.2.3.4", "UA", "live", view=False)             # switched mode: no extra view
    c.hit("5.6.7.8", "UA", "live", "", "en-US")
    d = next(iter(json.loads((tmp_path / "v.json").read_text()).values()))
    assert d["views"] == 3 and d["visitors"] == 2
    assert d["modes"] == {"replay": 2, "live": 2}
    assert d["referrers"] == {"linkedin.com": 1} and d["langs"] == {"de": 1, "en": 1}
    raw = (tmp_path / "v.json").read_text()
    assert "1.2.3.4" not in raw and "UA" not in raw       # no IPs, no user agents on disk
    assert "views" in report(tmp_path / "v.json")


def test_junk_and_flooding_are_ignored(tmp_path):
    c = Counter(tmp_path / "v.json")
    for _ in range(MAX_VIEWS_PER_VISITOR + 20):
        c.hit("9.9.9.9", "bot", "replay", "<script>", "1234-5")
    d = next(iter(json.loads((tmp_path / "v.json").read_text()).values()))
    assert d["views"] == MAX_VIEWS_PER_VISITOR and d["referrers"] == {} and d["langs"] == {}
