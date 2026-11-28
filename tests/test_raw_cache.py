import json
import os
from datetime import UTC, datetime

from parallax.data.raw_cache import RawCache

T = datetime(2026, 11, 28, tzinfo=UTC)


def test_put_is_content_addressed_and_read_only(tmp_path):
    c = RawCache(tmp_path)
    rec = c.put("fred", b"a,b\n1,2\n", url="https://x", ext="csv", retrieved_at=T)
    assert rec.path.read_bytes() == b"a,b\n1,2\n"
    assert rec.path.name.startswith(rec.sha256)
    assert not os.access(rec.path, os.W_OK)
    assert c.get("fred", rec.sha256) == b"a,b\n1,2\n"


def test_same_content_twice_keeps_one_file_two_manifest_entries(tmp_path):
    c = RawCache(tmp_path)
    a = c.put("fred", b"x", url="u", ext="csv", retrieved_at=T)
    b = c.put("fred", b"x", url="u", ext="csv", retrieved_at=T)
    assert a.path == b.path
    assert len(list((tmp_path / "raw" / "fred").glob("*.csv"))) == 1
    lines = (tmp_path / "raw" / "manifest.jsonl").read_text().splitlines()
    assert len(lines) == 2 and json.loads(lines[0])["sha256"] == a.sha256


def test_changed_content_gets_new_file(tmp_path):
    c = RawCache(tmp_path)
    a = c.put("fred", b"x", url="u", ext="csv", retrieved_at=T)
    b = c.put("fred", b"y", url="u", ext="csv", retrieved_at=T)
    assert a.path != b.path and a.path.read_bytes() == b"x"
