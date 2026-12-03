import json

import pytest

from mc import cli
from mc.review import render_review


def _cand(cid, examples):
    return {"id": cid, "kind": "mood", "members": examples, "examples": examples,
            "coherence": 0.9, "phrases": [{"phrase": "a <b>", "score": 1.0}],
            "descriptors": {"tempo": 100.0, "major_share": 0.5, "energy": 0.4, "tags": ["x&y"]}}


def test_review_fails_on_missing_name(tmp_path):
    (tmp_path / "c.json").write_text(json.dumps([_cand("mood-1", ["a"]), _cand("mood-2", ["b"]), _cand("sound-1", ["c"])]))
    (tmp_path / "n.json").write_text(json.dumps({"mood-1": {"name": "n", "line": "l"}}))
    with pytest.raises(ValueError, match="mood-2.*sound-1"):
        render_review(tmp_path / "c.json", tmp_path / "n.json", tmp_path / "r.html")


def test_review_renders_examples(tmp_path):
    ex = ["a<b>&c.mp3", "d\"e'.mp3"]
    (tmp_path / "c.json").write_text(json.dumps([_cand("mood-1", ex)]))
    (tmp_path / "n.json").write_text(json.dumps({"mood-1": {"name": "<i>N</i>", "line": "x & y"}}))
    render_review(tmp_path / "c.json", tmp_path / "n.json", tmp_path / "r.html")
    html = (tmp_path / "r.html").read_text()
    assert "a&lt;b&gt;&amp;c.mp3" in html
    assert "&lt;i&gt;N&lt;/i&gt;" in html and "<i>" not in html
    assert "x&amp;y" in html and "a &lt;b&gt;" in html
    assert "d&quot;e&#x27;.mp3" in html
    assert "http" not in html


def test_discover_cli_needs_analyze():
    with pytest.raises(NotImplementedError, match="needs mc analyze"):
        cli.main(["discover"])
