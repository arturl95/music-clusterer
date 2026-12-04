import json

import pytest

from mc.discover import members_hash
from mc.review import render_review


def _cand(cid, examples, kind="mood", **extra):
    if kind == "mood":
        extra.setdefault("phrase", "dust drifting")
    return {"id": cid, "kind": kind, "members": examples, "members_hash": members_hash(examples),
            "examples": examples, "coherence": 0.9, "phrases": [{"phrase": "a <b>", "score": 1.0}],
            "descriptors": {"tempo": 100.0, "major_share": 0.5, "energy": 0.4, "tags": ["x&y"]},
            **extra}


def _name(c, name="n", line="l"):
    return {"name": name, "line": line, "members_hash": c["members_hash"]}


def _write(tmp_path, cands, named):
    (tmp_path / "c.json").write_text(json.dumps(cands))
    (tmp_path / "n.json").write_text(json.dumps(named))


def _render(tmp_path, seeded=()):
    render_review(tmp_path / "c.json", tmp_path / "n.json", tmp_path / "r.html", seeded=list(seeded))


def test_review_fails_on_missing_name(tmp_path):
    cs = [_cand("mood-1", ["a"]), _cand("mood-2", ["b"]), _cand("sound-1", ["c"])]
    _write(tmp_path, cs, {"mood-1": _name(cs[0])})
    with pytest.raises(ValueError, match="mood-2.*sound-1"):
        _render(tmp_path)


def test_review_fails_on_hash_mismatch(tmp_path):
    cs = [_cand("mood-1", ["a"]), _cand("mood-2", ["b"])]
    named = {"mood-1": _name(cs[0]), "mood-2": {**_name(cs[1]), "members_hash": "deadbeef0000"}}
    _write(tmp_path, cs, named)
    with pytest.raises(ValueError, match="members_hash.*mood-2") as e:
        _render(tmp_path)
    assert "mood-1" not in str(e.value)


def test_review_fails_on_missing_hash(tmp_path):
    cs = [_cand("mood-1", ["a"])]
    _write(tmp_path, cs, {"mood-1": {"name": "n", "line": "l"}})
    with pytest.raises(ValueError, match="mood-1"):
        _render(tmp_path)


def test_review_fails_on_stale_extra_id(tmp_path):
    cs = [_cand("mood-1", ["a"])]
    _write(tmp_path, cs, {"mood-1": _name(cs[0]), "mood-9": _name(cs[0]), "sound-4": _name(cs[0])})
    with pytest.raises(ValueError, match="no candidate.*mood-9, sound-4"):
        _render(tmp_path)


def test_review_renders_examples(tmp_path):
    ex = ["a<b>&c.mp3", "d\"e'.mp3"]
    cs = [_cand("mood-1", ex)]
    _write(tmp_path, cs, {"mood-1": _name(cs[0], "<i>N</i>", "x & y")})
    _render(tmp_path)
    html = (tmp_path / "r.html").read_text()
    assert "a&lt;b&gt;&amp;c.mp3" in html
    assert "&lt;i&gt;N&lt;/i&gt;" in html and "<i>" not in html
    assert "x&amp;y" in html and "a &lt;b&gt;" in html
    assert "d&quot;e&#x27;.mp3" in html
    assert "http" not in html


def test_review_kind_labels_and_heard_as(tmp_path):
    cs = [
        _cand("mood-1", ["a"], phrase="rain <on> roof"),
        _cand("sound-1", ["b"], kind="soundalike"),
    ]
    _write(tmp_path, cs, {c["id"]: _name(c) for c in cs})
    _render(tmp_path)
    html = (tmp_path / "r.html").read_text()
    assert "Mood ·" in html and "Sound-alike group ·" in html
    assert "Heard as: rain &lt;on&gt; roof" in html
    assert html.count("Heard as") == 1
    assert "soundalike" not in html


def test_review_old_candidates_without_hash_say_rerun_discover(tmp_path):
    c = _cand("mood-1", ["a.mp3"])
    del c["members_hash"]
    _write(tmp_path, [c], {"mood-1": {"name": "n", "line": "l"}})
    with pytest.raises(ValueError, match="re-run `mc discover`"):
        _render(tmp_path)


def test_review_shows_seeded_moods_with_members(tmp_path):
    cs = [_cand("mood-1", ["a"])]
    _write(tmp_path, cs, {"mood-1": _name(cs[0])})
    _render(tmp_path, [("Serene <x>", ["s1.mp3", "s&2.mp3"], "threshold 0.630, passed 33, kept 33")])
    html = (tmp_path / "r.html").read_text()
    assert "Your moods (1)" in html and "Your mood · 2 songs · threshold 0.630, passed 33, kept 33" in html
    assert "Serene &lt;x&gt;" in html and "<li>s1.mp3</li><li>s&amp;2.mp3</li>" in html
    assert html.index("Your moods") < html.index("1 candidates")


def test_review_shows_skip_and_adopt(tmp_path):
    cs = [_cand("mood-1", ["a"]), _cand("sound-1", ["b"], kind="soundalike")]
    _write(tmp_path, cs, {"mood-1": {**_name(cs[0]), "adopt": True}, "sound-1": {**_name(cs[1]), "skip": True}})
    _render(tmp_path)
    html = (tmp_path / "r.html").read_text(encoding="utf-8")
    assert "Adopted: built as a playlist" in html and "Skipped: no playlist" in html
