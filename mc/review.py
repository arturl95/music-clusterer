import json
from html import escape
from pathlib import Path

KIND_LABELS = {
    "mood": "Mood",
    "soundalike": "Sound-alike group",
    "seed-suggestion": "Seed suggestions",
}

CSS = """
body{font:15px/1.4 system-ui,sans-serif;max-width:60rem;margin:2rem auto;padding:0 1rem;color:#222}
section{border-top:1px solid #ccc;padding:1rem 0}
h2{margin:0 0 .2rem;font-size:1.2rem}
.id{color:#888;font-size:.8rem}
.meta{color:#666;font-size:.9rem}
ol{margin:.5rem 0;padding-left:1.4rem}
"""


def _desc_line(d: dict) -> str:
    return (
        f"{d['tempo']:.0f} BPM · {d['major_share'] * 100:.0f}% major · "
        f"energy {d['energy']:.2f} · tags: {', '.join(d['tags']) or 'none'}"
    )


def _section(c: dict, name: dict) -> str:
    e = escape
    examples = "".join(f"<li>{e(x)}</li>" for x in c["examples"])
    phrases = ""
    if c["phrases"]:
        phrases = "<p class=meta>Phrases: " + e(", ".join(p["phrase"] for p in c["phrases"])) + "</p>"
    extends = ""
    if c["kind"] == "seed-suggestion":
        target = c["mood"] if c.get("mood") else ", ".join(c["seeds"])
        extends = f"<p>Extends: {e(target)}</p>"
    return (
        f"<section id=\"{e(c['id'], quote=True)}\">"
        f"<h2>{e(name['name'])}</h2><p>{e(name['line'])}</p>{extends}"
        f"<p class=meta>{e(KIND_LABELS[c['kind']])} · {len(c['members'])} songs "
        f"<span class=id>{e(c['id'])}</span></p>"
        f"<ol>{examples}</ol>"
        f"<p class=meta>{e(_desc_line(c['descriptors']))}</p>{phrases}</section>"
    )


def render_review(candidates: Path, names: Path, out: Path) -> None:
    cands = json.loads(Path(candidates).read_text(encoding="utf-8"))
    named = json.loads(Path(names).read_text(encoding="utf-8"))
    old = [c.get("id", "?") for c in cands if "members_hash" not in c]
    if old:
        raise ValueError(
            f"{candidates} has no members_hash for {len(old)} candidates (written by an older "
            "mc discover); re-run `mc discover` and name the new candidates"
        )
    ids = {c["id"] for c in cands}
    missing = [c["id"] for c in cands if c["id"] not in named]
    if missing:
        raise ValueError(f"names.json is missing {len(missing)} candidate ids: {', '.join(missing)}")
    stale = sorted(set(named) - ids)
    if stale:
        raise ValueError(f"names.json has ids matching no candidate: {', '.join(stale)}")
    for c in cands:
        entry = named[c["id"]]
        if not (isinstance(entry, dict) and isinstance(entry.get("name"), str)
                and isinstance(entry.get("line"), str)):
            raise ValueError(f"names.json entry for {c['id']!r} needs string 'name' and 'line'")
    changed = [c["id"] for c in cands if named[c["id"]].get("members_hash") != c["members_hash"]]
    if changed:
        raise ValueError(
            f"names.json members_hash differs from candidates.json for: {', '.join(changed)}"
        )
    body = "".join(_section(c, named[c["id"]]) for c in cands)
    html = (
        "<!DOCTYPE html><html lang=en><head><meta charset=utf-8>"
        f"<title>Candidates</title><style>{CSS}</style></head><body>"
        f"<h1>{len(cands)} candidates</h1>{body}</body></html>"
    )
    Path(out).write_text(html, encoding="utf-8")
