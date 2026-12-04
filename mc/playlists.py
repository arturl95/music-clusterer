import csv
import json
import shlex
import subprocess
import tempfile
import unicodedata
from pathlib import Path

from mc import config
from mc.discover import members_hash
from mc.moods import CAP, Mood, Selection, library_floor, resolve_overlaps, select
from mc.soundalike import soundalike_groups
from mc.store import Embedding

OWNED = ".mc-owned"
PHONE_DIR = config.PHONE_PLAYLISTS_DIR


def _nfc(s: str) -> str:
    return unicodedata.normalize("NFC", s)


def safe_filename(name: str) -> str:
    """`<name>.m3u8` with `/` and `:` replaced; Unicode is kept."""
    cleaned = _nfc(name).replace("/", "-").replace(":", "-").strip()
    if not cleaned or cleaned.startswith("."):
        raise ValueError(f"playlist name {name!r} gives no usable filename")
    return f"{cleaned}.m3u8"


def _owned(dir: Path) -> list[str]:
    path = dir / OWNED
    if not path.exists():
        return []
    return [l for l in path.read_text(encoding="utf-8").splitlines() if l]


def _m3u8(lines: list[str]) -> str:
    return "\n".join(["#EXTM3U", *lines]) + "\n"


def write_local(name: str, files: list[str], dir: Path) -> str:
    """Write `<name>.m3u8` into dir with `../<filename>` lines and record it in
    `.mc-owned`. Refuses to overwrite a file the tool does not own."""
    dir.mkdir(exist_ok=True)
    fname = safe_filename(name)
    owned = _owned(dir)
    if (dir / fname).exists() and fname not in owned:
        raise FileExistsError(f"{dir / fname} exists and is not owned by the tool")
    (dir / fname).write_text(_m3u8([f"../{_nfc(f)}" for f in files]), encoding="utf-8")
    if fname not in owned:
        (dir / OWNED).write_text("\n".join([*owned, fname]) + "\n", encoding="utf-8")
    return fname


def write_all_local(playlists: dict[str, list[str]], dir: Path) -> list[str]:
    """Regenerate: delete only the files listed in `.mc-owned`, then write all."""
    fnames: dict[str, str] = {}
    for name in playlists:
        fname = safe_filename(name)
        if fname in fnames:
            raise ValueError(f"playlists {fnames[fname]!r} and {name!r} map to the same file {fname!r}")
        fnames[fname] = name
    dir.mkdir(exist_ok=True)
    owned = _owned(dir)
    for fname in owned:
        if Path(fname).name != fname:
            raise ValueError(f"{OWNED} entry {fname!r} is not a plain filename")
    for fname, name in fnames.items():
        if (dir / fname).exists() and fname not in owned:
            raise FileExistsError(f"{dir / fname} (playlist {name!r}) exists and is not owned by the tool")
    for fname in owned:
        (dir / fname).unlink(missing_ok=True)
    (dir / OWNED).write_text("", encoding="utf-8")
    return [write_local(name, files, dir) for name, files in playlists.items()]


def phone_paths(matches_tsv: Path) -> dict[str, str]:
    """NFC filename -> absolute phone path, for rows that have a phone path."""
    with open(matches_tsv, encoding="utf-8", newline="") as fh:
        reader = csv.DictReader(fh, delimiter="\t", quoting=csv.QUOTE_NONE)
        for col in ("filename", "phone_path"):
            if reader.fieldnames is None or col not in reader.fieldnames:
                raise ValueError(f"{matches_tsv}: missing column {col!r}")
        out: dict[str, str] = {}
        for lineno, row in enumerate(reader, 2):
            if None in row or any(v is None for v in row.values()):
                raise ValueError(f"{matches_tsv}: line {lineno} is malformed (wrong number of fields)")
            path = row["phone_path"]
            if not path:
                continue
            key = _nfc(row["filename"])
            if key in out and out[key] != path:
                raise ValueError(f"{matches_tsv}: {key!r} has two different phone paths")
            out[key] = path
    return out


def write_phone(name: str, files: list[str], phone_map: dict[str, str]) -> tuple[str, list[str]]:
    """m3u8 text with absolute phone paths, and the files that have none."""
    lines, missing = [], []
    for f in files:
        path = phone_map.get(_nfc(f))
        if path is None:
            missing.append(f)
        else:
            lines.append(path)
    if not lines:
        raise ValueError(f"playlist {name!r}: none of its {len(files)} songs has a phone path")
    return _m3u8(lines), missing


def _adb(*args: str) -> str:
    try:
        return subprocess.run(["adb", *args], check=True, capture_output=True, text=True).stdout
    except subprocess.CalledProcessError as e:
        raise RuntimeError(f"adb {' '.join(args[:2])} failed: {(e.stderr or '').strip()}") from e


def _phone(fname: str) -> str:
    return f"{PHONE_DIR}/{fname}"


def push(files: dict[str, str]) -> None:
    """files: playlist filename -> m3u8 text. Regenerates the playlists the tool owns
    in the phone's Playlists folder, tracked by the `.mc-owned` manifest there:
    owned playlists not in `files` are removed, the rest are written. A same-named
    file the manifest does not list is never overwritten; that is checked before
    any file on the phone changes."""
    for fname in files:
        if Path(fname).name != fname or fname == OWNED:
            raise ValueError(f"playlist filename {fname!r} is not a plain filename")
    _adb("shell", "mkdir", "-p", shlex.quote(PHONE_DIR))
    present = {_nfc(l) for l in _adb("shell", "ls", "-1a", shlex.quote(PHONE_DIR)).splitlines() if l}
    owned: list[str] = []
    if OWNED in present:
        owned = [_nfc(l) for l in _adb("shell", "cat", shlex.quote(_phone(OWNED))).splitlines() if l]
    for fname in owned:
        if Path(fname).name != fname or fname in (".", "..", OWNED):
            raise ValueError(f"phone {OWNED} entry {fname!r} is not a plain filename")
    foreign = sorted(f for f in files if _nfc(f) in present and _nfc(f) not in owned)
    if foreign:
        raise FileExistsError(f"{PHONE_DIR} holds files the tool does not own: {', '.join(foreign)}")
    stale = [f for f in owned if f not in {_nfc(n) for n in files}]
    with tempfile.TemporaryDirectory() as tmp:
        manifest = Path(tmp) / OWNED

        def write_manifest(names: list[str]) -> None:
            manifest.write_text("".join(f"{n}\n" for n in names), encoding="utf-8")
            _adb("push", str(manifest), _phone(OWNED))

        # Until the run completes, the manifest lists old and new files, so an
        # interrupted push leaves nothing the next run would treat as foreign.
        write_manifest(sorted(set(owned) | {_nfc(f) for f in files}))
        for fname in stale:
            _adb("shell", "rm", "-f", shlex.quote(_phone(fname)))
        for fname, text in files.items():
            local = Path(tmp) / fname
            local.write_text(text, encoding="utf-8")
            _adb("push", str(local), _phone(fname))
        write_manifest(sorted(_nfc(f) for f in files))


def mood_playlists(embs: dict[str, Embedding], moods: list[Mood]
                   ) -> tuple[dict[str, list[str]], list[str], dict[str, Selection]]:
    """Mood name -> filenames after overlap resolution, the reassignment log, and
    each mood's selection (threshold, passed, kept before overlap resolution)."""
    mood_names = [m.name for m in moods]
    unnamed = [i for i, n in enumerate(mood_names, 1) if not n]
    if unnamed:
        raise ValueError(f"mood #{unnamed[0]} has no name in moods.yaml")
    if len(set(mood_names)) != len(mood_names):
        raise ValueError("mood names are not unique")
    if not moods:
        return {}, [], {}
    mood_vecs = {f: e.mood for f, e in embs.items()}
    floor = library_floor(mood_vecs)
    selections = {m.name: select(m, mood_vecs, floor=floor) for m in moods}
    raw = {name: sel.songs for name, sel in selections.items()}
    resolved, log = resolve_overlaps(raw, seeds={m.name: set(m.seeds) for m in moods})
    return {name: [s for s, _ in items] for name, items in resolved.items()}, log, selections


def _decisions(names: dict[str, dict], flag: str) -> dict[str, str]:
    """members_hash -> names.json id for every entry flagged `flag` (must be `true`)."""
    out: dict[str, str] = {}
    for key, entry in names.items():
        if not isinstance(entry, dict) or flag not in entry:
            continue
        if entry[flag] is not True:
            raise ValueError(f"names.json entry {key!r}: {flag!r} must be true or absent, got {entry[flag]!r}")
        if not isinstance(entry.get("members_hash"), str):
            raise ValueError(f"names.json entry {key!r} is flagged {flag!r} but has no members_hash")
        out[entry["members_hash"]] = key
    return out


def build_playlists(embs: dict[str, Embedding], moods: list[Mood], names: dict[str, dict],
                    candidates: list[dict]
                    ) -> tuple[dict[str, list[str]], list[str], dict[str, Selection]]:
    """Name -> filenames for every mood, adopted mood candidate and sound-alike group
    (minus skipped groups), the log lines, and each seeded mood's selection.

    names.json entries flagged `"skip": true` (a sound-alike group) or `"adopt": true`
    (a mood candidate from candidates.json) are matched by members_hash; a flag whose
    hash matches no current group or candidate fails the build."""
    problems = []
    for i, m in enumerate(moods, 1):
        if not m.seeds:
            problems.append(f"mood #{i} ({m.name!r}) has no seeds")
        if not m.name:
            problems.append(f"mood #{i} has no name in moods.yaml")
    style_vecs = {f: e.style for f, e in embs.items()}
    groups = soundalike_groups(style_vecs)
    by_hash: dict[str, str] = {}
    hash_ids: dict[str, list[str]] = {}
    for key, entry in names.items():
        if isinstance(entry, dict) and isinstance(entry.get("name"), str) and entry["name"].strip() \
                and isinstance(entry.get("members_hash"), str):
            by_hash[entry["members_hash"]] = entry["name"]
            hash_ids.setdefault(entry["members_hash"], []).append(key)
    for h, ids in hash_ids.items():
        if len(ids) > 1:
            problems.append(f"names.json ids {', '.join(ids)} share members_hash {h}")
    skip = _decisions(names, "skip")
    adopt = _decisions(names, "adopt")
    for h in skip.keys() & adopt.keys():
        problems.append(f"names.json entry {skip[h]!r} is both skipped and adopted")
    group_hashes = {members_hash(g) for g in groups}
    mood_cands = {c["members_hash"]: c for c in candidates if c.get("kind") == "mood"}
    for h, key in skip.items():
        if h not in group_hashes:
            problems.append(f"names.json entry {key!r}: skip has members_hash {h} that matches no current sound-alike group (stale)")
    for h, key in adopt.items():
        if h not in mood_cands:
            problems.append(f"names.json entry {key!r}: adopt has members_hash {h} that matches no current mood candidate (stale)")
        elif h not in by_hash:
            problems.append(f"names.json entry {key!r}: adopted mood has no name")
    group_names = {}
    for n, group in enumerate(groups, 1):
        h = members_hash(group)
        if h in skip:
            continue
        if h not in by_hash:
            problems.append(f"sound-alike group #{n} ({len(group)} songs, members_hash {h}) has no matching name in names.json")
        else:
            group_names[n] = by_hash[h]
    if problems:
        raise ValueError("cannot build:\n  " + "\n  ".join(problems))

    playlists, log, selections = mood_playlists(embs, moods)
    seeded_songs = {s for files in playlists.values() for s in files}
    for h, key in adopt.items():
        name = by_hash[h]
        if name in playlists:
            raise ValueError(f"playlist name {name!r} is used twice")
        members = mood_cands[h]["members"]
        unknown = [m for m in members if m not in embs]
        if unknown:
            raise ValueError(f"adopted mood {name!r} has members not in the library, e.g. {unknown[0]!r}")
        kept = [m for m in members if m not in seeded_songs][:CAP]
        removed = len([m for m in members if m in seeded_songs])
        log.append(f"adopted mood {name!r}: removed {removed} songs already in seeded moods, {len(kept)} kept")
        playlists[name] = kept
    for n, group in enumerate(groups, 1):
        if n not in group_names:
            continue
        name = group_names[n]
        if name in playlists:
            raise ValueError(f"playlist name {name!r} is used twice")
        playlists[name] = list(group)
    return playlists, log, selections


def load_names(path: Path) -> dict[str, dict]:
    return json.loads(Path(path).read_text(encoding="utf-8"))
