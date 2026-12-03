import csv
import json
import subprocess
import tempfile
import unicodedata
from pathlib import Path

from mc import config
from mc.discover import members_hash
from mc.moods import MIN_SEEDS, Mood, members, resolve_overlaps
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


def _adb(*args: str) -> None:
    try:
        subprocess.run(["adb", *args], check=True, capture_output=True, text=True)
    except subprocess.CalledProcessError as e:
        raise RuntimeError(f"adb {' '.join(args[:2])} failed: {(e.stderr or '').strip()}") from e


def push(files: dict[str, str]) -> None:
    """files: playlist filename -> m3u8 text. Pushes each into the phone's Playlists folder."""
    _adb("shell", "mkdir", "-p", PHONE_DIR)
    with tempfile.TemporaryDirectory() as tmp:
        for fname, text in files.items():
            local = Path(tmp) / fname
            local.write_text(text, encoding="utf-8")
            _adb("push", str(local), f"{PHONE_DIR}/{fname}")


def build_playlists(embs: dict[str, Embedding], moods: list[Mood],
                    names: dict[str, dict]) -> tuple[dict[str, list[str]], list[str]]:
    """Name -> filenames for every mood and sound-alike group, plus the reassignment log."""
    problems = []
    for i, m in enumerate(moods, 1):
        if len(m.seeds) < MIN_SEEDS:
            problems.append(f"mood #{i} ({m.name!r}) has {len(m.seeds)} seeds, needs {MIN_SEEDS}")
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
    group_names = {}
    for n, group in enumerate(groups, 1):
        h = members_hash(group)
        if h not in by_hash:
            problems.append(f"sound-alike group #{n} ({len(group)} songs, members_hash {h}) has no matching name in names.json")
        else:
            group_names[n] = by_hash[h]
    if problems:
        raise ValueError("cannot build:\n  " + "\n  ".join(problems))

    mood_names = [m.name for m in moods]
    if len(set(mood_names)) != len(mood_names):
        raise ValueError("mood names are not unique")
    mood_vecs = {f: e.mood for f, e in embs.items()}
    raw = {m.name: members(m, mood_vecs) for m in moods}
    resolved, log = resolve_overlaps(raw, seeds={m.name: set(m.seeds) for m in moods})
    playlists = {name: [s for s, _ in items] for name, items in resolved.items()}
    for n, group in enumerate(groups, 1):
        name = group_names[n]
        if name in playlists:
            raise ValueError(f"playlist name {name!r} is used twice")
        playlists[name] = list(group)
    return playlists, log


def load_names(path: Path) -> dict[str, dict]:
    return json.loads(Path(path).read_text(encoding="utf-8"))
