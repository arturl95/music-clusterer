import os
import subprocess
import unicodedata
from unittest import mock

import numpy as np
import pytest

from mc import playlists as pl
from mc.moods import Mood
from mc.store import Embedding


def test_local_m3u8_relative_utf8(tmp_path):
    name = "Кино - Группа крови.mp3"
    pl.write_local("Тест/a:b", [name, "x.mp3"], tmp_path)
    text = (tmp_path / "Тест-a-b.m3u8").read_text(encoding="utf-8")
    assert text.splitlines() == ["#EXTM3U", f"../{name}", "../x.mp3"]


def test_regeneration_keeps_foreign_files(tmp_path):
    (tmp_path / "mine.txt.m3u8").write_text("foreign")
    pl.write_all_local({"a": ["1.mp3"]}, tmp_path)
    pl.write_all_local({"b": ["2.mp3"]}, tmp_path)
    assert (tmp_path / "mine.txt.m3u8").read_text() == "foreign"
    assert not (tmp_path / "a.m3u8").exists()
    assert (tmp_path / "b.m3u8").exists()
    assert (tmp_path / ".mc-owned").read_text().split() == ["b.m3u8"]


def test_foreign_file_not_overwritten(tmp_path):
    (tmp_path / "a.m3u8").write_text("foreign")
    with pytest.raises(FileExistsError):
        pl.write_all_local({"a": ["1.mp3"]}, tmp_path)
    assert (tmp_path / "a.m3u8").read_text() == "foreign"


def test_same_filename_fails(tmp_path):
    with pytest.raises(ValueError, match="same file"):
        pl.write_all_local({"a/b": [], "a:b": []}, tmp_path)


def _tsv(tmp_path, rows):
    p = tmp_path / "m.tsv"
    p.write_text("filename\tdataless\tphone_path\n" + "".join(f"{a}\t0\t{b}\n" for a, b in rows),
                 encoding="utf-8")
    return p


def test_phone_path_nfc(tmp_path):
    nfc = "Café.mp3"
    nfd = unicodedata.normalize("NFD", nfc)
    m = pl.phone_paths(_tsv(tmp_path, [(nfc, "/sdcard/Music/Café.mp3"), ("gone.mp3", "")]))
    assert m[nfc] == "/sdcard/Music/Café.mp3"
    text, missing = pl.write_phone("p", [nfd], m)
    assert missing == [] and "/sdcard/Music/Café.mp3" in text
    assert "gone.mp3" not in m


def test_phone_missing_path_reported(tmp_path):
    m = pl.phone_paths(_tsv(tmp_path, [("a.mp3", "/sdcard/Music/a.mp3"), ("b.mp3", "")]))
    text, missing = pl.write_phone("p", ["a.mp3", "b.mp3"], m)
    assert missing == ["b.mp3"]
    assert text.splitlines() == ["#EXTM3U", "/sdcard/Music/a.mp3"]


FAKE_ADB = """#!{python}
import os, shlex, shutil, sys
from pathlib import Path

root = Path(os.environ["FAKE_ADB_ROOT"])
args = sys.argv[1:]
with open(os.environ["FAKE_ADB_LOG"], "a", encoding="utf-8") as log:
    log.write(" ".join(args) + "\\n")


def phone(path):
    assert path.startswith("/sdcard/"), path
    return root / path.lstrip("/")


if args[0] == "push":
    shutil.copyfile(args[1], phone(args[2]))
elif args[0] == "shell":
    cmd = shlex.split(" ".join(args[1:]))
    if cmd[:2] == ["mkdir", "-p"]:
        phone(cmd[2]).mkdir(parents=True, exist_ok=True)
    elif cmd[:2] == ["ls", "-1a"]:
        print("\\n".join([".", ".."] + sorted(p.name for p in phone(cmd[2]).iterdir())))
    elif cmd[0] == "cat":
        sys.stdout.write(phone(cmd[1]).read_text(encoding="utf-8"))
    elif cmd[:2] == ["rm", "-f"]:
        phone(cmd[2]).unlink(missing_ok=True)
    else:
        sys.exit(f"fake adb: unknown shell command {{cmd}}")
else:
    sys.exit(f"fake adb: unknown command {{args}}")
"""


@pytest.fixture
def phone(tmp_path, monkeypatch):
    """A fake `adb` on PATH whose /sdcard is a temp folder. Returns (playlists dir, call log)."""
    import sys
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    adb = bin_dir / "adb"
    adb.write_text(FAKE_ADB.format(python=sys.executable), encoding="utf-8")
    adb.chmod(0o755)
    root, log = tmp_path / "phone", tmp_path / "adb.log"
    monkeypatch.setenv("PATH", f"{bin_dir}:{os.environ['PATH']}")
    monkeypatch.setenv("FAKE_ADB_ROOT", str(root))
    monkeypatch.setenv("FAKE_ADB_LOG", str(log))
    return root / "sdcard/Music/Playlists", log


def test_push_writes_playlists_and_manifest(phone):
    dir, _ = phone
    pl.push({"a.m3u8": "#EXTM3U\n/sdcard/Music/a.mp3\n", "Ночь b.m3u8": "#EXTM3U\n"})
    assert (dir / "a.m3u8").read_text() == "#EXTM3U\n/sdcard/Music/a.mp3\n"
    assert (dir / "Ночь b.m3u8").exists()
    assert (dir / ".mc-owned").read_text(encoding="utf-8").splitlines() == ["a.m3u8", "Ночь b.m3u8"]


def test_push_removes_stale_owned_and_keeps_foreign(phone):
    dir, _ = phone
    pl.push({"old.m3u8": "#EXTM3U\n", "kept.m3u8": "#EXTM3U\n"})
    (dir / "mine.m3u8").write_text("foreign")
    pl.push({"kept.m3u8": "#EXTM3U\nnew\n"})
    assert not (dir / "old.m3u8").exists()
    assert (dir / "kept.m3u8").read_text() == "#EXTM3U\nnew\n"
    assert (dir / "mine.m3u8").read_text() == "foreign"
    assert (dir / ".mc-owned").read_text().splitlines() == ["kept.m3u8"]


def test_push_unowned_collision_raises_before_any_change(phone):
    dir, log = phone
    pl.push({"old.m3u8": "#EXTM3U\n"})
    (dir / "new.m3u8").write_text("foreign")
    log.write_text("")
    with pytest.raises(FileExistsError, match="new.m3u8"):
        pl.push({"new.m3u8": "#EXTM3U\n"})
    assert (dir / "new.m3u8").read_text() == "foreign"
    assert (dir / "old.m3u8").exists()
    assert (dir / ".mc-owned").read_text().splitlines() == ["old.m3u8"]
    calls = log.read_text().splitlines()
    assert not any(c.startswith("push") or " rm " in f" {c} " for c in calls), calls


def test_push_raises_with_adb_stderr():
    err = subprocess.CalledProcessError(1, "adb", stderr="device unauthorized\n")
    with mock.patch("mc.playlists.subprocess.run", side_effect=err):
        with pytest.raises(RuntimeError, match="device unauthorized"):
            pl.push({"a.m3u8": "x"})


def _emb(v):
    v = np.array(v, dtype=np.float32)
    return Embedding(style=v, mood=v, middle=v, descriptors={})


def test_build_fails_listing_all_problems():
    embs = {f"{i}.mp3": _emb([1, i * 0.01]) for i in range(6)}
    moods = [Mood(None, ["0.mp3"], None), Mood("ok", [], None)]
    with pytest.raises(ValueError) as e:
        pl.build_playlists(embs, moods, {}, [])
    msg = str(e.value)
    assert "mood #1" in msg and "mood #2" in msg


def test_build_mood_playlist(monkeypatch):
    monkeypatch.setattr(pl, "soundalike_groups", lambda embs: [])
    embs = {f"{i}.mp3": _emb([1, i * 0.01]) for i in range(6)}
    embs["far.mp3"] = _emb([-1, 0.5])
    moods = [Mood("calm", ["0.mp3", "1.mp3", "2.mp3"], None)]
    lists, log, _ = pl.build_playlists(embs, moods, {}, [])
    assert "far.mp3" not in lists["calm"] and {"0.mp3", "1.mp3", "2.mp3"} <= set(lists["calm"])


def test_phone_copy_with_no_phone_paths_fails():
    with pytest.raises(ValueError, match="'lonely'"):
        pl.write_phone("lonely", ["a.mp3"], {})


def _two_clusters():
    rng = np.random.default_rng(0)
    embs = {}
    for c, base in (("a", [1, 0, 0]), ("b", [0, 1, 0])):
        for i in range(6):
            embs[f"{c}{i}.mp3"] = _emb(np.array(base) + rng.normal(0, 0.01, 3))
    return embs


def test_sound_group_named_by_members_hash():
    from mc.discover import members_hash
    from mc.soundalike import soundalike_groups
    embs = _two_clusters()
    groups = soundalike_groups({f: e.style for f, e in embs.items()})
    assert len(groups) == 2
    names = {f"sound-{9 - i}": {"name": f"G{i}", "line": "x", "members_hash": members_hash(g)}
             for i, g in enumerate(groups)}
    lists, _, _ = pl.build_playlists(embs, [], names, [])
    for i, g in enumerate(groups):
        assert set(lists[f"G{i}"]) == set(g)


def test_sound_group_without_matching_hash_fails():
    embs = _two_clusters()
    names = {"sound-1": {"name": "G", "line": "x", "members_hash": "deadbeef0000"}}
    with pytest.raises(ValueError, match="members_hash"):
        pl.build_playlists(embs, [], names, [])


def test_foreign_collision_leaves_owned_files_untouched(tmp_path):
    pl.write_all_local({"old": ["1.mp3"]}, tmp_path)
    (tmp_path / "new.m3u8").write_text("foreign")
    with pytest.raises(FileExistsError):
        pl.write_all_local({"new": ["2.mp3"]}, tmp_path)
    assert (tmp_path / "old.m3u8").exists()
    assert (tmp_path / ".mc-owned").read_text().split() == ["old.m3u8"]
    assert (tmp_path / "new.m3u8").read_text() == "foreign"


def test_malformed_tsv_row_fails(tmp_path):
    p = tmp_path / "m.tsv"
    p.write_text("filename\tdataless\tphone_path\na.mp3\t0\n", encoding="utf-8")
    with pytest.raises(ValueError, match="line 2"):
        pl.phone_paths(p)


def test_duplicate_members_hash_fails():
    embs = _two_clusters()
    names = {"sound-1": {"name": "A", "line": "x", "members_hash": "abc"},
             "sound-2": {"name": "B", "line": "x", "members_hash": "abc"}}
    with pytest.raises(ValueError, match="sound-1, sound-2"):
        pl.build_playlists(embs, [], names, [])


def _named_groups():
    from mc.discover import members_hash
    from mc.soundalike import soundalike_groups
    embs = _two_clusters()
    groups = soundalike_groups({f: e.style for f, e in embs.items()})
    names = {f"sound-{i}": {"name": f"G{i}", "line": "x", "members_hash": members_hash(g)}
             for i, g in enumerate(groups)}
    return embs, groups, names


def test_skip_removes_group():
    embs, groups, names = _named_groups()
    names["sound-0"]["skip"] = True
    lists, _, _ = pl.build_playlists(embs, [], names, [])
    assert "G0" not in lists and set(lists["G1"]) == set(groups[1])


def test_skip_with_stale_hash_raises():
    embs, _, names = _named_groups()
    names["sound-0"]["skip"] = True
    names["sound-0"]["members_hash"] = "deadbeef0000"
    with pytest.raises(ValueError, match="sound-0.*stale"):
        pl.build_playlists(embs, [], names, [])


def _mood_cand(members, h="aaaaaaaaaaaa"):
    return {"id": "mood-1", "kind": "mood", "members": members, "members_hash": h}


def test_adopt_writes_playlist_capped():
    embs, _, names = _named_groups()
    members = [f"m{i}.mp3" for i in range(45)]
    embs.update({m: _emb([0, 0, 1]) for m in members})
    names["mood-1"] = {"name": "Adopted", "line": "x", "members_hash": "aaaaaaaaaaaa", "adopt": True}
    lists, _, _ = pl.build_playlists(embs, [], names, [_mood_cand(members)])
    assert lists["Adopted"] == members[:40]


def test_adopt_with_stale_hash_raises():
    embs, _, names = _named_groups()
    names["mood-1"] = {"name": "Adopted", "line": "x", "members_hash": "bbbbbbbbbbbb", "adopt": True}
    with pytest.raises(ValueError, match="mood-1.*stale"):
        pl.build_playlists(embs, [], names, [_mood_cand(["a0.mp3"])])


def test_adopted_mood_disjoint_from_seeded(monkeypatch):
    monkeypatch.setattr(pl, "soundalike_groups", lambda embs: [])
    embs = {f"{i}.mp3": _emb([1, i * 0.01]) for i in range(6)}
    embs["x.mp3"] = _emb([0, 1])
    moods = [Mood("calm", ["0.mp3", "1.mp3", "2.mp3"], None)]
    names = {"mood-1": {"name": "Adopted", "line": "x", "members_hash": "aaaaaaaaaaaa", "adopt": True}}
    lists, log, _ = pl.build_playlists(embs, moods, names, [_mood_cand(["0.mp3", "x.mp3"])])
    assert lists["Adopted"] == ["x.mp3"]
    assert not set(lists["Adopted"]) & set(lists["calm"])
    assert any("removed 1 songs" in l for l in log)
