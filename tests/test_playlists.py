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


def test_push_calls_adb_and_raises_with_stderr():
    with mock.patch("mc.playlists.subprocess.run") as run:
        pl.push({"a.m3u8": "#EXTM3U\n"})
    cmds = [c.args[0] for c in run.call_args_list]
    assert cmds[0] == ["adb", "shell", "mkdir", "-p", "/sdcard/Music/Playlists"]
    assert cmds[1][:2] == ["adb", "push"] and cmds[1][3] == "/sdcard/Music/Playlists/a.m3u8"
    err = subprocess.CalledProcessError(1, "adb", stderr="no devices")
    with mock.patch("mc.playlists.subprocess.run", side_effect=[None, err]):
        with pytest.raises(RuntimeError, match="no devices"):
            pl.push({"a.m3u8": "x"})


def _emb(v):
    v = np.array(v, dtype=np.float32)
    return Embedding(style=v, mood=v, middle=v, descriptors={})


def test_build_fails_listing_all_problems():
    embs = {f"{i}.mp3": _emb([1, i * 0.01]) for i in range(6)}
    moods = [Mood(None, ["0.mp3"], None), Mood("ok", ["0.mp3", "1.mp3"], None)]
    with pytest.raises(ValueError) as e:
        pl.build_playlists(embs, moods, {})
    msg = str(e.value)
    assert "mood #1" in msg and "mood #2" in msg


def test_build_mood_playlist(monkeypatch):
    monkeypatch.setattr(pl, "soundalike_groups", lambda embs: [])
    embs = {f"{i}.mp3": _emb([1, i * 0.01]) for i in range(6)}
    embs["far.mp3"] = _emb([-1, 0.5])
    moods = [Mood("calm", ["0.mp3", "1.mp3", "2.mp3"], None)]
    lists, log = pl.build_playlists(embs, moods, {})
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
    lists, _ = pl.build_playlists(embs, [], names)
    for i, g in enumerate(groups):
        assert set(lists[f"G{i}"]) == set(g)


def test_sound_group_without_matching_hash_fails():
    embs = _two_clusters()
    names = {"sound-1": {"name": "G", "line": "x", "members_hash": "deadbeef0000"}}
    with pytest.raises(ValueError, match="members_hash"):
        pl.build_playlists(embs, [], names)


def test_push_mkdir_failure_includes_stderr():
    err = subprocess.CalledProcessError(1, "adb", stderr="device unauthorized\n")
    with mock.patch("mc.playlists.subprocess.run", side_effect=err):
        with pytest.raises(RuntimeError, match="device unauthorized"):
            pl.push({"a.m3u8": "x"})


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
        pl.build_playlists(embs, [], names)
