import hashlib

import numpy as np
import soundfile as sf

from bargesense.data import download, normalise


def test_manifest_lists_every_file_with_checksum(tmp_path):
    (tmp_path / "a").mkdir()
    (tmp_path / "a" / "x.txt").write_bytes(b"abc")
    manifest = download.write_manifest(tmp_path)
    download.write_manifest(tmp_path)  # must not list itself on a second run
    assert manifest.read_text() == f"{hashlib.sha256(b'abc').hexdigest()}  a/x.txt\n"


def test_convert_tree_makes_16k_mono_and_reports_bad_files(tmp_path):
    raw, out = tmp_path / "raw", tmp_path / "out"
    (raw / "set").mkdir(parents=True)
    sf.write(raw / "set" / "s.wav", np.zeros((8000, 2), dtype=np.float32), 8000)
    (raw / "set" / "bad.wav").write_bytes(b"not audio")
    written, failed = normalise.convert_tree(raw, out)
    assert written == 1 and [p.name for p in failed] == ["bad.wav"]
    info = sf.info(out / "set" / "s.wav")
    assert (info.samplerate, info.channels, info.frames) == (16000, 1, 16000)
