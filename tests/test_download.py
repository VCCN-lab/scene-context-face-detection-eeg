"""The dataset download: archive unpacking and the published Zenodo record."""

import zipfile

import pytest

from eegfaces import config as cfg
from eegfaces import download


def _zip(path, names):
    with zipfile.ZipFile(path, "w") as z:
        for name in names:
            z.writestr(name, "x")
    return path


def test_unpack_into_data(tmp_path):
    archive = _zip(tmp_path / "a.zip", ["data/README.md", "data/sub/x.tsv"])
    download.unpack(archive, tmp_path / "out")
    assert (tmp_path / "out" / "data" / "sub" / "x.tsv").read_text() == "x"


def test_unpack_rejects_members_outside_data(tmp_path):
    archive = _zip(tmp_path / "a.zip", ["data/README.md", "README.md"])
    with pytest.raises(ValueError):
        download.unpack(archive, tmp_path / "out")


@pytest.mark.zenodo
def test_zenodo_record_matches_config():
    """The published record holds data.zip with the pinned checksum."""
    requests = pytest.importorskip("requests")
    record = cfg.ZENODO_DOI.rsplit(".", 1)[1]
    r = requests.get(f"https://zenodo.org/api/records/{record}", timeout=60)
    r.raise_for_status()
    files = {f["key"]: f["checksum"] for f in r.json()["files"]}
    assert files == {"data.zip": cfg.ZENODO_HASH}
