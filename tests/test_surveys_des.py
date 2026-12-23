"""Tests for DES data-vector downloads."""

import hashlib
from io import BytesIO
from urllib.error import URLError

import pytest

from binny.surveys import des, download_des_data

RELEASES = ("y1", "y3", "y6")


@pytest.fixture
def mock_product(monkeypatch):
    """Provide synthetic content with a matching checksum."""
    content = b"synthetic DES data vector"
    checksum = hashlib.sha256(content).hexdigest()

    for release in RELEASES:
        url, _ = des._PRODUCTS[release]
        monkeypatch.setitem(des._PRODUCTS, release, (url, checksum))

    return content


def test_product_inventory():
    """Tests that all three DES releases have registered download products."""
    assert set(des._PRODUCTS) == set(RELEASES)

    for url, checksum in des._PRODUCTS.values():
        assert url.startswith("https://")
        assert url.endswith(".fits")
        assert len(checksum) == 64
        assert int(checksum, 16) >= 0


@pytest.mark.parametrize("release", RELEASES)
def test_download_des_data(release, tmp_path, monkeypatch, mock_product):
    """Tests that each supported DES data vector is downloaded correctly."""
    expected_url, _ = des._PRODUCTS[release]

    def mock_urlopen(url, timeout):
        assert url == expected_url
        assert timeout == 60.0
        return BytesIO(mock_product)

    monkeypatch.setattr(des, "urlopen", mock_urlopen)

    path = download_des_data(release, output_dir=tmp_path)

    assert path == tmp_path / release / expected_url.rsplit("/", 1)[-1]
    assert path.read_bytes() == mock_product


@pytest.mark.parametrize("release", RELEASES)
def test_cached_download(release, tmp_path, monkeypatch, mock_product):
    """Tests that valid existing files are reused without network access."""
    url, _ = des._PRODUCTS[release]
    path = tmp_path / release / url.rsplit("/", 1)[-1]
    path.parent.mkdir(parents=True)
    path.write_bytes(mock_product)

    def fail_urlopen(*args, **kwargs):
        pytest.fail("Unexpected network request.")

    monkeypatch.setattr(des, "urlopen", fail_urlopen)

    assert download_des_data(release, output_dir=tmp_path) == path


def test_case_insensitive_download(tmp_path, monkeypatch, mock_product):
    """Tests that release names are case insensitive."""
    monkeypatch.setattr(
        des,
        "urlopen",
        lambda *args, **kwargs: BytesIO(mock_product),
    )

    path = download_des_data(" Y6 ", output_dir=tmp_path)

    assert path.parent.name == "y6"


def test_custom_timeout(tmp_path, monkeypatch, mock_product):
    """Tests that the requested network timeout is forwarded."""

    def mock_urlopen(url, timeout):
        assert timeout == 15.0
        return BytesIO(mock_product)

    monkeypatch.setattr(des, "urlopen", mock_urlopen)

    download_des_data("y6", output_dir=tmp_path, timeout=15.0)


def test_corrupted_existing_file(tmp_path):
    """Tests that corrupted existing files are rejected."""
    url, _ = des._PRODUCTS["y1"]
    path = tmp_path / "y1" / url.rsplit("/", 1)[-1]
    path.parent.mkdir(parents=True)
    path.write_bytes(b"corrupted")

    with pytest.raises(ValueError, match="Checksum mismatch"):
        download_des_data("y1", output_dir=tmp_path)

    assert path.read_bytes() == b"corrupted"


def test_overwrite_download(tmp_path, monkeypatch, mock_product):
    """Tests that explicit overwrite replaces a corrupted file."""
    url, _ = des._PRODUCTS["y3"]
    path = tmp_path / "y3" / url.rsplit("/", 1)[-1]
    path.parent.mkdir(parents=True)
    path.write_bytes(b"corrupted")

    monkeypatch.setattr(
        des,
        "urlopen",
        lambda *args, **kwargs: BytesIO(mock_product),
    )

    result = download_des_data(
        "y3",
        output_dir=tmp_path,
        overwrite=True,
    )

    assert result == path
    assert path.read_bytes() == mock_product


def test_corrupted_download(tmp_path, monkeypatch):
    """Tests that invalid downloaded content leaves no incomplete files."""
    monkeypatch.setattr(
        des,
        "urlopen",
        lambda *args, **kwargs: BytesIO(b"corrupted"),
    )

    with pytest.raises(ValueError, match="Checksum mismatch"):
        download_des_data("y6", output_dir=tmp_path)

    assert not list((tmp_path / "y6").iterdir())


def test_failed_overwrite_preserves_file(tmp_path, monkeypatch, mock_product):
    """Tests that invalid replacement content preserves an existing file."""
    url, _ = des._PRODUCTS["y6"]
    path = tmp_path / "y6" / url.rsplit("/", 1)[-1]
    path.parent.mkdir(parents=True)
    path.write_bytes(mock_product)

    monkeypatch.setattr(
        des,
        "urlopen",
        lambda *args, **kwargs: BytesIO(b"corrupted"),
    )

    with pytest.raises(ValueError, match="Checksum mismatch"):
        download_des_data("y6", output_dir=tmp_path, overwrite=True)

    assert path.read_bytes() == mock_product
    assert list(path.parent.iterdir()) == [path]


def test_network_failure(tmp_path, monkeypatch):
    """Tests that network failures do not leave incomplete files."""

    def fail_urlopen(*args, **kwargs):
        raise URLError("Network unavailable")

    monkeypatch.setattr(des, "urlopen", fail_urlopen)

    with pytest.raises(URLError):
        download_des_data("y6", output_dir=tmp_path)

    assert not list((tmp_path / "y6").iterdir())


@pytest.mark.parametrize("release", ["unknown", "y2", "y5", "../y6", ""])
def test_invalid_release(release, tmp_path):
    """Tests that unsupported DES releases are rejected."""
    with pytest.raises(ValueError, match="Unsupported DES release"):
        download_des_data(release, output_dir=tmp_path)
