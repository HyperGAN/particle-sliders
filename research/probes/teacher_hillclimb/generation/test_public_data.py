"""The checksum file should cover every published result, including figures."""

from hashlib import file_digest

from .simulate import DATA


def test_complete_result_manifest():
    supplied = (DATA.parent / "SHA256SUMS").read_text().splitlines()
    files = sorted(DATA.iterdir())
    assert files and len(files) == len(supplied)
    for line, path in zip(supplied, files, strict=True):
        assert path.is_file() and not path.is_symlink()
        with path.open("rb") as stream:
            digest = file_digest(stream, "sha256").hexdigest()
        assert line == f"{digest}  results/{path.name}"
