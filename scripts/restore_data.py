"""Restore the original UCI archive from its eight GitHub parts."""
from pathlib import Path
from tempfile import NamedTemporaryFile
import hashlib
import json
import shutil

root = Path(__file__).resolve().parents[1]
target = root / "data/mhealth.zip"
expected = json.loads((root / "SHA256SUMS.json").read_text())["data/mhealth.zip"]


def verify(path):
    with path.open("rb") as source:
        if hashlib.file_digest(source, "sha256").hexdigest() != expected:
            raise ValueError(f"Checksum mismatch for {path}")


if not target.exists():
    with NamedTemporaryFile(dir=target.parent, delete=False) as output:
        temp = Path(output.name)
        try:
            for i in range(8):
                with Path(f"{target}.part{i:02d}").open("rb") as part:
                    shutil.copyfileobj(part, output)
        except BaseException:
            output.close()
            temp.unlink(missing_ok=True)
            raise
    try:
        verify(temp)
        temp.rename(target)
    finally:
        temp.unlink(missing_ok=True)
verify(target)
print("Verified data/mhealth.zip (SHA-256)")
