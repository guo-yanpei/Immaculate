"""SHA-256 digests for IMMACULATE inference artifacts."""

from hashlib import sha256
from pathlib import Path
from typing import Iterable, Union


_DOMAIN = b"IMMACULATE_ARTIFACT_DIGEST_V1\0"
_CHUNK_SIZE = 1024 * 1024


def write_artifact_digest(
    directory: Union[str, Path],
    filenames: Iterable[str],
) -> str:
    """Hash the named artifacts in the given order and write digest.sha256."""
    directory = Path(directory)
    digest = sha256(_DOMAIN)

    for filename in filenames:
        encoded_name = filename.encode("utf-8")
        artifact_path = directory / filename
        file_size = artifact_path.stat().st_size

        digest.update(len(encoded_name).to_bytes(8, "big"))
        digest.update(encoded_name)
        digest.update(file_size.to_bytes(8, "big"))
        with artifact_path.open("rb") as artifact:
            while chunk := artifact.read(_CHUNK_SIZE):
                digest.update(chunk)

    hex_digest = digest.hexdigest()
    (directory / "digest.sha256").write_text(
        f"{hex_digest}\n",
        encoding="ascii",
    )
    return hex_digest
