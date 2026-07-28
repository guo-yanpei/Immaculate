import tempfile
import unittest
from pathlib import Path

from artifact_hash import write_artifact_digest


class ArtifactHashTest(unittest.TestCase):
    def test_digest_is_deterministic_and_detects_changes(self):
        filenames = ("topk_indices.pkl", "output_token_ids.npy")

        with tempfile.TemporaryDirectory() as first_dir:
            first_path = Path(first_dir)
            (first_path / filenames[0]).write_bytes(b"indices")
            (first_path / filenames[1]).write_bytes(b"tokens")
            first_digest = write_artifact_digest(first_path, filenames)
            repeated_digest = write_artifact_digest(first_path, filenames)

            self.assertEqual(first_digest, repeated_digest)
            self.assertEqual(
                (first_path / "digest.sha256").read_text(encoding="ascii"),
                f"{first_digest}\n",
            )

            (first_path / filenames[1]).write_bytes(b"changed tokens")
            changed_digest = write_artifact_digest(first_path, filenames)

            self.assertNotEqual(first_digest, changed_digest)


if __name__ == "__main__":
    unittest.main()
