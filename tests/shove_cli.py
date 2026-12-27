"""Common fixtures for command-line tests."""

from pathlib import Path
import subprocess
import tempfile
import unittest


class ShoveTest(unittest.TestCase):
    exe = Path(__file__).resolve().parents[1] / "build" / "shove"

    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        self.source = self.root / "source"
        self.archive = self.root / "archive"
        self.restored = self.root / "restored"

    def invoke(self, *args, expected=0, line=b"", preexec_fn=None):
        result = subprocess.run(
            [self.exe, *args],
            cwd=self.root,
            input=line,
            capture_output=True,
            timeout=60,
            start_new_session=True,
            preexec_fn=preexec_fn,
        )
        self.assertEqual(result.returncode, expected, (args, result.stderr))
        self.assertEqual(result.stdout, b"")
        self.assertEqual(list(self.root.glob(".shove.*")), [])
        return result.stderr
