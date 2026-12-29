import subprocess
import sys
import tempfile
import unittest
from pathlib import Path


class EntryTest(unittest.TestCase):
    def test_prepare(self):
        with tempfile.TemporaryDirectory() as temp:
            target = Path(temp) / 'native'
            subprocess.run([sys.executable, str(Path(__file__).resolve().parents[1] / 'run.py'),
                            'prepare', '--out', str(target)], check=True)
            self.assertTrue((target / 'README.md').is_file())
