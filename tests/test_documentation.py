"""Run the copyable guide and check relative Markdown links in the checkout."""
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile
import unittest


ROOT = Path(__file__).resolve().parents[1]


class DocumentationTests(unittest.TestCase):
    def test_local_links(self):
        for doc in [*ROOT.glob("*.md"), *(ROOT / "docs").glob("*.md")]:
            prose = re.sub(r"```.*?```|`[^`]*`", "", doc.read_text(encoding="utf-8"), flags=re.S)
            for href in re.findall(r"\[[^\]\n]+\]\(([^ )]+)\)", prose):
                if href.startswith(("http://", "https://", "#", "mailto:")):
                    continue
                with self.subTest(doc=doc.name, href=href):
                    self.assertTrue((doc.parent / href.split("#")[0]).is_file())

    def test_guide_example(self):
        guide = (ROOT / "docs/guide.md").read_text(encoding="utf-8")
        code, = re.findall(r"```python\n(.*?)\n```", guide, re.S)
        with tempfile.TemporaryDirectory() as folder:
            script = Path(folder) / "trial.py"
            script.write_text(code, encoding="utf-8")
            run = subprocess.run([sys.executable, str(script)], cwd=folder, timeout=60,
                                 env=dict(os.environ, PYTHONPATH=str(ROOT)), text=True,
                                 capture_output=True)
            self.assertEqual(run.returncode, 0, run.stderr)
            self.assertIn("outputs [12, 12]", run.stdout)
            self.assertIn("restored True", run.stdout)
