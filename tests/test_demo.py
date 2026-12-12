import re
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
WEB = ROOT / "web"


class DemoTest(unittest.TestCase):
    def test_files_exist(self):
        for path in (WEB / "index.html", WEB / "immune.js", WEB / "style.css",
                     ROOT / "index.html"):
            self.assertTrue(path.is_file(), f"missing {path}")

    def test_no_external_urls(self):
        for path in (WEB / "index.html", WEB / "immune.js", WEB / "style.css",
                     ROOT / "index.html"):
            text = path.read_text(encoding="utf-8")
            # Inline SVG favicon uses the SVG XML namespace identifier inside a
            # data: URI; it is never fetched. Strip data URIs before checking.
            text = re.sub(r"data:[^\"]*\"", 'data:"', text)
            self.assertNotRegex(text, r"https?://", f"external URL in {path}")
            self.assertNotRegex(text, r"(?:src|href)\s*=\s*[\"']//",
                                f"protocol-relative URL in {path}")
            self.assertNotIn("@import", text, f"CSS import in {path}")

    def test_honest_label_present(self):
        html = (WEB / "index.html").read_text(encoding="utf-8")
        self.assertIn("in-browser simulation", html)
        self.assertIn("simulated attacks", html)

    def test_root_redirects_to_web(self):
        html = (ROOT / "index.html").read_text(encoding="utf-8")
        self.assertIn("web/", html)

    def test_controls_and_accessibility_hooks(self):
        html = (WEB / "index.html").read_text(encoding="utf-8")
        for hook in ('id="play"', 'id="step"', 'id="reset"', 'id="vaccinate"',
                     'id="loading"', 'aria-live'):
            self.assertIn(hook, html)
        css = (WEB / "style.css").read_text(encoding="utf-8")
        self.assertIn("prefers-reduced-motion", css)
        js = (WEB / "immune.js").read_text(encoding="utf-8")
        self.assertIn("keydown", js)


if __name__ == "__main__":
    unittest.main()
