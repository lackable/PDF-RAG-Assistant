import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


class StaticSecurityTests(unittest.TestCase):
    def test_frontend_uses_same_origin_api(self):
        script = (ROOT / "static" / "app.js").read_text(encoding="utf-8")
        self.assertIn('const API_BASE = "/api";', script)
        self.assertNotIn("http://localhost:8000/api", script)

    def test_markdown_escapes_before_formatting(self):
        script = (ROOT / "static" / "app.js").read_text(encoding="utf-8")
        function = script.split("function formatMarkdown(text)", 1)[1].split(
            "function safeElementType", 1
        )[0]
        self.assertIn("let html = escapeHtml(text)", function)

    def test_google_font_dependency_removed(self):
        page = (ROOT / "static" / "index.html").read_text(encoding="utf-8")
        self.assertNotIn("fonts.googleapis.com", page)


if __name__ == "__main__":
    unittest.main()
