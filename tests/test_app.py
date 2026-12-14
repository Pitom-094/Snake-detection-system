"""Headless Streamlit UI test (streamlit.testing.v1.AppTest).

Verifies the app script runs end-to-end with the real model: no exceptions,
model loaded (no error banners), safety notice present, Identify button
disabled until an image is loaded, upload/sample prediction flow, and
invalid upload error handling.
"""

from __future__ import annotations

import unittest
from pathlib import Path

from streamlit.testing.v1 import AppTest

ROOT = Path(__file__).resolve().parent.parent
APP = str(ROOT / "app.py")
SAMPLE = ROOT / "tests" / "samples" / "notebook_cell39_true_venomous.png"


def _button_by_label(at: AppTest, needle: str):
    for b in at.button:
        if needle in b.label:
            return b
    raise AssertionError(f"Button containing {needle!r} not found. Found: {[b.label for b in at.button]}")


class TestStreamlitApp(unittest.TestCase):
    def test_app_renders(self):
        at = AppTest.from_file(APP, default_timeout=120).run()
        self.assertEqual(len(at.exception), 0, [e.value for e in at.exception])
        self.assertEqual(len(at.error), 0, [e.value for e in at.error])

        page_html = " ".join(m.value for m in at.markdown)
        self.assertIn("Bangladesh Snake Classifier", page_html)
        self.assertIn("AI-Based Snake Species Recognition and Classification", page_html)
        self.assertIn("Waiting for a snake photo", page_html)

        identify_btn = _button_by_label(at, "Identify Snake")
        self.assertTrue(identify_btn.disabled, "Identify button must be disabled without an image")

        sidebar_html = " ".join(m.value for m in at.sidebar.markdown)
        self.assertIn("Custom CNN", sidebar_html)
        self.assertIn("Non Venomous, Venomous", sidebar_html)

    def test_upload_and_identify(self):
        if not SAMPLE.is_file():
            self.skipTest("sample image missing")
        at = AppTest.from_file(APP, default_timeout=120).run()
        at.file_uploader[0].set_value((SAMPLE.name, SAMPLE.read_bytes(), "image/png")).run()
        self.assertEqual(len(at.error), 0, [e.value for e in at.error])

        identify_btn = _button_by_label(at, "Identify Snake")
        self.assertFalse(identify_btn.disabled, "button must be enabled after a valid upload")

        identify_btn.click().run()
        self.assertEqual(len(at.exception), 0, [e.value for e in at.exception])
        self.assertEqual(len(at.error), 0, [e.value for e in at.error])
        page = " ".join(m.value for m in at.markdown)
        self.assertIn("Predicted category", page)
        self.assertIn("Model score", page)
        self.assertIn("not calibrated probabilities", page)
        self.assertIn("Venom status (label)", page)
        self.assertIn("kaggle.com/datasets/adityasharma01/snake-dataset-india", page)
        self.assertEqual(len(at.session_state["history"]), 1)

    def test_try_sample_image_flow(self):
        if not SAMPLE.is_file():
            self.skipTest("sample image missing")
        at = AppTest.from_file(APP, default_timeout=120).run()
        sample_btn = _button_by_label(at, "Try Sample Image")
        sample_btn.click().run()
        self.assertEqual(len(at.exception), 0, [e.value for e in at.exception])
        identify_btn = _button_by_label(at, "Identify Snake")
        self.assertFalse(identify_btn.disabled)

        identify_btn.click().run()
        self.assertEqual(len(at.exception), 0, [e.value for e in at.exception])
        self.assertIsNotNone(at.session_state["result"])

    def test_invalid_upload_shows_error(self):
        at = AppTest.from_file(APP, default_timeout=120).run()
        at.file_uploader[0].set_value(("fake.png", b"this is not an image", "image/png")).run()
        self.assertEqual(len(at.exception), 0)
        self.assertEqual(len(at.error), 1)
        self.assertIn("not a valid image", at.error[0].value)
        identify_btn = _button_by_label(at, "Identify Snake")
        self.assertTrue(identify_btn.disabled)


if __name__ == "__main__":
    unittest.main(verbosity=2)
