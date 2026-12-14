"""End-to-end tests for the inference pipeline using the REAL checkpoint.

Run:  python -m unittest discover -s tests -v
"""

from __future__ import annotations

import io
import json
import tempfile
import unittest
from pathlib import Path

import torch
from PIL import Image
from torchvision import transforms

from src.inference import predict_image, predict_tensor, scores_from_logits
from src.metadata import load_metadata, MetadataError
from src.model_loader import ModelLoadError, load_model
from src.preprocessing import (
    ImageValidationError,
    MAX_FILE_BYTES,
    load_image_from_bytes,
    preprocess,
)

ROOT = Path(__file__).resolve().parent.parent
SAMPLE_DIR = ROOT / "tests" / "samples"


def _encode(img: Image.Image, fmt: str, **kw) -> bytes:
    buf = io.BytesIO()
    img.save(buf, format=fmt, **kw)
    return buf.getvalue()


def _gradient_image(w=320, h=240) -> Image.Image:
    img = Image.new("RGB", (w, h))
    px = img.load()
    for x in range(w):
        for y in range(h):
            px[x, y] = (x * 255 // w, y * 255 // h, 128)
    return img


class TestModel(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.lm = load_model()

    def test_architecture_and_classes(self):
        self.assertEqual(self.lm.architecture, "mycnn")
        self.assertEqual(self.lm.class_names, ["Non Venomous", "Venomous"])
        self.assertEqual(self.lm.img_size, 224)
        self.assertEqual(self.lm.output_dim, 2)
        self.assertFalse(self.lm.model.training, "model must be in eval mode")
        # 3 conv blocks + 3 linear layers (100352*1024 dominates)
        self.assertEqual(self.lm.num_parameters, 103_380_994)

    def test_class_mapping_matches_notebook(self):
        # Notebook: classes = sorted(os.listdir(...)); class_to_idx = enumerate(classes)
        expected = {c: i for i, c in enumerate(sorted(["Venomous", "Non Venomous"]))}
        actual = {c: i for i, c in enumerate(self.lm.class_names)}
        self.assertEqual(actual, expected)

    def test_dummy_forward_and_scores(self):
        t = torch.zeros(1, 3, 224, 224)
        r = predict_tensor(self.lm, t)
        self.assertEqual(len(r.ranked), 2)
        self.assertAlmostEqual(sum(c.score for c in r.ranked), 1.0, places=5)
        self.assertGreaterEqual(r.ranked[0].score, r.ranked[1].score)
        self.assertEqual(r.top_class, self.lm.class_names[r.top_index])
        # softmax applied exactly once
        manual = torch.softmax(torch.tensor([r.logits]), dim=1)[0]
        self.assertAlmostEqual(r.top_score, float(manual[r.top_index]), places=6)

    def test_deterministic(self):
        img = _gradient_image()
        a, b = predict_image(self.lm, img), predict_image(self.lm, img)
        self.assertEqual(a.top_class, b.top_class)
        self.assertAlmostEqual(a.top_score, b.top_score, places=6)

    def test_missing_checkpoint(self):
        with self.assertRaises(ModelLoadError):
            load_model(checkpoint_path=ROOT / "models" / "does_not_exist.pth")

    def test_corrupted_checkpoint(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "bad.pth"
            p.write_bytes(b"not a checkpoint")
            with self.assertRaises(ModelLoadError):
                load_model(checkpoint_path=p)

    def test_invalid_download_url(self):
        from src.model_loader import _download_checkpoint
        with tempfile.TemporaryDirectory() as d:
            with self.assertRaises(ModelLoadError):
                _download_checkpoint("ftp://example.com/model.pth", Path(d) / "m.pth")
            with self.assertRaises(ModelLoadError):
                _download_checkpoint("not-a-url", Path(d) / "m.pth")

    def test_real_sample_images(self):
        """Runs on any images placed in tests/samples (prints results)."""
        files = sorted(p for p in SAMPLE_DIR.glob("*") if p.suffix.lower() in {".jpg", ".jpeg", ".png", ".webp"}) if SAMPLE_DIR.exists() else []
        if not files:
            self.skipTest("no real sample images in tests/samples")
        for f in files:
            r = predict_image(self.lm, load_image_from_bytes(f.read_bytes()))
            print(f"\n  [real image] {f.name}: {r.top_class} "
                  + ", ".join(f"{c.class_name}={c.score:.4f}" for c in r.ranked))


class TestPreprocessing(unittest.TestCase):
    def test_matches_notebook_transform_exactly(self):
        notebook_tf = transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5)),
        ])
        img = _gradient_image()
        ours = preprocess(load_image_from_bytes(_encode(img, "PNG")))
        ref = notebook_tf(img.convert("RGB")).unsqueeze(0)
        self.assertEqual(tuple(ours.shape), (1, 3, 224, 224))
        self.assertTrue(torch.equal(ours, ref))
        self.assertGreaterEqual(float(ours.min()), -1.0)
        self.assertLessEqual(float(ours.max()), 1.0)

    def test_formats_and_modes(self):
        base = _gradient_image()
        for fmt, img in [("JPEG", base), ("PNG", base.convert("RGBA")),
                         ("WEBP", base), ("PNG", base.convert("L")), ("PNG", base.convert("P"))]:
            out = load_image_from_bytes(_encode(img, fmt))
            self.assertEqual(out.mode, "RGB", fmt)

    def test_exif_orientation(self):
        img = _gradient_image(300, 100)
        exif = Image.Exif()
        exif[0x0112] = 6  # rotate 90 CW
        out = load_image_from_bytes(_encode(img, "JPEG", exif=exif))
        self.assertEqual(out.size, (100, 300))

    def test_invalid_inputs(self):
        cases = {
            "empty": b"",
            "random bytes": b"\x00\x01garbage" * 100,
            "truncated jpeg": _encode(_gradient_image(), "JPEG")[:200],
            "gif not allowed": _encode(_gradient_image(), "GIF"),
            "too small": _encode(Image.new("RGB", (8, 8)), "PNG"),
            "too large file": b"\xff" * (MAX_FILE_BYTES + 1),
        }
        for name, data in cases.items():
            with self.subTest(name):
                with self.assertRaises(ImageValidationError):
                    load_image_from_bytes(data)


class TestOutputHandling(unittest.TestCase):
    def test_single_logit_sigmoid(self):
        s = scores_from_logits(torch.tensor([[0.0]]))
        self.assertTrue(torch.allclose(s, torch.tensor([0.5, 0.5])))

    def test_bad_output_shape(self):
        from src.inference import InferenceError
        with self.assertRaises(InferenceError):
            scores_from_logits(torch.zeros(2, 2))
        with self.assertRaises(InferenceError):
            scores_from_logits(torch.tensor([[float("nan"), 1.0]]))


class TestMetadata(unittest.TestCase):
    def test_real_metadata(self):
        m = load_metadata()
        self.assertEqual(m.label_type, "venom_category")
        self.assertEqual(m.lookup("Venomous").venom_status, "Venomous")
        self.assertEqual(m.lookup("Non Venomous").venom_status, "Non-Venomous")
        self.assertTrue(m.lookup("Venomous").source)
        self.assertEqual(m.missing_for(["Non Venomous", "Venomous"]), [])

    def test_missing_and_invalid_records(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "m.json"
            p.write_text(json.dumps({"classes": {
                "A": {"venom_status": "Venomous"},                       # no source
                "B": {"venom_status": "Deadly", "source": "http://x"},   # invalid status
            }}), encoding="utf-8")
            m = load_metadata(p)
            self.assertEqual(m.lookup("A").venom_status, "Unknown")
            self.assertEqual(m.lookup("B").venom_status, "Unknown")
            self.assertFalse(m.lookup("Z").found)
            self.assertEqual(m.lookup("Z").venom_status, "Unknown")

    def test_missing_file(self):
        with self.assertRaises(MetadataError):
            load_metadata(Path("does/not/exist.json"))


if __name__ == "__main__":
    unittest.main(verbosity=2)
