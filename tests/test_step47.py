"""Step47 測試：QR 匯入修正（中文路徑讀圖、多尺度重試、錯誤區分）。"""
import os
import sys
import tempfile
import types
import unittest

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
SRC = os.path.join(ROOT, "sv_ai_v2")
sys.path.insert(0, SRC)

import deck_import as di  # noqa: E402


class FakeImg:
    shape = (100, 100, 3)


def make_cv2(decode_texts=None, imdecode_ok=True):
    cv2 = types.SimpleNamespace()
    cv2.IMREAD_COLOR = 1
    cv2.COLOR_BGR2GRAY = 6
    cv2.INTER_CUBIC = 2
    cv2.INTER_AREA = 3
    cv2.ADAPTIVE_THRESH_GAUSSIAN_C = 1
    cv2.THRESH_BINARY = 0
    cv2.THRESH_OTSU = 8
    calls = {"imdecode": 0, "imread": 0, "variants": 0}

    def imdecode(data, flag):
        calls["imdecode"] += 1
        return FakeImg() if imdecode_ok else None

    def imread(path):
        calls["imread"] += 1
        return None  # 模擬 Windows 中文路徑失敗

    class Detector:
        def detectAndDecodeMulti(self, variant):
            calls["variants"] += 1
            texts = decode_texts or []
            return (bool(texts), texts, None, None)

        def detectAndDecode(self, variant):
            texts = decode_texts or []
            return (texts[0] if texts else "", None, None)

    cv2.imdecode = imdecode
    cv2.imread = imread
    cv2.QRCodeDetector = Detector
    cv2.cvtColor = lambda img, code: FakeImg()
    cv2.resize = lambda img, d, fx, fy, interpolation: FakeImg()
    cv2.adaptiveThreshold = lambda *a: FakeImg()
    cv2.threshold = lambda *a: (0, FakeImg())
    cv2._calls = calls
    return cv2


class TestQrReadFix(unittest.TestCase):
    def test_chinese_path_uses_fromfile_not_imread(self):
        with tempfile.TemporaryDirectory() as td:
            zh_dir = os.path.join(td, "圖片", "Screenshots")
            os.makedirs(zh_dir)
            path = os.path.join(zh_dir, "Screenshot 2026.png")
            with open(path, "wb") as fh:
                fh.write(b"\x89PNG fake")
            cv2 = make_cv2(decode_texts=["https://example.com/deck"])
            contents, error = di._decode_with_opencv(cv2, path)
            self.assertIsNone(error)
            self.assertEqual(contents, ["https://example.com/deck"])
            self.assertEqual(cv2._calls["imread"], 0)
            self.assertGreaterEqual(cv2._calls["imdecode"], 1)

    def test_format_error_distinguished(self):
        cv2 = make_cv2(imdecode_ok=False)
        contents, error = di._decode_with_opencv(cv2, b"not an image")
        self.assertEqual(contents, [])
        self.assertIn("格式", error)

    def test_path_error_distinguished(self):
        cv2 = make_cv2()
        img, kind, detail = di._read_image_opencv(
            cv2, "/nonexistent/圖片/x.png")
        self.assertIsNone(img)
        self.assertEqual(kind, "path")
        self.assertIn("路徑", detail)

    def test_multiscale_variants(self):
        cv2 = make_cv2()
        variants = di._qr_variants(cv2, FakeImg())
        self.assertGreaterEqual(len(variants), 5)

    def test_no_qr_tries_multiple_variants(self):
        cv2 = make_cv2(decode_texts=[])
        contents, error = di._decode_with_opencv(cv2, b"img")
        self.assertEqual(contents, [])
        self.assertIsNone(error)
        self.assertGreater(cv2._calls["variants"], 2)


if __name__ == "__main__":
    unittest.main()
