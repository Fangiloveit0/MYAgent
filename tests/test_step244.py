import io
import sys
import unittest


class TestStep244(unittest.TestCase):
    def test_cp950_stream_reconfigure(self):
        buf = io.BytesIO()
        stream = io.TextIOWrapper(buf, encoding="cp950", errors="strict")
        with self.assertRaises(UnicodeEncodeError):
            stream.write("\u5b9f")
            stream.flush()
        stream.reconfigure(encoding="utf-8", errors="replace")
        stream.write("\u5b9f")
        stream.flush()
        self.assertIn("\u5b9f".encode("utf-8"), buf.getvalue())

    def test_main_has_reconfigure(self):
        with open("sv_ai_v2/main.py", encoding="utf-8") as f:
            src = f.read()
        self.assertIn('reconfigure(encoding="utf-8"', src)


if __name__ == "__main__":
    unittest.main()
