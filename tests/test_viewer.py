"""Check the offline report with synthetic arrays and no browser dependency."""

from base64 import b64decode
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from piano import viewer


def inputs(rows=3, frames=4):
    return dict(
        times=np.arange(frames) * .1,
        frequencies=np.geomspace(27.5, 440, rows),
        spectrum=np.zeros((rows, frames), dtype="f"),
        reconstruction=np.zeros((rows, frames), dtype="f"),
        activation=np.zeros((88, frames), dtype="f"),
        notes=[], pedals=[], duration=.1 * frames,
    )


class ViewerTests(unittest.TestCase):
    def report(self, result, title="Piano"):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "nested" / "report.html"
            viewer.write_viewer(result, path, title)
            html = path.read_text(encoding="utf-8")
        return html, json.loads(html.split('id="data">', 1)[1].split("</script>", 1)[0])

    def test_offline_and_title_is_inert(self):
        result = inputs()
        result["notes"] = [dict(start=.05, end=.16, pitch=np.int32(63),
                                velocity=np.uint8(90), confidence=np.float32(.75))]
        result["pedals"] = [dict(start=.1, end=.3)]
        html, data = self.report(result, "练习 & </script><script>alert(1)</script>")
        self.assertIn("练习 &amp; &lt;/script&gt;", html)
        self.assertEqual(html.count("<script"), 2)
        self.assertNotRegex(html, r"https?://|<audio|<script src|fetch\(")
        self.assertEqual(data["notes"], [[.05, .16, 63, 90, .75]])
        self.assertEqual(data["pedals"], [[.1, .3]])
        for panel in ("spectrum", "reconstruction", "residual", "activation",
                      "roll", "velocity", "pedal"):
            self.assertIn('<canvas id="' + panel + '"', html)

    def test_common_db_scale_and_signed_residual(self):
        result = inputs()
        result["spectrum"][0] = [1, .1, 0, .01]
        result["reconstruction"][0] = [0, .1, .1, 0]
        result["activation"][87, 2] = .5
        result["activation"][0, 0] = .125
        _, data = self.report(result)
        self.assertFalse(data["silent"])
        for key, expected in (("spectrum", [255, 170, 0, 85]),
                              ("reconstruction", [0, 170, 170, 0]),
                              ("residual", [255, 128, 43, 170])):
            self.assertEqual(list(b64decode(data[key])[:4]), expected)
        self.assertEqual(b64decode(data["activation"])[87 * 4 + 2], 255)
        self.assertEqual(b64decode(data["activation"])[0], 128)
        self.assertAlmostEqual(result["spectrum"][0, 1], .1)

    def test_silence_empty_and_single_frame(self):
        for rows, frames in ((3, 0), (0, 0), (1, 1), (3, 40)):
            with self.subTest(rows=rows, frames=frames):
                _, data = self.report(inputs(rows, frames))
                self.assertTrue(data["silent"])
                self.assertEqual(b64decode(data["spectrum"]), bytes(rows * frames))
                self.assertEqual(b64decode(data["residual"]), b"\x80" * rows * frames)
                self.assertEqual(b64decode(data["activation"]), bytes(88 * frames))

    def test_pool_before_display_and_preserve_events(self):
        result = inputs(rows=5, frames=7)
        # Two equal maxima in the same pool, at different times. Subtracting
        # the pooled images would incorrectly hide the strong negative error.
        result["spectrum"][0, 0] = 1
        result["reconstruction"][0, :2] = [.9, 1]
        result["activation"][42, -1] = 1
        result["notes"] = [dict(start=.512, end=.518, pitch=63, velocity=87,
                                confidence=.9)]
        with patch.object(viewer, "_MAX_TIMES", 3), patch.object(viewer, "_MAX_BINS", 2):
            _, data = self.report(result)
        self.assertEqual(len(data["hz"]), 2)
        np.testing.assert_allclose(data["times"], [.05, .25, .5])
        self.assertEqual(len(b64decode(data["spectrum"])), 6)
        self.assertEqual(b64decode(data["residual"])[0], 1)
        self.assertEqual(b64decode(data["activation"])[42 * 3 + 2], 255)
        self.assertEqual(data["notes"][0][:2], [.512, .518])

    def test_misaligned_data_rejected(self):
        result = inputs()
        result["activation"] = result["activation"].T
        with self.assertRaises(ValueError):
            self.report(result)


if __name__ == "__main__":
    unittest.main()
