"""Tests for atomic, browser-compatible video delivery."""

from __future__ import annotations

import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from demo.combined.backend.video_encoding import (
    VideoEncodingError,
    transcode_browser_mp4,
)


class VideoEncodingTests(unittest.TestCase):
    def test_ffmpeg_command_uses_browser_codec_and_optional_audio(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            annotated = root / "annotated.mp4"
            original = root / "original.mp4"
            output = root / "result.mp4"
            annotated.write_bytes(b"annotated")
            original.write_bytes(b"original")

            def successful_run(command, **_kwargs):
                Path(command[-1]).write_bytes(b"h264-result")
                return subprocess.CompletedProcess(command, 0, "", "")

            with patch(
                "demo.combined.backend.video_encoding.subprocess.run",
                side_effect=successful_run,
            ) as run:
                result = transcode_browser_mp4(
                    annotated,
                    output,
                    original_video=original,
                    executable="ffmpeg-test",
                )

            command = run.call_args.args[0]
            self.assertEqual(result, output.resolve())
            self.assertEqual(output.read_bytes(), b"h264-result")
            for marker in ("libx264", "yuv420p", "+faststart", "1:a:0?"):
                self.assertIn(marker, command)

    def test_failed_transcode_does_not_replace_existing_output(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            annotated = root / "annotated.mp4"
            output = root / "result.mp4"
            annotated.write_bytes(b"annotated")
            output.write_bytes(b"existing")
            failed = subprocess.CompletedProcess(["ffmpeg"], 1, "", "bad codec")

            with patch(
                "demo.combined.backend.video_encoding.subprocess.run",
                return_value=failed,
            ):
                with self.assertRaises(VideoEncodingError):
                    transcode_browser_mp4(
                        annotated,
                        output,
                        executable="ffmpeg-test",
                    )

            self.assertEqual(output.read_bytes(), b"existing")
            self.assertEqual(list(root.glob(".result.browser-*.mp4")), [])


if __name__ == "__main__":
    unittest.main()
