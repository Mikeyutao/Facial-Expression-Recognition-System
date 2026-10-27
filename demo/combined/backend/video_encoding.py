"""Browser-compatible MP4 encoding for annotated inference videos."""

from __future__ import annotations

import os
from pathlib import Path
import subprocess
from typing import Sequence
import uuid


class VideoEncodingError(RuntimeError):
    """Raised when FFmpeg cannot produce the browser delivery artifact."""


def bundled_ffmpeg_executable() -> str:
    """Return the FFmpeg binary installed by ``imageio-ffmpeg``."""
    try:
        import imageio_ffmpeg
    except ImportError as exc:
        raise ImportError(
            "imageio-ffmpeg is required to create browser-compatible MP4 output"
        ) from exc
    return imageio_ffmpeg.get_ffmpeg_exe()


def _command(
    executable: str,
    annotated_video: Path,
    original_video: Path,
    temporary_output: Path,
) -> list[str]:
    return [
        executable,
        "-y",
        "-hide_banner",
        "-loglevel",
        "error",
        "-i",
        str(annotated_video),
        "-i",
        str(original_video),
        "-map",
        "0:v:0",
        "-map",
        "1:a:0?",
        "-c:v",
        "libx264",
        "-preset",
        "medium",
        "-crf",
        "20",
        "-pix_fmt",
        "yuv420p",
        "-movflags",
        "+faststart",
        "-c:a",
        "aac",
        "-b:a",
        "128k",
        "-shortest",
        str(temporary_output),
    ]


def transcode_browser_mp4(
    annotated_video: str | Path,
    output_path: str | Path,
    *,
    original_video: str | Path | None = None,
    executable: str | None = None,
) -> Path:
    """Atomically create an H.264/yuv420p/faststart MP4.

    The annotated OpenCV video supplies the image stream.  When an original
    input is provided, its first audio stream is retained when present.
    """
    annotated = Path(annotated_video).expanduser().resolve()
    output = Path(output_path).expanduser().resolve()
    original = (
        Path(original_video).expanduser().resolve()
        if original_video is not None
        else annotated
    )
    if not annotated.is_file() or annotated.stat().st_size == 0:
        raise FileNotFoundError(f"Annotated video not found: {annotated}")
    if not original.is_file():
        raise FileNotFoundError(f"Original video not found: {original}")
    if output.suffix.lower() != ".mp4":
        raise ValueError("Browser delivery output must use the .mp4 extension")
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_name(
        f".{output.stem}.browser-{uuid.uuid4().hex}.mp4"
    )
    command = _command(
        executable or bundled_ffmpeg_executable(),
        annotated,
        original,
        temporary,
    )
    try:
        completed = subprocess.run(
            command,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            check=False,
        )
        if completed.returncode != 0:
            detail = (completed.stderr or completed.stdout or "unknown FFmpeg error").strip()
            raise VideoEncodingError(f"FFmpeg exited with code {completed.returncode}: {detail}")
        if not temporary.is_file() or temporary.stat().st_size == 0:
            raise VideoEncodingError("FFmpeg completed without creating a non-empty MP4")
        os.replace(temporary, output)
        return output
    finally:
        temporary.unlink(missing_ok=True)


def browser_codec_markers() -> Sequence[str]:
    """Public acceptance markers used by diagnostics and tests."""
    return ("h264", "yuv420p", "faststart")
