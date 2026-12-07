#!/usr/bin/env python3
"""Transcribe video audio into plain text and SRT subtitles."""

from __future__ import annotations

import argparse
import math
import shutil
import string
import subprocess
import sys
import tempfile
import wave
from pathlib import Path
from typing import Any, Callable


DEFAULT_MODEL = "dmusingu/WHISPER-SMALL-LUGANDA-ASR-CV-14"
SAMPLE_RATE = 16_000
DEFAULT_CHUNK_SECONDS = 30.0
OVERLAP_SECONDS = 2.0


def positive_float(value: str) -> float:
    """Parse a positive floating-point command-line value."""
    try:
        parsed = float(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError("must be a number greater than zero") from exc
    if not math.isfinite(parsed) or parsed <= 0:
        raise argparse.ArgumentTypeError("must be a number greater than zero")
    return parsed


def format_timestamp(seconds: float) -> str:
    """Format seconds as an SRT timestamp, rounding to the nearest millisecond."""
    total_milliseconds = max(0, round(seconds * 1000))
    hours, remainder = divmod(total_milliseconds, 3_600_000)
    minutes, remainder = divmod(remainder, 60_000)
    whole_seconds, milliseconds = divmod(remainder, 1000)
    return f"{hours:02d}:{minutes:02d}:{whole_seconds:02d},{milliseconds:03d}"


def extract_audio(video_path: Path, audio_path: Path) -> None:
    """Convert a video file to a 16 kHz, mono, signed 16-bit PCM WAV file."""
    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg is None:
        raise RuntimeError(
            "ffmpeg was not found on PATH. Install ffmpeg and make sure the "
            "ffmpeg executable is available from your terminal."
        )

    command = [
        ffmpeg,
        "-nostdin",
        "-hide_banner",
        "-loglevel",
        "error",
        "-y",
        "-i",
        str(video_path),
        "-vn",
        "-ac",
        "1",
        "-ar",
        str(SAMPLE_RATE),
        "-acodec",
        "pcm_s16le",
        "-f",
        "wav",
        str(audio_path),
    ]
    try:
        subprocess.run(command, check=True, capture_output=True, text=True)
    except subprocess.CalledProcessError as exc:
        details = exc.stderr.strip() or "ffmpeg did not provide an error message"
        raise RuntimeError(f"Could not extract audio from {video_path}:\n{details}") from exc


def load_transcriber(model_name: str) -> Any:
    """Load the selected Hugging Face ASR model on the best available device."""
    try:
        import torch
        from transformers import AutoModelForSpeechSeq2Seq, AutoProcessor, pipeline
    except ImportError as exc:
        raise ImportError(
            "ASR dependencies are missing. Install them with "
            "`python -m pip install -r requirements.txt`."
        ) from exc

    use_cuda = torch.cuda.is_available()
    dtype = torch.float16 if use_cuda else torch.float32
    model = AutoModelForSpeechSeq2Seq.from_pretrained(
        model_name,
        torch_dtype=dtype,
        low_cpu_mem_usage=True,
        attn_implementation="sdpa",
    )
    processor = AutoProcessor.from_pretrained(model_name)

    # Let Whisper detect the language from the audio instead of forcing one
    # language token, which is important for Luganda/English code-switching.
    model.config.forced_decoder_ids = None
    model.generation_config.forced_decoder_ids = None
    if hasattr(model.generation_config, "language"):
        model.generation_config.language = None
    model.generation_config.task = "transcribe"

    return pipeline(
        "automatic-speech-recognition",
        model=model,
        tokenizer=processor.tokenizer,
        feature_extractor=processor.feature_extractor,
        device=0 if use_cuda else -1,
    )


def _read_audio_window(
    audio_file: wave.Wave_read, start_frame: int, frame_count: int
) -> Any:
    """Read one PCM16 WAV window as normalized float32 samples."""
    import numpy as np

    audio_file.setpos(start_frame)
    raw_audio = audio_file.readframes(frame_count)
    samples = np.frombuffer(raw_audio, dtype="<i2")
    return samples.astype(np.float32) / 32768.0


def _text_from_output(output: dict[str, Any]) -> str:
    text = output.get("text", "")
    return " ".join(str(text).split())


def _append_without_overlap(previous: str, current: str) -> str:
    """Append a chunk transcript, removing an exact repeated word overlap."""
    previous_words = previous.split()
    current_words = current.split()

    def comparable(word: str) -> str:
        return word.casefold().strip(string.punctuation)

    max_overlap = min(len(previous_words), len(current_words), 40)
    overlap = 0
    for candidate_size in range(max_overlap, 1, -1):
        previous_suffix = [
            comparable(word) for word in previous_words[-candidate_size:]
        ]
        current_prefix = [comparable(word) for word in current_words[:candidate_size]]
        if previous_suffix == current_prefix:
            overlap = candidate_size
            break
    return " ".join(current_words[overlap:])


def _append_subtitle_segment(
    segments: list[tuple[float, float, str]], start: float, end: float, text: str
) -> None:
    """Append a subtitle unless the chunk overlap repeated the same segment."""
    normalized_text = " ".join(
        word.casefold().strip(string.punctuation) for word in text.split()
    )
    for previous_start, previous_end, previous_text in reversed(segments):
        if start - previous_start > OVERLAP_SECONDS * 2:
            break
        previous_normalized = " ".join(
            word.casefold().strip(string.punctuation)
            for word in previous_text.split()
        )
        if (
            normalized_text == previous_normalized
            and start <= previous_end + 1.0
            and end >= previous_start - 1.0
        ):
            return
    segments.append((start, end, text))


def transcribe_audio(
    audio_path: Path,
    transcriber: Any,
    chunk_seconds: float,
    progress_callback: Callable[[int, int], None] | None = None,
) -> tuple[str, list[tuple[float, float, str]]]:
    """Transcribe overlapping windows and retain timestamped subtitle segments."""
    from tqdm import tqdm

    with wave.open(str(audio_path), "rb") as audio_file:
        if audio_file.getnchannels() != 1 or audio_file.getframerate() != SAMPLE_RATE:
            raise RuntimeError("Extracted WAV audio has an unexpected format.")
        if audio_file.getsampwidth() != 2:
            raise RuntimeError("Extracted WAV audio is not 16-bit PCM.")

        total_frames = audio_file.getnframes()
        if total_frames == 0:
            raise RuntimeError("The input video contains no audio samples.")

        duration = total_frames / SAMPLE_RATE
        chunk_frames = max(1, round(chunk_seconds * SAMPLE_RATE))
        overlap_frames = min(round(OVERLAP_SECONDS * SAMPLE_RATE), chunk_frames // 4)
        step_frames = max(1, chunk_frames - overlap_frames)
        starts = [0]
        while starts[-1] + chunk_frames < total_frames:
            starts.append(starts[-1] + step_frames)
        transcript = ""
        subtitle_segments: list[tuple[float, float, str]] = []

        chunks_to_process = (
            starts
            if progress_callback is not None
            else tqdm(starts, desc="Transcribing", unit="chunk")
        )
        for index, start_frame in enumerate(chunks_to_process):
            window_frames = min(chunk_frames, total_frames - start_frame)
            samples = _read_audio_window(audio_file, start_frame, window_frames)
            window_start = start_frame / SAMPLE_RATE
            window_end = (start_frame + window_frames) / SAMPLE_RATE
            previous_start = starts[index - 1] if index > 0 else 0
            previous_end = (
                min(previous_start + chunk_frames, total_frames) / SAMPLE_RATE
            )
            ownership_start = (
                0.0 if index == 0 else (previous_end + window_start) / 2
            )
            ownership_end = (
                duration
                if index == len(starts) - 1
                else (window_end + starts[index + 1] / SAMPLE_RATE) / 2
            )

            output = transcriber(
                {"raw": samples, "sampling_rate": SAMPLE_RATE},
                return_timestamps=True,
                generate_kwargs={"task": "transcribe"},
            )
            text = _text_from_output(output)
            new_text = _append_without_overlap(transcript, text)
            if new_text:
                transcript = f"{transcript} {new_text}".strip()

            chunks = output.get("chunks")
            segment_count_before = len(subtitle_segments)
            if chunks:
                for segment in chunks:
                    segment_text = " ".join(str(segment.get("text", "")).split())
                    timestamp = segment.get("timestamp")
                    if not segment_text or not timestamp or timestamp[0] is None:
                        continue
                    local_start = max(0.0, float(timestamp[0]))
                    local_end = (
                        float(timestamp[1])
                        if len(timestamp) > 1 and timestamp[1] is not None
                        else window_frames / SAMPLE_RATE
                    )
                    global_start = window_start + local_start
                    global_end = min(window_start + local_end, duration)
                    midpoint = (global_start + global_end) / 2
                    if (
                        global_end > global_start
                        and ownership_start <= midpoint <= ownership_end
                    ):
                        _append_subtitle_segment(
                            subtitle_segments, global_start, global_end, segment_text
                        )
            if (
                len(subtitle_segments) == segment_count_before
                and new_text
                and ownership_end > ownership_start
            ):
                _append_subtitle_segment(
                    subtitle_segments, ownership_start, ownership_end, new_text
                )
            if progress_callback is not None:
                progress_callback(index + 1, len(starts))

    return transcript, subtitle_segments


def write_srt(path: Path, segments: list[tuple[float, float, str]]) -> None:
    """Write timestamped subtitle segments in SRT format."""
    with path.open("w", encoding="utf-8", newline="\n") as output_file:
        ordered_segments = sorted(segments, key=lambda segment: segment[0])
        for number, (start, end, text) in enumerate(ordered_segments, start=1):
            output_file.write(
                f"{number}\n{format_timestamp(start)} --> "
                f"{format_timestamp(max(start, end))}\n{text}\n\n"
            )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Transcribe a video containing Luganda and/or English speech."
    )
    parser.add_argument("video_path", type=Path, help="input video file")
    parser.add_argument(
        "--output-dir", type=Path, default=Path("./output"), help="output directory"
    )
    parser.add_argument(
        "--format", choices=("txt", "srt", "both"), default="both", dest="output_format"
    )
    parser.add_argument(
        "--chunk-seconds",
        type=positive_float,
        default=DEFAULT_CHUNK_SECONDS,
        help=f"audio window size in seconds (default: {DEFAULT_CHUNK_SECONDS:g})",
    )
    parser.add_argument(
        "--model",
        default=DEFAULT_MODEL,
        help=f"Hugging Face model ID (default: {DEFAULT_MODEL})",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    video_path = args.video_path.expanduser()
    if not video_path.is_file():
        parser.error(f"video file does not exist: {video_path}")

    output_dir = args.output_dir.expanduser()
    base_name = video_path.stem
    txt_path = output_dir / f"{base_name}.txt"
    srt_path = output_dir / f"{base_name}.srt"

    try:
        output_dir.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(prefix="video-transcription-") as temp_dir:
            audio_path = Path(temp_dir) / "audio.wav"
            extract_audio(video_path, audio_path)
            transcriber = load_transcriber(args.model)
            transcript, segments = transcribe_audio(
                audio_path, transcriber, args.chunk_seconds
            )

        if args.output_format in ("txt", "both"):
            txt_path.write_text(transcript + "\n", encoding="utf-8")
            print(f"Transcript saved to: {txt_path}")
        if args.output_format in ("srt", "both"):
            write_srt(srt_path, segments)
            print(f"Subtitles saved to: {srt_path}")
    except (ImportError, OSError, RuntimeError, ValueError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
