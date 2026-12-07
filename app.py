#!/usr/bin/env python3
"""Local web interface for video transcription."""

from __future__ import annotations

import ipaddress
import re
import socket
import tempfile
from pathlib import Path
from typing import Callable
from urllib.parse import urljoin, urlsplit

import requests
import streamlit as st

import transcribe


MAX_VIDEO_BYTES = 2 * 1024 * 1024 * 1024
REDIRECT_CODES = {301, 302, 303, 307, 308}
VIDEO_SUFFIXES = {".mp4", ".mkv", ".mov", ".avi", ".webm", ".m4v", ".mpeg", ".mpg"}
YOUTUBE_HOSTS = {
    "youtube.com",
    "www.youtube.com",
    "m.youtube.com",
    "music.youtube.com",
    "youtu.be",
}


def is_youtube_url(url: str) -> bool:
    parsed = urlsplit(url)
    return parsed.scheme in {"http", "https"} and (
        (parsed.hostname or "").lower().rstrip(".") in YOUTUBE_HOSTS
    )


def safe_filename_stem(value: str) -> str:
    stem = re.sub(r'[<>:"/\\|?*\x00-\x1f]', "_", value).strip(" .")
    return stem[:120] or "video"


def validate_public_url(url: str) -> None:
    """Reject malformed URLs and hosts that resolve to non-public IP addresses."""
    parsed = urlsplit(url)
    if parsed.scheme not in {"http", "https"} or not parsed.hostname:
        raise ValueError("Enter a complete HTTP or HTTPS direct video URL.")
    if parsed.username is not None or parsed.password is not None:
        raise ValueError("Video URLs must not contain embedded credentials.")
    try:
        port = parsed.port
    except ValueError as exc:
        raise ValueError("The URL contains an invalid port.") from exc

    host = parsed.hostname.rstrip(".")
    try:
        addresses = {ipaddress.ip_address(host)}
    except ValueError:
        try:
            addresses = {
                ipaddress.ip_address(result[4][0])
                for result in socket.getaddrinfo(
                    host, port or (443 if parsed.scheme == "https" else 80)
                )
            }
        except OSError as exc:
            raise ValueError(f"Could not resolve the video URL host: {host}") from exc

    if not addresses or any(not address.is_global for address in addresses):
        raise ValueError("Video URLs must resolve only to public IP addresses.")


def download_video(url: str, destination: Path) -> str:
    """Stream a direct video URL to disk, enforcing redirect and size limits."""
    current_url = url
    session = requests.Session()
    session.trust_env = False

    for redirect_count in range(6):
        validate_public_url(current_url)
        try:
            response = session.get(
                current_url,
                stream=True,
                allow_redirects=False,
                timeout=(15, 60),
                headers={"User-Agent": "VideoTranscriber/1.0"},
            )
        except requests.RequestException as exc:
            raise RuntimeError(f"Could not download the video URL: {exc}") from exc

        if response.status_code in REDIRECT_CODES:
            location = response.headers.get("Location")
            response.close()
            if not location:
                raise RuntimeError("The video URL redirected without a destination.")
            if redirect_count == 5:
                raise RuntimeError("The video URL redirected too many times.")
            current_url = urljoin(current_url, location)
            continue

        try:
            response.raise_for_status()
            content_type = response.headers.get("Content-Type", "").lower()
            if "text/html" in content_type or "application/json" in content_type:
                raise ValueError(
                    "That URL returned a web page, not a direct video file. "
                    "Use a direct downloadable video URL."
                )
            content_length = response.headers.get("Content-Length")
            if content_length and int(content_length) > MAX_VIDEO_BYTES:
                raise ValueError("The video exceeds the 2 GB download limit.")

            total_bytes = 0
            with destination.open("wb") as output_file:
                for block in response.iter_content(chunk_size=1024 * 1024):
                    if not block:
                        continue
                    total_bytes += len(block)
                    if total_bytes > MAX_VIDEO_BYTES:
                        raise ValueError("The video exceeds the 2 GB download limit.")
                    output_file.write(block)
            if total_bytes == 0:
                raise ValueError("The video URL returned an empty file.")
            return current_url
        except requests.RequestException as exc:
            raise RuntimeError(f"Could not download the video URL: {exc}") from exc
        finally:
            response.close()

    raise RuntimeError("The video URL could not be downloaded.")


def download_youtube_audio(url: str, destination_dir: Path) -> tuple[Path, str]:
    """Download a YouTube video's audio stream without requiring a watch-page URL."""
    try:
        import yt_dlp
        from yt_dlp.utils import DownloadError
    except ImportError as exc:
        raise ImportError(
            "YouTube support requires yt-dlp. Install it with "
            "`python -m pip install -r requirements.txt`."
        ) from exc

    options = {
        "format": "bestaudio/best",
        "outtmpl": str(destination_dir / "youtube.%(ext)s"),
        "max_filesize": MAX_VIDEO_BYTES,
        "noplaylist": True,
        "quiet": True,
        "no_warnings": True,
        "socket_timeout": 30,
        "retries": 3,
        "fragment_retries": 3,
    }
    try:
        with yt_dlp.YoutubeDL(options) as downloader:
            info = downloader.extract_info(url, download=True)
            if not info:
                raise RuntimeError("YouTube did not return video information.")
            downloaded_path = Path(downloader.prepare_filename(info))
            if not downloaded_path.is_file():
                candidates = [
                    path
                    for path in destination_dir.glob("youtube.*")
                    if path.is_file()
                ]
                if not candidates:
                    raise RuntimeError("yt-dlp finished without an audio file.")
                downloaded_path = candidates[0]
            if downloaded_path.stat().st_size > MAX_VIDEO_BYTES:
                downloaded_path.unlink()
                raise ValueError("The downloaded audio exceeds the 2 GB limit.")
            return downloaded_path, safe_filename_stem(str(info.get("title", "video")))
    except DownloadError as exc:
        raise RuntimeError(
            f"Could not download YouTube audio: {exc}. The video may be private, "
            "unavailable, or require access this app does not support."
        ) from exc


@st.cache_resource(show_spinner=False)
def get_transcriber(model_name: str):
    return transcribe.load_transcriber(model_name)


def filename_from_url(url: str) -> str:
    filename = Path(urlsplit(url).path).name
    return filename if filename else "video.mp4"


def transcribe_file(
    video_path: Path,
    model_name: str,
    chunk_seconds: float,
    update_progress: Callable[[int, int], None],
) -> tuple[str, bytes]:
    """Return transcript text and SRT bytes for a video file."""
    with tempfile.TemporaryDirectory(prefix="video-transcription-") as temp_dir:
        audio_path = Path(temp_dir) / "audio.wav"
        transcribe.extract_audio(video_path, audio_path)
        model = get_transcriber(model_name)
        transcript, segments = transcribe.transcribe_audio(
            audio_path,
            model,
            chunk_seconds,
            progress_callback=update_progress,
        )
        srt_path = Path(temp_dir) / "subtitles.srt"
        transcribe.write_srt(srt_path, segments)
        return transcript, srt_path.read_bytes()


def main() -> None:
    st.set_page_config(page_title="Video Transcriber", page_icon="🎙️")
    st.title("Video Transcriber")
    st.write(
        "Create a transcript and subtitles from Luganda and English speech. "
        "Upload a video or enter a YouTube link or direct video-file URL."
    )

    source_type = st.radio("Video source", ("Upload a video", "Use a video URL"))
    uploaded_file = None
    video_url = ""
    if source_type == "Upload a video":
        uploaded_file = st.file_uploader(
            "Choose a video file",
            type=sorted(suffix.lstrip(".") for suffix in VIDEO_SUFFIXES),
            help="Files up to 2 GB are accepted.",
        )
    else:
        video_url = st.text_input(
            "Video URL",
            placeholder="https://youtu.be/... or https://example.com/video.mp4",
            help="YouTube links and direct downloadable video-file links are supported.",
        ).strip()

    col1, col2 = st.columns(2)
    with col1:
        output_format = st.selectbox("Output files", ("both", "txt", "srt"))
        chunk_seconds = st.number_input(
            "Chunk length (seconds)",
            min_value=1,
            max_value=120,
            value=int(transcribe.DEFAULT_CHUNK_SECONDS),
        )
    with col2:
        model_name = st.text_input("Hugging Face model", value=transcribe.DEFAULT_MODEL)

    input_ready = uploaded_file is not None if source_type == "Upload a video" else bool(video_url)
    if st.button("Transcribe video", type="primary", disabled=not input_ready):
        st.session_state.pop("transcription_result", None)
        progress_bar = st.progress(0, text="Preparing video…")
        status = st.empty()
        try:
            with tempfile.TemporaryDirectory(prefix="video-upload-") as temp_dir:
                temp_path = Path(temp_dir)
                if uploaded_file is not None:
                    suffix = Path(uploaded_file.name).suffix.lower()
                    if suffix not in VIDEO_SUFFIXES:
                        raise ValueError("Choose a supported video file.")
                    video_path = temp_path / f"input{suffix}"
                    if uploaded_file.size > MAX_VIDEO_BYTES:
                        raise ValueError("The video exceeds the 2 GB upload limit.")
                    video_path.write_bytes(uploaded_file.getbuffer())
                    video_name = safe_filename_stem(Path(uploaded_file.name).stem)
                else:
                    validate_public_url(video_url)
                    if is_youtube_url(video_url):
                        status.info("Downloading YouTube audio…")
                        video_path, video_name = download_youtube_audio(
                            video_url, temp_path
                        )
                    else:
                        source_name = filename_from_url(video_url)
                        video_name = safe_filename_stem(Path(source_name).stem)
                        suffix = Path(source_name).suffix.lower()
                        if suffix not in VIDEO_SUFFIXES:
                            suffix = ".mp4"
                        video_path = temp_path / f"input{suffix}"
                        status.info("Downloading video…")
                        download_video(video_url, video_path)

                def update_progress(completed: int, total: int) -> None:
                    progress_bar.progress(
                        completed / total,
                        text=f"Transcribing audio: {completed}/{total} chunks",
                    )

                status.info("Extracting audio and loading the speech model…")
                transcript_text, srt_content = transcribe_file(
                    video_path,
                    model_name.strip(),
                    float(chunk_seconds),
                    update_progress,
                )

            st.session_state["transcription_result"] = {
                "name": video_name,
                "format": output_format,
                "txt": (transcript_text + "\n").encode("utf-8"),
                "srt": srt_content,
            }
            progress_bar.progress(1.0, text="Transcription complete")
            status.success("Your files are ready to download.")
        except (
            ImportError,
            OSError,
            requests.RequestException,
            RuntimeError,
            ValueError,
        ) as exc:
            progress_bar.empty()
            status.error(str(exc))

    result = st.session_state.get("transcription_result")
    if result:
        st.subheader("Download your files")
        download_columns = st.columns(2)
        if result["format"] in {"txt", "both"}:
            with download_columns[0]:
                st.download_button(
                    "Download transcript (.txt)",
                    data=result["txt"],
                    file_name=f"{result['name']}.txt",
                    mime="text/plain",
                )
        if result["format"] in {"srt", "both"}:
            with download_columns[1]:
                st.download_button(
                    "Download subtitles (.srt)",
                    data=result["srt"],
                    file_name=f"{result['name']}.srt",
                    mime="application/x-subrip",
                )


if __name__ == "__main__":
    main()
