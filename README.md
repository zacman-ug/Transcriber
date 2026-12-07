# Video transcription

Transcribe video audio into a plain-text transcript and SRT subtitles with the
public `dmusingu/WHISPER-SMALL-LUGANDA-ASR-CV-14` model, fine-tuned on Common
Voice Luganda. The model detects language automatically, which is important
for Luganda/English code-switching. Mixed-language accuracy can still vary;
the model can be changed with `--model` or in the web interface. No Hugging
Face login is required.

## Requirements

- Python 3.10 or newer
- `ffmpeg` installed and available on `PATH`
- PyTorch and the Python packages in `requirements.txt`

Install the Python dependencies:

```powershell
python -m pip install -r requirements.txt
```

## Deploy to Render

The `render.yaml` Blueprint runs this Streamlit app as a native Python web
service and installs FFmpeg. Push the project to GitHub, then create a
Blueprint on Render and select the repository. Render uses `requirements.txt`
for Python packages and automatically redeploys when you push later commits.
No Dockerfile is needed. Choose an instance with enough memory for the speech
model; at least 2 GB RAM is recommended because lower-memory instances may
run out of memory while loading it.

## Usage

### Browser interface

Start the local web app:

```powershell
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

Open the local address printed in the terminal. Upload a video or enter a
YouTube link or direct downloadable HTTP(S) video URL, choose the output format,
and click **Transcribe video**. Download buttons appear when transcription
finishes. The app is bound to this computer (`127.0.0.1`) and accepts media up
to 2 GB. Use links only for videos you have permission to access and transcribe.

### Command line

```powershell
python transcribe.py "path\to\video.mp4"
```

By default, both `video_name.txt` and `video_name.srt` are written to `.\output`.
Choose one output format, a different output directory, chunk size, or model:

```powershell
python transcribe.py "path\to\video.mkv" --format srt --output-dir ".\subtitles" --chunk-seconds 30 --model "dmusingu/WHISPER-SMALL-LUGANDA-ASR-CV-14"
```

Audio is extracted to a temporary 16 kHz mono WAV file and removed after
transcription. The default 30-second audio windows match Whisper's native
window size and reduce repeated model calls; the final window is not processed
again when an earlier window already covers it. PyTorch's scaled-dot-product
attention is enabled for inference. CUDA is used automatically when available;
otherwise inference runs on CPU. The first run downloads the selected model
from Hugging Face and requires an internet connection.
