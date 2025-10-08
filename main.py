import os
import tempfile

import whisper
import yt_dlp
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, HttpUrl

app = FastAPI()


class TranscriptionRequest(BaseModel):
    youtube_url: HttpUrl
    model_size: str = "base"  # tiny, base, small, medium, large


def download_audio_from_youtube(url: str, output_path: str) -> str:
    ydl_opts = {
        'format': 'bestaudio/best',
        'postprocessors': [{
            'key': 'FFmpegExtractAudio',
            'preferredcodec': 'mp3',
            'preferredquality': '192',
        }],
        'outtmpl': output_path,
        'quiet': True,
        'no_warnings': True,
    }

    try:
        with yt_dlp.YoutubeDL(ydl_opts) as ydl:
            ydl.download([url])
        return f"{output_path}.mp3"
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Erro ao baixar o vídeo: {str(e)}")

@app.post("/transcribe")
async def transcribe_youtube_video(request: TranscriptionRequest):
    temp_dir = None
    audio_file = None

    try:
        temp_dir = tempfile.mkdtemp()
        output_path = os.path.join(temp_dir, "audio")

        audio_file = download_audio_from_youtube(str(request.youtube_url), output_path)

        model = whisper.load_model(request.model_size)

        result = model.transcribe(audio_file)

        return {
            "success": True,
            "transcription": result["text"],
            "language": result["language"],
            "segments": result["segments"],
            "model_used": request.model_size
        }

    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Erro ao processar a transcrição: {str(e)}")

    finally:
        if audio_file and os.path.exists(audio_file):
            os.remove(audio_file)
        if temp_dir and os.path.exists(temp_dir):
            os.rmdir(temp_dir)
