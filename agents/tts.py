"""
agents/tts.py
TTS Agent — generates voiceover using ElevenLabs free tier.
Also generates word-level timestamps via Whisper (local, free) for captions.
ElevenLabs free: 10,000 chars/month (~33 full reels).
"""

from __future__ import annotations

import json
import logging
import subprocess
import tempfile
from pathlib import Path

import httpx
from tenacity import retry, stop_after_attempt, wait_exponential

from config.settings import get_settings
from db.supabase_client import upload_bytes
from graph.state import PipelineState

logger = logging.getLogger(__name__)
settings = get_settings()

ELEVENLABS_BASE = "https://api.elevenlabs.io/v1"
MAX_CHARS = 9_800  # stay safely under 10K monthly limit per job

def _build_script(state: PipelineState) -> str:
    """Concatenate all scene VO lines into a single narration script.""" 
    lines = []
    for scene in state.scenes:
        if scene.script and scene.script.vo_line:
            lines.append(scene.script.vo_line.strip())
    return " ".join(lines)

def _count_chars(text: str) -> int:
    return len(text)

@retry(stop=stop_after_attempt(3), wait=wait_exponential(min=3,max=20), reraise=True)

async def _call_elevenlabs(voice_id: str, text: str)-> bytes:
    """Generate audio via ElevenLabs TTS API. Returns MP3 bytes."""
    #Map friendly voice names to ElevenLabs voice IDs
    voice_id_map ={
        "Rachel":  "21m00Tcm4TlvDq8ikWAM",
        "Adam":    "pNInz6obpgDQGcFmaJgB",
        "Josh":    "TxGEqnHWrfWFTfGW9XjX",
        "Arnold":  "VR6AewLTigWG4xSOukaG",
        "Sam":     "yoZ06aMxZJJ28mfd3POQ",
        "Elli":    "MF3mGyEYCl7XYWbV9V6O",
    }
    resolved_voice = voice_id_map.get(voice_id,voice_id)
    
    async with httpx.AsyncClient(timeout=60) as client :
        resp = await client.post(
            f"{ELEVENLABS_BASE}/text-to-speech/{resolved_voice}",
            headers ={
                "xi-api-key": settings.elevenlabs_api_key,
                "Content-Type": "application/json",
            },
            json={
                "text": text,
                "model_id": "eleven_turbo_v2",
                "voice_settings": {
                    "stability": 0.5,
                    "similarity_boost": 0.75,
                    "style" : 0.3,
                    "use_speaker_boost": True,
                },
            },
        )
        resp.raise_for_status()
        return resp.content


async def _generate_timestamps(audio_bytes: bytes) -> list[dict]:
    """
    Run whisper.cpp (or openai-whisper) locally to get word-level timestamps.
    Returns list of {word, start, end} dicts for caption burning.
    """
    try:
        with tempfile.TemporaryDirectory() as tmpdir:
            audio_path = Path(tmpdir) / "voice.mp3"
            audio_path.write_bytes(audio_bytes)
            
            #Try whisper CLI (whisper.cpp or openai-whisper)
            result = subprocess.run(
                [
                    "whisper",
                    str(audio_path),
                    "--model", "base",
                    "--output_format", "json",
                    "--word_timestamps", "True",
                    "--output_dir", tmpdir,
                ],
                capture_output=True,
                text=True,
                timeout=120
            )
            if result.returncode == 0:
                json_path = Path(tmpdir) / "voice.json"
                if json_path.exists():
                    data = json.loads(json_path.read_text())
                    words = []
                    for segment in data.get("segments", []):
                        for word_info in segment.get("words", []):
                            words.append({
                                "word": word_info["word"].strip(),
                                "start": word_info["start"],
                                "end": word_info["end"],
                            })
                    return words
    except (FileNotFoundError,subprocess.TimeoutExpired ) as e:
        logger.warning("Whisper not available for timestamps: %s", e)
    # Fallback: synthetic timestamps based on character count
    # Estimate 150 words per minute speaking rate
    return []

async def run(state: PipelineState)->PipelineState:
    """
    TTS Agent node.
    Reads:  state.scenes (with .script.vo_line), state.voice_id
    Writes: state.voiceover_url, state.voiceover_storage_path, state.status
    """
    logger.info("TTS Agent started for job %s",state.job_id)
    
    script_text = _build_script(state)
    char_count = _count_chars(script_text)
    logger.info("TTS script: %d chars for job %s",char_count,state.job_id)
    
    if char_count>MAX_CHARS:
        logger.warning("Script exceeds %d chars (%d) - truncating",MAX_CHARS,char_count)
        script_text = script_text[:MAX_CHARS]
    if not script_text.strip():
        raise ValueError("TTS script is empty - check scene VO lines")
    
    audio_bytes = await _call_elevenlabs(state.voice_id,script_text)
    
    #Generate timestamps for captions
    timestamps = await _generate_timestamps(audio_bytes)
    
    #upload audio to Supabase Storage
    vo_storage_path = f"{state.voice_id}/audio/voiceover.mp3"
    vo_url = await upload_bytes(audio_bytes,vo_storage_path,content_type="audio/mpeg")
    
    #Persist timestamps as JSON alongside audio
    if timestamps:
        ts_bytes = json.dumps(timestamps).encode()
        ts_path = f"{state.job_id}/audio/timestamps.json"
        await upload_bytes(ts_bytes,ts_path,content_type = "application/json")
    logger.info("TTS done: %d chars, %d timestamp entries",char_count,len(timestamps))
    
    return state.model_copy(
        update={
            "voiceover_url": vo_url,
            "voiceover_storage_path": vo_storage_path,
            "status": "tts_done",
            "metadata": {**state.metadata, "tts_char_count": char_count, "timestamps": timestamps},
        }
    )
    