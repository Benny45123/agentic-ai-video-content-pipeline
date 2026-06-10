"""
agents/video_gen.py
Video Generation Agent — animates each scene still into a short clip.
Primary:  Google Flow (Omni Flash, 9:16 native, generous free tier)
Fallback: Seedance free tier
Each clip is 8-10s; 7 scenes = ~60s total reel.
"""

from __future__ import annotations

import asyncio
import logging
from typing import Optional

import httpx
from tenacity import retry,retry_if_exception,stop_after_attempt,wait_exponential

from app.models.schemas import SceneAsset
from config.settings import get_settings
from db.supabase_client import upload_bytes
from graph.state import PipelineState

logger = logging.getLogger(__name__)
settings = get_settings()

# ────────────────────────────────────────────────────────────
# Google Flow client
# ────────────────────────────────────────────────────────────

GOOGLE_FLOW_BASE = "https://labs.google/fx/api/v1"

async def _submit_google_flow_job(
    image_url: str,
    motion_prompt: str,
    duration_s: int,
)-> str:
    """Submit a video generation job to Google Flow. Returns job ID."""
    async with httpx.AsyncClient(timeout=30) as client:
        resp = await client.post(
            f"{GOOGLE_FLOW_BASE}/video/generate",
            headers={
                "Authorization": f"Bearer {settings.google_flow_api_key}",
                "Content-Type": "application/json",
            },
            json={
                "image_url": image_url,
                "prompt":motion_prompt,
                "duration_seconds":duration_s,
                "aspect_ratio":"9:16",
                "model":"omni-flash",
            },
        )
        resp = resp.raise_for_status()
        return resp.json()["job_id"]