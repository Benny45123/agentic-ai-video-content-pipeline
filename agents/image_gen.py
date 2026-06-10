"""
agents/image_gen.py
Image Generation Agent — generates scene illustrations in parallel.
Primary: Replicate SDXL with IP-Adapter for face consistency.
Fallback: Ideogram free tier.
"""

from __future__ import annotations

import asyncio
import base64
import logging
from pathlib import Path
from typing import Optional

import httpx
from tenacity import retry,stop_after_attempt,wait_exponential
from app.models.schemas import SceneAsset
from config.settings import get_settings
from db.supabase_client import upload_bytes
from graph.state import PipelineState

logger =logging.getLogger(__name__)
settings = get_settings()

# ────────────────────────────────────────────────────────────
# Character reference — download + cache base64
# ────────────────────────────────────────────────────────────

async def _fetch_character_ref_b64(url: str) ->str:
    """Download character reference image and return base64 string."""
    async with httpx.AsyncClient(timeout=30) as client:
        resp = await client.get(url,follow_redirects=True)
        resp.raise_for_status()
        return base64.b64encode(resp.content).decode()


# ────────────────────────────────────────────────────────────
# Replicate SDXL (primary)
# ────────────────────────────────────────────────────────────

@retry(stop=stop_after_attempt(3),wait= wait_exponential(min=5,max=40), reraise=True)

async def _generate_via_replicate(
    prompt: str,
    negative_prompt: str,
    character_ref_b64:str,
) ->bytes:
    """Call Replicate SDXL API and return raw image bytes"""
    import replicate
    
    output = await replicate.async_run(
        "stability-ai/stable-diffusion-xl-base-1.0:latest",
        input={
            "prompt":prompt,
            "negative_prompt": negative_prompt,
            "width": 1080,
            "height": 1920,
            "num_inference_steps": 30,
            "guidance_scale":7.5,
            "scheduler": "DDIM",
            #IP Adapter for face consistency
            "ip_adapter_image": f"data:image/jpeg;base64,{character_ref_b64}",
            "ip_adapter_scale": 0.6,
        },
    )
    # output is a list of FileOutput objects
    url = str(output[0]) if isinstance(output,list) else str(output)
    async with httpx.AsyncClient(timeout=60) as client:
        resp = await client.get(url)
        resp.raise_for_status()
        return resp.content



# ────────────────────────────────────────────────────────────
# Ideogram (fallback)
# ────────────────────────────────────────────────────────────

@retry(stop=stop_after_attempt(2), wait=wait_exponential(min=3, max=20), reraise=True)
async def _generate_via_ideogram(prompt: str, negative_prompt: str) -> bytes:
    """Call Ideogram free API."""
    async with httpx.AsyncClient(timeout=60) as client:
        resp = await client.post(
            "https://api.ideogram.ai/generate",
            headers={
                "Api-Key": settings.replicate_api_token,  # use as placeholder
                "Content-Type": "application/json",
            },
            json={
                "image_request": {
                    "prompt": prompt,
                    "negative_prompt": negative_prompt,
                    "aspect_ratio": "ASPECT_9_16",
                    "model": "V_2",
                    "magic_prompt_option": "OFF",
                }
            },
        )
        resp.raise_for_status()
        data = resp.json()
        image_url = data["data"][0]["url"]
        img_resp = await client.get(image_url)
        img_resp.raise_for_status()
        return img_resp.content

# ────────────────────────────────────────────────────────────
# Per-scene image generation
# ────────────────────────────────────────────────────────────

async def _generate_scene_image(
    scene: SceneAsset,
    character_ref_b64: str,
    job_id: str,
) -> SceneAsset:
    """
    Generate image for one scene. Try Replicate first, fallback to Ideogram.
    Returns updated SceneAsset with image_url populated.
    """
    
    if not scene.prompts:
        raise ValueError(f"Scene {scene.scene_id} has no prompts")
    prompt = scene.prompts.image_prompt
    neg_prompt = scene.prompts.image_negative_prompt
    # Try primary provider
    try:
        image_bytes = await _generate_via_replicate(prompt,negative_prompt=neg_prompt,character_ref_b64=character_ref_b64)
        provider = "replicate"
        logger.info("Scene %d image: replicate ✓",scene.scene_id)
    except Exception as e:
        logger.warning("Replicate failed for scene %d: %s — trying Ideogram", scene.scene_id, e)
        try:
            image_bytes = await _generate_via_ideogram(prompt,negative_prompt=neg_prompt)
            provider = "ideogram"
            logger.info("Scene %d image :ideogram fallback ✓",scene.scene_id)
        except Exception as e2:
            logger.error("Both image providers failed for scene %d: %s", scene.scene_id, e2)
            raise
    #Upload to Supabase Storage
    storage_path = f"{job_id}/images/scene_{scene.scene_id:02d}.jpg"
    public_url = await upload_bytes(
        image_bytes,
        storage_path,
        content_type = "image/jpeg",
    )
    
    return scene.model_copy(
        update={
            "image_url": public_url,
            "image_storage_path": storage_path,
            "retry_image_count": scene.retry_image_count,
        }
    )

# ────────────────────────────────────────────────────────────
# Parallel runner
# ────────────────────────────────────────────────────────────

async def run_parallel(state: PipelineState) -> PipelineState:
    """
    Image Gen node — fan-out all scenes concurrently.
    Reads:  state.scenes (with .prompts), state.character_ref_url/b64
    Writes: state.scenes (with .image_url), state.status
    """
    logger.info("Image Gen started for job %s (%d scenes)",state.job_id,len(state.scenes))
    
    #Ensure we have character ref in base64
    char_b64 = state.character_ref_b64
    if not char_b64:
        char_b64 = await _fetch_character_ref_b64(state.character_ref_url)

    # Only regenerate scenes that don't have images yet (supports partial retry)
    scenes_to_generate = [s for s in state.scenes if s.image_url is None]
    scenes_aldready_done = [s for s in state.scenes if s.image_url is not None]
    
    if not scenes_to_generate:
        logger.info("All scenes already have images, skipping image gen")
        return state.model_copy(update={"status": "images_done"})
    
    # Concurrent generation with semaphore to avoid API hammering
    sem = asyncio.Semaphore(3)  # max 3 concurrent image gen calls
    async def _bounded(scene: SceneAsset)->SceneAsset:
        async with sem:
            return await _generate_scene_image(scene,char_b64,state.job_id)
    
    results = await asyncio.gather(
        *[_bounded(s) for s in scenes_to_generate],
        return_exceptions=True,
    )
    
    # Process results — raise if any non-retried scene failed
    updated_scenes_map = {s.scene_id: s for s in scenes_aldready_done}
    errors = []
    for original, result in zip(scenes_to_generate,results):
        if isinstance(result,Exception):
            logger.error(f"Scene %d image failed for {len(errors)} scenes: {errors}")
            errors.append(f"scene_{original.scene_id}: {result}")
            updated_scenes_map[original.scene_id] = original #keep original
        else:
            updated_scenes_map[result.scene_id] = result
    if errors:
        raise RuntimeError(f"Image generation failed for {len(errors)} scenes: {errors}")
    
    #Restore Original Order
    updated_scenes = [updated_scenes_map[i] for i in sorted(updated_scenes_map.keys())]
    
    logger.info("Image Gen done: %d/%d scenes generated", len(scenes_to_generate), len(state.scenes))

    return state.model_copy(update={
        "character_ref_b64": char_b64,  # cache for video gen
        "scenes": updated_scenes,
        "status": "images_done",
    })
