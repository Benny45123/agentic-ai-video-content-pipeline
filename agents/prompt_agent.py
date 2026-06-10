"""
agents/prompt_agent.py
Prompt Agent — converts scene descriptions into image-gen and video-gen prompts.
Uses Groq Llama-3.3-70B (fast lane) json  — structured, deterministic, short output.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path

import yaml
from tenacity import retry, stop_after_attempt, wait_exponential

from app.models.schemas import PromptsOutput,SceneAsset
from config.llm_router import llm_json
from graph.state import PipelineState

logger = logging.getLogger(__name__)
_PROMPT_PATH = Path(__file__).parent.parent / "config" / "prompts" / "prompt_v1.yaml"

def _load_system_prompt() -> str:
    with open(_PROMPT_PATH) as f:
        data = yaml.safe_load(f)
    return data["system"]


def _build_scenes_payload(state:PipelineState)->list[dict]:
    """Serialise scenes for the LLM request."""
    result =[]
    for scene in state.scenes:
        if scene.script:
            result.append({
                "id": scene.scene_id,
                "vo_line": scene.script.vo_line,
                "visual": scene.script.visual,
                "emotion": scene.script.emotion,
                "camera": scene.script.camera,
            })
    return result


@retry(
    stop = stop_after_attempt(3),
    wait= wait_exponential(multiplier=1,min=2, max=15),
    reraise=True,
)

async def _call_llm(
    system_prompt: str,
    scenes_payload: list[dict],
    style_descriptor: str,
    character_descriptor: str,
) -> dict:
    messages = [
        {"role": "system", "content": system_prompt},
        {
            "role": "user",
            "content": (
                f"Style anchor: {style_descriptor}\n"
                f"Character: {character_descriptor}\n\n"
                f"Scenes to prompt:\n{json.dumps(scenes_payload, indent=2)}\n\n"
                "Return ONLY valid JSON with prompts for every scene."
            ),
        },
    ]
    raw = await llm_json(model="json", messages=messages, max_tokens=4096)
    return json.loads(raw)


async def run(state: PipelineState) -> PipelineState:
    """
    Prompt Agent node.
    Reads:  state.scenes (with .script), state.script_output
    Writes: state.scenes (with .prompts added), state.status
    """
    logger.info("Prompt Agent started for job %s", state.job_id)
    
    if not state.script_output:
        raise ValueError("script_output is empty — cannot proceed script agent must run first")
    
    system_prompt = _load_system_prompt()
    scenes_payload = _build_scenes_payload(state)
    
    data = await _call_llm(
        system_prompt=system_prompt,
        scenes_payload=scenes_payload,
        style_descriptor=state.script_output.style_descriptor,
        character_descriptor=state.script_output.character_descriptor,
    )
    
    prompts_output = PromptsOutput(**data)
    
    # Merge prompts back into state.scenes
    prompts_by_id = {p.scene_id: p for p in prompts_output.scenes}
    updated_scenes = []
    for scene in state.scenes:
        if scene.scene_id in prompts_by_id:
            updated_scenes.append(
                scene.model_copy(update={"prompts": prompts_by_id[scene.scene_id]})
            )
        else:
            logger.warning("No prompt generated for scene %d", scene.scene_id)
            updated_scenes.append(scene)

    logger.info("Prompt Agent done: %d scene prompts generated", len(prompts_output.scenes))

    return state.model_copy(update={
        "scenes": updated_scenes,
        "status": "prompts_done",
    })
