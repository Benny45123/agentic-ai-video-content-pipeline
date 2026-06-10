"""
agents/script_agent.py
Script Agent — breaks the rewritten story into N structured scenes.
Uses Kimi K2.6 (agentic) for rich scene breakdown.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path

import yaml
from tenacity import retry, stop_after_attempt, wait_exponential

from app.models.schemas import ScriptOutput,SceneAsset
from config.llm_router import llm_json
from graph.state import PipelineState

logger = logging.getLogger(__name__)

_PROMPT_PATH = Path(__file__).parent.parent / "config" / "prompts" / "script_v1.yaml"

def _load_system_prompt(scene_count: int , target_duration_s: int) -> str:
    with open(_PROMPT_PATH) as f:
        data = yaml.safe_load(f)
    return data["system"].format(
        scene_count = scene_count,
        target_duration_s = target_duration_s,
    )
    
@retry(
    stop= stop_after_attempt(3),
    wait= wait_exponential(multiplier=2, min=4, max=30),
    reraise=True,
)
async def _call_llm(
    rewritten_story:str,
    hook_line:str,
    payoff_line:str,
    tone:str,
    scene_count:int,
    target_duration_s:int,
) -> dict:
    system_prompt = _load_system_prompt(scene_count, target_duration_s)
    messages = [
            {"role": "system", "content": system_prompt},
            {
                "role": "user",
                "content": (
                    f"Story:\n{rewritten_story}\n\n"
                    f"Hook line: {hook_line}\n"
                    f"Payoff line: {payoff_line}\n"
                    f"Tone: {tone}\n\n"
                    f"Break this into exactly {scene_count} scenes for a "
                    f"{target_duration_s}-second reel. Return ONLY valid JSON."
                ),
            },
        ]
    raw = await llm_json(model="agentic", messages=messages, max_tokens=4096)
    return json.loads(raw)

async def run(state: PipelineState) -> PipelineState:
    """
    Script Agent node.
    Reads:  state.story_output
    Writes: state.script_output, state.scenes (initialised), state.status
    """
    logger.info("Script Agent started for job %s", state.job_id)
    
    if not state.story_output:
        raise ValueError("story_output is empty — cannot proceed story agent must run first")
    
    data = await _call_llm(
        rewritten_story=state.story_output.rewritten,
        hook_line=state.story_output.hook_line,
        payoff_line=state.story_output.payoff_line,
        tone=state.story_output.tone,
        scene_count=state.scene_count,
        target_duration_s=state.target_duration_s,
    )
    script_output = ScriptOutput(**data)
    # Initialise scene asset slots (prompts + assets filled in later)
    scenes = [
        SceneAsset(scene_id=scene.id,script=scene)
        for scene in script_output.scenes
    ]
    logger.info(
        "Script Agent done: %d scenes, total target=%ds, style='%s'",
        len(scenes),
        script_output.total_target_duration_s,
        script_output.style_descriptor,
    )
    
    return state.model_copy(
        update={
            "script_output": script_output,
            "scenes": scenes,
            "status": "script_agent_done",
        }
    )