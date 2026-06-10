"""
agents/story_agent.py
Story Agent — analyses and rewrites the raw story for 60s viral reel format.
Uses Kimi K2.6 (Agentic) to rewrite the story, and a custom prompt to ensure the output is in the desired format.
"""

from __future__ import annotations
import json
import logging

import yaml
from pathlib import Path
from tenacity import retry, stop_after_attempt, wait_exponential

from config.llm_router import llm_json
from app.models.schemas import StoryOutput
from graph.state import PipelineState

logger = logging.getLogger(__name__)

_PROMPT_PATH = Path(__file__).parent.parent / "config" / "prompts" / "story_v1.yaml"

def _load_system_prompt() -> str:
    with open(_PROMPT_PATH) as f:
        data = yaml.safe_load(f)
    return data["system"]

@retry(
    stop = stop_after_attempt(3),
    wait = wait_exponential(multiplier=2, min=4, max=30),
    reraise=True,
)
async def _call_llm(story_raw: str) -> dict:
    system_prompt = _load_system_prompt()
    messages = [
        {"role": "system", "content": system_prompt},
        {
            "role" : "user",
            "content": (
                f"Here is the raw story. Rewrite it for a 60-second viral reel:\n\n"
                f"--\n{story_raw}\n--\n\n"
                "Return ONLY valid JSON as specified."
            )
        }
    ]
    raw = await llm_json(model="agentic",messages=messages,max_tokens=2048)
    return json.loads(raw)

async def run(state: PipelineState)-> PipelineState:
    """
    Story Agent node.
    Reads: state.story_raw
    Writes: state.story_output (StoryOutput), state.status
    """
    logger.info("Story Agent started for job %s (story id: %s)", state.job_id, state.story_id)
    if not state.story_raw:
        raise ValueError("story_raw is empty — cannot proceed")
    data = await _call_llm(state.story_raw)
    story_output = StoryOutput(**data)
    logger.info(
        "Story Agent done: virality=%.1f hook='%s'",
        story_output.overall_virality,
        story_output.hook_line[:60],
    )
    
    return state.model_copy(
        update={
            "story_output": story_output,
            "status": "story_agent_done",
        }
    )