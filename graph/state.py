"""
graph/state.py
Typed LangGraph pipeline state — single source of truth flowing
through every graph node.
"""

from __future__ import annotations

from datetime import datetime
from typing import Annotated, Any, Dict, List, Optional
from uuid import UUID
from langgraph.graph.message import add_messages
from pydantic import BaseModel
from app.models.schemas import (
    QADecision,
    QAResult,
    SceneAsset,
    ScriptOutput,
    StoryOutput,
)

class PipelineState(BaseModel):
    """
    Immutable-style state that flows through every LangGraph node.
    Nodes return a partial dict; LangGraph merges it into a new state.
 
    Convention: nodes only write keys they own — never read-modify-write
    keys owned by other nodes.
    """
     # ── Identity ──────────────────────────────────────────
    job_id:str
    story_id:str
    story_raw: str                          # original story text
    character_ref_url: str                  # URL to face reference image
    character_ref_b64: Optional[str] = None # base64 after download
    style_preset: str = "cinematic"
    voice_id: str = "Rachel"
    target_duration_s: int = 62
    scene_count: int = 7
    quality_threshold: float = 0.72
 
    # ── Stage outputs ─────────────────────────────────────
    story_output: Optional[StoryOutput] = None       # Story Agent
    script_output: Optional[ScriptOutput] = None     # Script Agent
    scenes: List[SceneAsset] = []                    # grows per scene
    voiceover_url: Optional[str] = None              # TTS Agent
    voiceover_storage_path: Optional[str] = None
    music_url: Optional[str] = None
    music_storage_path: Optional[str] = None
    final_video_url: Optional[str] = None            # Assembly Worker
    final_video_storage_path: Optional[str] = None
    drive_url: Optional[str] = None                  # Delivery Node
    qa_result: Optional[QAResult] = None   # QA Agent
    # ── Control flow ──────────────────────────────────────
    status: str = "queued"
    retry_count: int = 0
    max_retries: int = 5
    error: Optional[str] = None
 
    # ── Timing ────────────────────────────────────────────
    started_at: Optional[str] = None
    completed_at: Optional[str] = None
 
    # ── LLM message log (managed by LangGraph) ────────────
    messages: Annotated[list, add_messages] = []
 
    # ── Misc metadata ────────────────────────────────────
    prompt_version: str = "v1"
    metadata: Dict[str, Any] = {}

    class Config:
        arbitary_types_allowed = True
    def get_scene(self, scene_id: int) -> Optional[SceneAsset]:
        for s in self.scenes:
            if s.scene_id == scene_id:
                return s
        return None
    def update_scene(self, updated: SceneAsset) -> "PipelineState":
        """Return new state with the given scene updated."""
        new_scenes = [
            updated if s.scene_id == updated.scene_id else s
            for s in self.scenes
        ]
        return self.model_copy(update={"scenes": new_scenes})
    @property
    def images_complete(self)->bool:
        return all(s.image_url is not None for s in self.scenes)
    @property
    def videos_complete(self)->bool:
        return all(s.video_url is not None for s in self.scenes)
    @property
    def total_video_duration(self) -> float:
        return sum(s.video_duration_s or 0.0 for s in self.scenes)
    @property
    def can_retry(self) -> bool:
        return self.retry_count < self.max_retries

 