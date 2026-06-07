"""
app/models/schemas.py
All Pydantic v2 request/response schemas used across FastAPI routes.
"""

from __future__ import annotations
from datetime import datetime
from enum import Enum
from typing import List, Optional,Any,Dict
from uuid import UUID,uuid4
from pydantic import BaseModel, Field, field_validator,HttpUrl,model_validator
# ────────────────────────────────────────────────────────────
# Enumerations
# ────────────────────────────────────────────────────────────
 
class JobStatus(str,Enum):
    QUEUED = "queued"
    RUNNING = "running"
    STORY_DONE = "story_done"
    SCRIPT_DONE = "script_done"
    PROMPTS_DONE = "prompts_done"
    IMAGES_DONE = "images_done"
    VIDEOS_DONE = "videos_done"
    TTS_DONE = "tts_done"
    QA_HOLD = "qa_hold"
    ASSEMBLING = "assembling"
    DONE = "done"
    FAILED = "failed"
    CANCELLED = "cancelled"
    
class StylePreset(str,Enum):
    CINEMATIC = "cinematic"
    REALISTIC = "realistic"
    PIXAR = "pixar"
    ANIME = "anime"
    DOCUMENTARY = "documentary"
    NOIR = "noir"

class QADecision(str,Enum):
    PASS = "pass"
    RETRY_IMAGE = "retry_image"
    RETRY_SCRIPT = "retry_script"
    HOLD = "hold"
    FAIL = "fail"
 
# ────────────────────────────────────────────────────────────
# Job Request / Response
# ────────────────────────────────────────────────────────────
 
class JobRequest(BaseModel):
    """Submitted by client to create a new video job."""
    story_id: str = Field(
        ...,
        description="Key referencing a story in the story bank (e.g. 'story_9')",
        min_length=1,
        max_length=64,
    )
    story_text: Optional[str] = Field(
        None,
        description="Raw story text. If provided, story_id is used only as label.",
        max_length=50_000,
    )
    character_ref_url: str = Field(
        ...,
        description="Google Drive URL or public URL of the character reference image.",
    )
    style_preset: StylePreset = StylePreset.CINEMATIC
    voice_id: str = Field(
        default="Rachel",
        description="ElevenLabs voice name or ID.",
    )
    target_duration_s: int = Field(
        default=62,
        ge=30,
        le=120,
        description="Target reel duration in seconds.",
    )
    scene_count: int = Field(
        default=7,
        ge=4,
        le=10,
        description="Number of scenes to generate.",
    )
    quality_threshold: float = Field(
        default=0.72,
        ge=0.0,
        le=1.0,
        description="Minimum QA score to auto-approve. Below this triggers HITL.",
    )
    notify_slack: bool = True
    priority: int = Field(
        default=5,
        ge=1,
        le=10,
        description="Job priority (10=highest). Higher priority runs first.",
    )
    metadata: Dict[str, Any] = Field(
        default_factory=dict,
        description="Arbitrary key-value metadata attached to job.",
    )
class BatchJobRequest(BaseModel):
    """Submit multiple jobs at once (e.g. from Google Sheets)."""
 
    jobs: List[JobRequest] = Field(..., min_length=1, max_length=50)
    global_style_preset: Optional[StylePreset] = None
    global_quality_threshold: Optional[float] = None
class JobResponse(BaseModel):
    """Returned immediately on job creation."""
 
    job_id: UUID
    status: JobStatus
    message: str
    estimated_duration_s: int = 180
    stream_url: str
 
 
class JobStatusResponse(BaseModel):
    """Full job status including per-scene progress."""
 
    job_id: UUID
    status: JobStatus
    story_id: str
    current_step: Optional[str] = None
    scenes_total: int = 0
    scenes_images_done: int = 0
    scenes_videos_done: int = 0
    qa_score: Optional[float] = None
    qa_decision: Optional[QADecision] = None
    output_url: Optional[str] = None
    drive_url: Optional[str] = None
    retry_count: int = 0
    error: Optional[str] = None
    created_at: datetime
    updated_at: datetime
    duration_s: Optional[float] = None  # wall-clock time from queue to done
 
 
# ────────────────────────────────────────────────────────────
# Scene Assets
# ────────────────────────────────────────────────────────────
 
class SceneScript(BaseModel):
    """One scene from the Script Agent."""
 
    id: int
    vo_line: str = Field(..., max_length=120)
    visual: str = Field(..., max_length=500)
    emotion: str
    camera: str
    duration_target_s: int = Field(ge=4, le=15)
    on_screen_text: Optional[str] = Field(None, max_length=50)
 
 
class ScenePrompts(BaseModel):
    """Generated prompts for one scene."""
 
    scene_id: int
    image_prompt: str
    image_negative_prompt: str
    video_motion_prompt: str
 
 
class SceneAsset(BaseModel):
    """Full asset record for one scene — grows as pipeline progresses."""
 
    scene_id: int
    script: Optional[SceneScript] = None
    prompts: Optional[ScenePrompts] = None
    image_url: Optional[str] = None
    image_storage_path: Optional[str] = None
    video_url: Optional[str] = None
    video_storage_path: Optional[str] = None
    video_duration_s: Optional[float] = None
    qa_score: Optional[float] = None
    retry_image_count: int = 0
    retry_video_count: int = 0
 
 
# ────────────────────────────────────────────────────────────
# Script output (full script agent response)
# ────────────────────────────────────────────────────────────
 
class ScriptOutput(BaseModel):
    """Full structured output from Script Agent."""
 
    scenes: List[SceneScript]
    total_target_duration_s: int
    style_descriptor: str
    character_descriptor: str
 
    @field_validator("scenes")
    @classmethod
    def validate_scene_ids(cls, scenes: List[SceneScript]) -> List[SceneScript]:
        ids = [s.id for s in scenes]
        if ids != list(range(1, len(ids) + 1)):
            raise ValueError(f"Scene IDs must be sequential from 1. Got: {ids}")
        return scenes
 
 
class StoryOutput(BaseModel):
    """Full structured output from Story Agent."""
 
    rewritten: str
    hook_line: str = Field(..., max_length=200)
    payoff_line: str = Field(..., max_length=300)
    virality_score: Dict[str, float]
    tone: str
    target_emotion: str
 
    @property
    def overall_virality(self) -> float:
        return float(self.virality_score.get("overall", 0.0))
 
 
class PromptsOutput(BaseModel):
    """Full structured output from Prompt Agent."""
 
    scenes: List[ScenePrompts]
 
 
# ────────────────────────────────────────────────────────────
# QA
# ────────────────────────────────────────────────────────────
 
class QAResult(BaseModel):
    """Output of QA Agent scoring."""
 
    overall_score: float = Field(ge=0.0, le=1.0)
    duration_score: float = Field(ge=0.0, le=1.0)
    completeness_score: float = Field(ge=0.0, le=1.0)
    consistency_score: float = Field(ge=0.0, le=1.0)
    audio_score: float = Field(ge=0.0, le=1.0)
    decision: QADecision
    failure_reasons: List[str] = Field(default_factory=list)
    scenes_flagged: List[int] = Field(default_factory=list)
 
 
# ────────────────────────────────────────────────────────────
# HITL webhook
# ────────────────────────────────────────────────────────────
 
class HITLApproval(BaseModel):
    """Payload for human-in-the-loop approve/reject endpoint."""
 
    job_id: UUID
    action: str = Field(..., pattern="^(approve|reject)$")
    reviewer: Optional[str] = None
    notes: Optional[str] = None
 
 
# ────────────────────────────────────────────────────────────
# SSE event payload
# ────────────────────────────────────────────────────────────
 
class SSEEvent(BaseModel):
    """Typed Server-Sent Event payload."""
 
    event: str   # "progress" | "done" | "error" | "qa_hold"
    job_id: str
    step: Optional[str] = None
    data: Dict[str, Any] = Field(default_factory=dict)
    timestamp: datetime = Field(default_factory=datetime.utcnow)
 
 
# ────────────────────────────────────────────────────────────
# Health check
# ────────────────────────────────────────────────────────────
 
class ProviderHealth(BaseModel):
    name: str
    available: bool
    remaining_quota: Optional[str] = None
    error: Optional[str] = None
 
 
class HealthResponse(BaseModel):
    status: str  # "ok" | "degraded" | "down"
    version: str = "1.0.0"
    providers: List[ProviderHealth] = Field(default_factory=list)
    active_jobs: int = 0
    queued_jobs: int = 0
 
