"""
config/settings.py
Central Pydantic-settings config. All env vars validated at startup.
"""

from __future__ import annotations
import os
from functools import lru_cache
from typing import List
from pydantic import Field,field_validator, BaseSettings
from pydantic_settings import BaseSettings, SettingsConfigDict

class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore"
    )
    # APP
    environment:str = "production"
    log_level:str = "INFO"
    api_secret_key:str = Field(default="", min_length=16)
    max_concurrent_jobs:int = 5
    default_quality_threshold: float = 0.72
    default_scene_count: int = 7
    default_target_duration_s: int = 62
    # LLM GEMINI Multi key rotation
    gemini_api_key_1: str = ""
    gemini_api_key_2: str = ""
    gemini_api_key_3: str = ""
    # LLM GROQ
    groq_api_key: str = ""
    # LLM OPENROUTER
    openrouter_api_key: str = ""
    # ── Generation Tools ───────────────────────────────────
    replicate_api_token: str = ""
    elevenlabs_api_key: str = ""
    google_flow_api_key: str = ""
    # ── Supabase ───────────────────────────────────────────
    supabase_url: str = Field(default="", pattern=r"^https://")
    supabase_service_key: str = ""
    supabase_storage_bucket: str = "pipeline-assets"
    # ── Google Drive ───────────────────────────────────────
    google_drive_folder_id: str = ""
    google_service_account_b64: str = ""
    # ── Asset references (Round 2) ─────────────────────────
    story_bank_file_id: str = "16TCNKb2jC_RT4qI9tuvem-Ka-Qdxxo_4"
    character_ref_folder_id: str = "1Dnwh_l1hYwK2VbLlSy8AxHZ0zQ_jTcon"
 
    # ── Notifications ──────────────────────────────────────
    slack_webhook_url: str = ""
 
    # ── Observability ──────────────────────────────────────
    langchain_tracing_v2: bool = True
    langchain_api_key: str = ""
    langchain_project: str = "video-pipeline-prod"
    @field_validator("log_level")
    @classmethod
    def validate_log_level(cls, v: str) -> str:
            valid = {"DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"}
            if v.upper() not in valid:
                raise ValueError(f"log_level must be one of {valid}")
            return v.upper()
    @property
    def gemini_keys(self) -> List[str]:
        """Return all non-empty Gemini keys for rotation."""
        return [
            k for k in [
                self.gemini_api_key_1,
                self.gemini_api_key_2,
                self.gemini_api_key_3,
            ]
            if k
        ]
    @property
    def has_gemini(self) -> bool:
        return len(self.gemini_keys) > 0
 
    @property
    def has_groq(self) -> bool:
        return bool(self.groq_api_key)
 
    @property
    def has_openrouter(self) -> bool:
        return bool(self.openrouter_api_key)
 
 
@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return Settings()
 





