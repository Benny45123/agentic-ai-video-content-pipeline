"""
graph/checkpointer.py
Supabase-backed LangGraph checkpointer.
Stores graph state snapshots in the 'checkpoints' table after every node.
"""
from __future__ import annotations

import json
import logging
from typing import Any, Dict, Optional,Iterator,Tuple,Sequence
from langchain_core.runnables import RunnableConfig
from langgraph.checkpoint.base import BaseCheckpointSaver,Checkpoint,CheckpointMetadata, CheckpointTuple

from db.supabase_client import get_supabase

logger = logging.getLogger(__name__)

class SupabaseCheckpointer(BaseCheckpointSaver):
    """
    Persists LangGraph checkpoints in Supabase postgres.

    Table schema (see db/migrations/002_checkpoints.sql):
      thread_id TEXT
      checkpoint_id TEXT
      checkpoint JSONB
      metadata JSONB
      created_at TIMESTAMP
    """
    def get_tuple(self,config:dict)->Optional[Tuple[Checkpoint,CheckpointMetadata]]:
        thread_id = config["configurable"]["thread_id"]
        try:
            result = (
                get_supabase()
                .table("checkpoints")
                .select("*")
                .eq("thread_id", thread_id)
                .order("created_at", desc=True)
                .limit(1)
                .execute()
            )
            if result.data:
                row = result.data[0]
                checkpoint = row["checkpoint"]
                if isinstance(checkpoint,str):
                    checkpoint = json.loads(checkpoint)
                metadata = row.get("metadata") or {}
                if isinstance(metadata,str):
                    metadata = json.loads(metadata)
                return checkpoint, metadata
        except Exception as e:
            logger.warning("Checkpoint GET failed for thread %s: %s",thread_id,e)
        return None
    def list(self,config:dict,*,filter = None, before=None, limit=None)->Iterator:
        thread_id = config["configurable"]["thread_id"]
        try:
            q =(
                get_supabase()
                .table("checkpoints")
                .select("*")
                .eq("thread_id", thread_id)
                .order("created_at", desc=True)
            )
            if limit:
                q = q.limit(limit)
            result = q.execute()
            for row in result.data or []:
                checkpoint = row["checkpoint"]
                if isinstance(checkpoint,str):
                    checkpoint = json.loads(checkpoint)
                metadata = row.get("metadata") or {}
                if isinstance(metadata,str):
                    metadata = json.loads(metadata)
                yield checkpoint, metadata
        except Exception as e:
            logger.warning("Checkpoint LIST failed for thread %s: %s",thread_id,e)
    
    def put(
        self,
        config: dict,
        checkpoint: Checkpoint,
        metadata: CheckpointMetadata,
        new_versions: dict,
    ) ->dict:
        thread_id = config["configurable"]["thread_id"]
        checkpoint_id = checkpoint.get("id",thread_id)
        try:
            get_supabase().table("checkpoints").upsert({
                "thread_id": thread_id,
                "checkpoint_id": checkpoint_id,
                "checkpoint": json.dumps(checkpoint),
                "metadata": json.dumps(metadata or {}),
            }
            on_conflict="thread_id,checkpoint_id"
            ).execute()
        except Exception as e:
            logger.error("Checkpoint PUT failed for thread %s: %s",thread_id,e)
        return {
            "configurable": {
                "thread_id": thread_id,
                "checkpoint_id": checkpoint_id,
            }
        }
    async def aget_tuple(self, config: dict):
        return self.get_tuple(config)
    async def alist(self , config: dict, **kwargs):
        for item in self.list(config, **kwargs):
            yield item
    async def aput(self, config: dict, checkpoint: Checkpoint, metadata: CheckpointMetadata, new_versions: dict):
        return self.put(config, checkpoint, metadata, new_versions)
        