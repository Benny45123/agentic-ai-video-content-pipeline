"""
graph/checkpointer.py
Supabase-backed LangGraph checkpointer.
Stores graph state snapshots in the 'checkpoints' table after every node.
"""
from __future__ import annotations

import json
import logging
from typing import Any, Dict, Optional,Iterator,Tuple,Sequence
from langgraph.checkpoint.base import BaseCheckpointSaver,Checkpoint,CheckpointMetadata

from db.supabase_client import get_supabase

logger = logging.getLogger(__name__)

