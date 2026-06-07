"""
graph/pipeline.py
LangGraph StateGraph — the full orchestration graph.
 
Node layout:
  story_agent → script_agent → prompt_agent
                                    ↓
                              image_gen (parallel fan-out)
                                    ↓
                              video_gen (parallel fan-out)
                                    ↓
                               tts_gen
                                    ↓
                               qa_agent ──→ retry_image → image_gen
                                    ↓──→ retry_script → script_agent
                                    ↓──→ hold (END, HITL)
                                    ↓──→ fail (END)
                                    ↓──→ pass → assembly → deliver → END
"""

from __future__ import annotations
import asyncio
import json
import logging
from datetime import datetime
from typing import Any,Dict
from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END,StateGraph
from agents import delivery,image_gen,prompt_agent,qa,script_agent,story_agent,tts,video_gen
from workers import assembly
from db.supabase_client import get_supabase
from graph.state import PipelineState

logger = logging.getLogger(__name__)

# ────────────────────────────────────────────────────────────
# Node wrappers (adapt PipelineState ↔ LangGraph dict interface)
# ────────────────────────────────────────────────────────────
 
async def _story_node(state: dict) ->dict:
      ps=PipelineState(**state)
      updated = await story_agent.run(ps)
      return updated.model_dump()

async def _script_node(state: dict) ->dict:
      ps=PipelineState(**state)
      updated = await script_agent.run(ps)
      return updated.model_dump()

async def _prompt_node(state: dict) ->dict:
      ps=PipelineState(**state)
      updated = await prompt_agent.run(ps)
      return updated.model_dump()

async def _image_gen_node(state: dict) ->dict:
      ps=PipelineState(**state)
      updated = await image_gen.run_parallel(ps)
      return updated.model_dump()

async def _video_gen_node(state: dict) ->dict:
      ps=PipelineState(**state)
      updated = await video_gen.run_parallel(ps)
      return updated.model_dump()

async def _tts_node(state: dict) ->dict:
      ps=PipelineState(**state)
      updated = await tts.run(ps)
      return updated.model_dump()

async def _qa_node(state: dict) ->dict:
      ps=PipelineState(**state)
      updated = await qa.run(ps)
      return updated.model_dump()

async def _assembly_node(state: dict) ->dict:
      ps=PipelineState(**state)
      updated = await assembly.run(ps)
      return updated.model_dump()

async def _delivery_node(state: dict) ->dict:
      ps=PipelineState(**state)
      updated = await delivery.run(ps)
      return updated.model_dump()

# ────────────────────────────────────────────────────────────
# Conditional router — QA Agent output → next node
# ────────────────────────────────────────────────────────────
 
def _qa_router(state: dict) -> str:
      """
      Routes based on QA result. Maps to node names registered in graph.
      """
      ps = PipelineState(**state)
      if ps.qa_result is None:
            return "fail"
      decision = ps.qa_result.decision.value
      route_map = {
      "pass" : "assembly",
      "retry_image": "image_gen",
      "retry_script": "script_agent",
      "hold": END,
      "fail": END
      }
      dest = route_map.get(decision,END)
      logger.info(
      "QA router: job=%s score=%.2f decision=%s → %s",
      ps.job_id, ps.qa_result.overall_score, decision, dest,
      )
      return dest

# ────────────────────────────────────────────────────────────
# Error handling wrapper — marks job failed in Supabase
# ────────────────────────────────────────────────────────────
 
def _wrap_with_error_handling(node_fn, node_name: str):
      async def _wrapper(state:dict)->dict:
            try:
                  result = await node_fn(state)
                  #persist state after each node
                  await _persist_state(result)
                  return result
            except Exception as e:
                  logger.exception("Node %s failed with error: %s", node_name, e)
                  state["error"] = f"{node_name} error: {str(e)}"
                  state["status"] = "failed"
                  await _persist_state(state)
                  
            return _wrapper
      
async def _persist_state(state: dict) -> None:
      """Write key fields back to Supabase jobs table after each node."""
      try:
            supabase = get_supabase()
            job_id = state.get("job_id")
            if not job_id:
                  logger.warning("No job_id in state, cannot persist")
                  return
            # Extract fields to persist
            payload = {
                  "status": state.get("status"),
                  "error": state.get("error"),
                  "retry_count": state.get("retry_count"),
                  "updated_at": datetime.utcnow().isoformat(),
            }
            # Include output URLs when available
            if state.get("final_video_url"):
                  payload["output_url"] = state["final_video_url"]
            if state.get("drive_url"):
                  payload["drive_url"] = state["drive_url"]
            if state.get("qa_result"):
                  qa_result = state["qa_result"]
                  if isinstance(qa_result, dict):
                        payload["qa_score"] = qa_result.get("overall_score")
                        # payload["qa_decision"] = qa_result.get("decision")
            # Update Supabase
            supabase.table("jobs").update(payload).eq("job_id",job_id).execute()
      except Exception as e:
            logger.warning("Failed to persist state to Supabase: %s", e)
 
 
# ────────────────────────────────────────────────────────────
# Graph builder
# ────────────────────────────────────────────────────────────
 
def build_graph(use_memory_check_pointer : bool = False):
      """
      Build and compile the LangGraph StateGraph.

      Args:
            use_memory_checkpointer: Use in-memory checkpointer (for tests).
                                    Production uses Supabase checkpointer.
      """
      g = StateGraph(dict) # graph of PipelineState states
      # Register nodes with error handling wrapper
      nodes = {
            "story_agent": _story_node,
            "script_agent": _script_node,
            "prompt_agent": _prompt_node,
            "image_gen": _image_gen_node,
            "video_gen": _video_gen_node,
            "tts_gen": _tts_node,
            "qa_agent": _qa_node,
            "assembly": _assembly_node,
            "deliver": _delivery_node,
      }
      for name, fn in nodes.items():
            g.add_node(name, _wrap_with_error_handling(fn, name))
      
      # EDGES Control flow
      g.set_entry_point("story_agent")
      g.add_edge("story_agent", "script_agent")
      g.add_edge("script_agent", "prompt_agent")
      g.add_edge("prompt_agent", "image_gen")
      g.add_edge("image_gen", "video_gen")
      g.add_edge("video_gen", "tts_gen")
      g.add_edge("tts_gen", "qa_agent")
      
      # Conditional routes from QA Agent
      g.add_conditional_edges(
            "qa_agent",
            _qa_router,
            {
                  "assembly": "assembly",
                  "image_gen": "image_gen",
                  "script_agent": "script_agent",
                  END: END,
            },
      )
      g.add_edge("assembly", "deliver")
      g.add_edge("deliver", END)
      # Checkpointing (production uses Supabase, tests can use in-memory)
      if use_memory_check_pointer:
            check_pointer = MemorySaver()
      else:
            # Production: Supabase-backed checkpointer
            from graph.checkpointer import SupabaseCheckpointer
            check_pointer = SupabaseCheckpointer()
      return g.compile(
            check_pointer= check_pointer,
            interrupt_before=["deliver"] # pause for HITL review before delivery
      )
      
# ────────────────────────────────────────────────────────────
# Runner — used by queue consumer
# ────────────────────────────────────────────────────────────
 

async def run_pipeline(job_id: str, initial_state: dict) -> dict:
      """
      Execute the full pipeline for a job.
      Resumes from checkpoint if a previous run was interrupted.
      Returns final state dict.
      """
      graph = build_graph()
      config = {
            "configurable": {"thread_id": job_id},
            "recursion_limit": 50,
      }
      # check if there is an existing checkpoint to resume from
      existing = graph.get_state(config)
      if existing and existing.values:
            logger.info("Resuming job %s from checkpoint at node: %s",
                    job_id, existing.next)
            final_state = None
            async for event in graph.astream(None,config=config):
                  final_state = event
      else:
            #fresh start , run with initial state
            logger.info("Starting new job %s", job_id)
            initial_state["started_at"] = datetime.utcnow().isoformat()
            initial_state["status"] = "running"
            final_state = None
            async for event in graph.astream(initial_state,config=config):
                  final_state = event
            return final_state or {}
      

async def resume_after_hitl(job_id: str, approved: bool)-> dict:
      """
      Resume a job that was paused at the HITL interrupt_before=deliver.
      Called by POST /webhooks/approve.
      """
      graph = build_graph()
      config = {
            "configurable": {"thread_id": job_id},
            # "recursion_limit": 50,
      }
      if not approved :
            current = graph.get_state(config)
            if current :
                  graph.update_state(
                        config,
                        {
                              "status": "cancelled",
                              "error": "Rejected by Human review",
                        }
                  )
            return {"status": "cancelled"}
      # Resume from checkpoint — graph will continue from "deliver" node
      final_state = {}
      async for event in graph.astream(None,config=config):
            final_state = event
      return final_state
      
            