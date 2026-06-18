# 🎬 Agentic AI Video Content Pipeline

<div align="center">

<img src="https://raw.githubusercontent.com/devicons/devicon/master/icons/python/python-original.svg" width="80">
<img src="https://cdn.simpleicons.org/fastapi/009688" width="80">
<img src="https://cdn.simpleicons.org/supabase/3ECF8E" width="80">
<img src="https://cdn.simpleicons.org/docker/2496ED" width="80">

<br/>

# 🚀 Multi-Agent AI System For Automated Short-Form Video Creation

Generate complete viral Shorts, Reels, and TikTok videos from stories, blogs, articles, and transcripts using AI Agents.

[![Python](https://img.shields.io/badge/Python-3.12-blue?style=for-the-badge\&logo=python)](https://python.org)
[![FastAPI](https://img.shields.io/badge/FastAPI-Production-009688?style=for-the-badge\&logo=fastapi)](https://fastapi.tiangolo.com)
[![LangGraph](https://img.shields.io/badge/LangGraph-Agentic-purple?style=for-the-badge)](https://langchain.com)
[![Supabase](https://img.shields.io/badge/Supabase-Backend-3ECF8E?style=for-the-badge\&logo=supabase)](https://supabase.com)
[![MCP](https://img.shields.io/badge/MCP-Tools-orange?style=for-the-badge)](https://modelcontextprotocol.io)

---

### ⚡ Story → Agents → Assets → Final Reel

Production-grade architecture built using:

🐍 Python • ⚡ FastAPI • 🧠 LangGraph • 🔌 MCP • 🗄️ Supabase • 🎞️ FFmpeg

</div>

---

# 🌟 Features

### 🧠 Multi-Agent Architecture

* Story Agent
* Script Agent
* Prompt Agent
* QA Agent
* Delivery Agent

### 🎨 AI Asset Generation

* Scene Images
* Video Clips
* Voiceovers
* Captions
* Background Music

### ⚙️ Production Features

* LangGraph Checkpointing
* Human-In-The-Loop Approval
* Retry & Recovery
* Real-Time Progress Streaming
* Provider Fallback Routing
* Multi-Provider LLM Support

---

# 🏗️ Architecture

```mermaid
flowchart TD

A[Story Input]
--> B[Story Agent]

B --> C[Script Agent]

C --> D[Prompt Agent]

D --> E[Image Generation]

E --> F[Video Generation]

F --> G[TTS Generation]

G --> H[QA Agent]

H --> I[FFmpeg Assembly]

I --> J[Google Drive Delivery]
```

---

# 🔥 Why This Project?

Most AI projects stop at:

Prompt
↓
Response

This project demonstrates:

State Machines

Multi-Agent Systems

Conditional Routing

Checkpoint Recovery

Human Approval Loops

Production Monitoring

MCP Tool Integration

Real Video Generation Pipelines

---

# 🧠 Agent Workflow

```text
Story
 ↓
Story Agent
 ↓
Script Agent
 ↓
Prompt Agent
 ↓
Image Generator
 ↓
Video Generator
 ↓
Voice Generator
 ↓
QA Router
 ↓
Assembly
 ↓
Delivery
```

---

# ⚙️ Technology Stack

| Layer               | Technology       |
| ------------------- | ---------------- |
| API                 | FastAPI          |
| Agent Orchestration | LangGraph        |
| State Store         | Supabase         |
| Tool Calling        | MCP              |
| Routing             | LiteLLM          |
| Primary LLM         | Gemini 2.5 Flash |
| Fast LLM            | Groq             |
| Assembly            | FFmpeg           |
| Monitoring          | LangSmith        |
| Metrics             | Prometheus       |
| Storage             | Supabase Storage |
| Delivery            | Google Drive     |

---

# 📂 Project Structure

```bash
video-pipeline/

├── agents/
├── graph/
├── tools/
├── workers/
├── config/
├── db/
├── tests/

├── main.py
├── Dockerfile
└── .env.example
```

---

# 🚀 Quick Start

## Clone Repository

```bash
git clone https://github.com/yourusername/agentic-ai-video-content-pipeline.git

cd agentic-ai-video-content-pipeline
```

## Create Virtual Environment

```bash
python -m venv venv
```

## Install Dependencies

```bash
pip install -r requirements.txt
```

## Configure Environment

```bash
cp .env.example .env
```

Fill your API keys.

## Run

```bash
uvicorn main:app --reload
```

Open:

```bash
http://localhost:8000/docs
```

---

# 📈 Learning Outcomes

By building this project you'll learn:

✅ LangGraph

✅ MCP

✅ FastAPI

✅ Supabase

✅ FFmpeg

✅ Multi-Agent Systems

✅ LLM Routing

✅ AI Orchestration

✅ Production AI Architecture

---

# ⭐ Support

If this project helped you learn about production-grade AI systems, consider giving it a star.

It helps more developers discover advanced agentic architectures.

---

Built with ❤️ using Python, FastAPI, LangGraph, MCP, Supabase and AI Agents.
