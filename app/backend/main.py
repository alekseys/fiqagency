"""
FoundryIQ and Agent Framework Demo Backend

Simple FastAPI wrapper around the orchestrator.
"""

import os
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel


class ChatRequest(BaseModel):
    message: str
    session_id: str | None = None
    agent: str | None = None


class ChatResponse(BaseModel):
    message: str
    agent: str
    sources: list[dict] = []


class HealthResponse(BaseModel):
    status: str
    version: str


def format_chat_error_message(error: Exception) -> tuple[int, str]:
    detail = str(error)
    lowered = detail.lower()

    if "content management policy" in lowered or "response was filtered" in lowered:
        return (
            422,
            "Azure OpenAI blocked the generated prompt for this request during answer synthesis. "
            "This usually means the combined instructions plus retrieved knowledge-base content triggered content filtering, not that your question was invalid. "
            "Try narrowing the request to one attribute at a time, such as battery life, display, price, or connectivity.",
        )

    return 500, detail


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Application lifespan handler."""
    print("Starting FoundryIQ Agent Framework Demo...")
    yield
    print("Shutting down...")


app = FastAPI(
    title="FoundryIQ Agent Framework Demo",
    description="Multi-agent orchestration using Microsoft Agent Framework",
    version="0.1.0",
    lifespan=lifespan,
)

# CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/health", response_model=HealthResponse)
async def health():
    """Health check endpoint."""
    return HealthResponse(status="healthy", version="0.1.0")


@app.post("/chat", response_model=ChatResponse)
async def chat(request: ChatRequest):
    """
    Chat with the multi-agent system.
    Uses the orchestrator to route and respond.
    """
    try:
        # Lazy import to avoid startup hang
        from agents.orchestrator import run_single_query
        
        route, response_text, sources = await run_single_query(request.message)
        
        return ChatResponse(
            message=response_text,
            agent=f"{route}-agent",
            sources=sources,
        )
    except Exception as e:
        status_code, detail = format_chat_error_message(e)
        raise HTTPException(status_code=status_code, detail=detail)


@app.get("/agents")
async def list_agents():
    """List available agents with their metadata."""
    return {
        "agents": [
            {
                "id": "orchestrator",
                "name": "Orchestrator",
                "description": "Routes requests to specialized agents based on query content",
                "color": "#6366F1",
            },
            {
                "id": "hr",
                "name": "HR Agent",
                "description": "Handles HR policies, PTO, benefits, and employee handbook queries",
                "kb": "kb1-hr",
                "color": "#8B5CF6",
            },
            {
                "id": "marketing",
                "name": "Marketing Agent",
                "description": "Handles marketing campaigns, brand, and competitor analysis",
                "kb": "kb2-marketing",
                "color": "#EC4899",
            },
            {
                "id": "products",
                "name": "Products Agent",
                "description": "Handles product catalog, features, and specifications",
                "kb": "kb3-products",
                "color": "#10B981",
            },
        ]
    }


# Mount static files for frontend
static_dir = os.path.join(os.path.dirname(__file__), "static")
if os.path.exists(static_dir):
    app.mount("/", StaticFiles(directory=static_dir, html=True), name="static")


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="0.0.0.0", port=8000)
