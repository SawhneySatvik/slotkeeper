"""
SlotKeeper OpenEnv Server
==========================
HTTP server that exposes your environment as the OpenEnv API contract.

Endpoints (all required by OpenEnv spec):
  POST /reset             → start new episode, returns Observation
  POST /step              → take action, returns (Observation, Reward, done, info)
  GET  /state             → full internal state dump
  GET  /tasks             → list tasks + action schema
  POST /grader            → run grader on completed episode, returns score
  GET  /baseline          → run baseline inference script, returns scores

How to run locally:
  pip install -r requirements.txt
  python server.py

How to run via Docker:
  docker build -t slotkeeper .
  docker run -p 7860:7860 -e OPENAI_API_KEY=your-key slotkeeper
"""

import os
import json
import subprocess
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from pydantic import BaseModel
from typing import Optional
from pathlib import Path

from slotkeeper.environment import SlotKeeperEnv, Action, ActionType, Direction, EPISODE_BUDGET
from slotkeeper.graders import grade_episode

app = FastAPI(
    title="SlotKeeper",
    description="Adaptive Warehouse Slotting RL Environment — OpenEnv compatible",
    version="1.0.0",
)

BASE_DIR = Path(__file__).resolve().parent
VISUALIZER_PATH = BASE_DIR / "static" / "visualizer.html"

# ── Global environment instance ──
# In production, each session should have its own instance.
# For the hackathon, single global env is fine.
_env: Optional[SlotKeeperEnv] = None
_current_task: str = "STATIC_DEMAND"


def get_env() -> SlotKeeperEnv:
    if _env is None:
        raise HTTPException(status_code=400, detail="Environment not initialized. Call /reset first.")
    return _env


# ──────────────────────────────────────────────────────────────
# REQUEST MODELS
# ──────────────────────────────────────────────────────────────

class ResetRequest(BaseModel):
    task: str = "STATIC_DEMAND"  # One of: STATIC_DEMAND, SHIFTING_DEMAND, CONSTRAINED_HOT_ZONE
    seed: int = 42


class StepRequest(BaseModel):
    action: Action


# ──────────────────────────────────────────────────────────────
# ENDPOINTS
# ──────────────────────────────────────────────────────────────

@app.get("/")
def root():
    return {
        "environment": "SlotKeeper",
        "description": "Adaptive Warehouse Slotting RL Environment",
        "version": "1.0.0",
        "tasks": ["STATIC_DEMAND", "SHIFTING_DEMAND", "CONSTRAINED_HOT_ZONE"],
        "endpoints": [
            "/reset",
            "/step",
            "/state",
            "/tasks",
            "/grader",
            "/baseline",
            "/trajectory",
            "/visualizer",
        ],
    }


@app.get("/visualizer")
def visualizer_page():
    """
    Serve the trajectory visualizer UI.
    """
    if not VISUALIZER_PATH.exists():
        raise HTTPException(status_code=404, detail="Visualizer file not found.")
    return FileResponse(VISUALIZER_PATH)


@app.get("/trajectory")
def trajectory():
    """
    Return the latest trajectory frames for playback UI.
    """
    if _env is None:
        return {
            "trajectory": [],
            "message": "Environment not initialized. Call /reset and then /step to generate frames.",
            "task": _current_task,
        }

    return {
        "trajectory": _env.trajectory,
        "length": len(_env.trajectory),
        "task": _env.task,
        "seed": _env.seed,
        "step_count": _env.step_count,
        "orders_fulfilled": _env.orders_fulfilled,
        "episode_done": _env.episode_done,
    }


@app.post("/reset")
def reset(req: Optional[ResetRequest] = None):
    """
    Start a new episode.
    Returns the initial Observation.
    """
    global _env, _current_task

    req = req or ResetRequest()

    valid_tasks = ["STATIC_DEMAND", "SHIFTING_DEMAND", "CONSTRAINED_HOT_ZONE"]
    if req.task not in valid_tasks:
        raise HTTPException(status_code=400, detail=f"task must be one of {valid_tasks}")

    _current_task = req.task
    _env = SlotKeeperEnv(task=req.task, seed=req.seed)
    obs = _env.reset()

    return {
        "observation": obs.model_dump(),
        "task": req.task,
        "seed": req.seed,
        "episode_budget": EPISODE_BUDGET,
        "message": f"New episode started. Task: {req.task}. You have {EPISODE_BUDGET} steps.",
    }


@app.post("/step")
def step(req: StepRequest):
    """
    Take one action in the environment.
    Returns observation, reward, done flag, and info dict.
    """
    env = get_env()

    try:
        obs, reward, done, info = env.step(req.action)
    except RuntimeError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Step error: {str(e)}")

    return {
        "observation": obs.model_dump(),
        "reward": reward.model_dump(),
        "done": done,
        "info": info,
    }


@app.get("/state")
def state():
    """
    Full internal state dump.
    Used by graders and debuggers.
    """
    env = get_env()
    return env.state()


@app.get("/tasks")
def tasks():
    """
    List all tasks with descriptions and action schema.
    Required by OpenEnv spec.
    """
    return {
        "tasks": [
            {
                "id": "STATIC_DEMAND",
                "name": "Static Demand",
                "difficulty": "easy",
                "description": (
                    "Demand distribution is fixed for the entire episode. "
                    "The top 4 SKUs by demand frequency should be relocated to "
                    "the hot zone (columns 0-1) to minimize retrieval steps."
                ),
                "expected_score_range": "0.7–0.85 for a competent agent",
            },
            {
                "id": "SHIFTING_DEMAND",
                "name": "Shifting Demand",
                "difficulty": "medium",
                "description": (
                    "Demand distribution shifts twice during the episode (at 1/3 and 2/3 of the budget). "
                    "The agent must detect demand changes and proactively re-slot items. "
                    "Scored per-phase — adapting quickly earns more reward."
                ),
                "expected_score_range": "0.45–0.60 for a competent agent",
            },
            {
                "id": "CONSTRAINED_HOT_ZONE",
                "name": "Constrained Hot Zone",
                "difficulty": "hard",
                "description": (
                    "Hot zone capacity is limited to 6 slots. 12 SKUs compete for hot zone placement. "
                    "Demand is bursty — some SKUs spike then go cold. "
                    "Agent must learn an optimal eviction policy: which SKU to displace "
                    "when a new hot SKU needs a slot. Equivalent to online cache replacement."
                ),
                "expected_score_range": "0.25–0.40 for a frontier model",
            },
        ],
        "action_schema": {
            "type": "object",
            "required": ["type"],
            "properties": {
                "type": {
                    "type": "string",
                    "enum": ["MOVE", "PICK", "PLACE", "DELIVER", "WAIT"],
                    "description": "The action type",
                },
                "direction": {
                    "type": "string",
                    "enum": ["UP", "DOWN", "LEFT", "RIGHT"],
                    "description": "Required when type=MOVE",
                },
                "target_slot": {
                    "type": "array",
                    "items": {"type": "integer"},
                    "minItems": 2,
                    "maxItems": 2,
                    "description": "Required when type=PLACE. Format: [row, col]",
                },
            },
        },
    }


@app.post("/grader")
def grader():
    """
    Run the grader on the current episode.
    Call this AFTER an episode ends (done=True from /step).
    Returns a score in [0.0, 1.0] with breakdown.
    """
    env = get_env()

    if not env.episode_done and env.step_count < 10:
        raise HTTPException(
            status_code=400,
            detail="Episode must have at least 10 steps before grading. Keep stepping!"
        )

    result = grade_episode(env)
    return result


@app.get("/baseline")
def baseline():
    """
    Run the baseline inference script.
    Triggers the LLM agent against all 3 tasks and returns scores.
    Requires OPENAI_API_KEY environment variable.
    WARNING: This makes real OpenAI API calls and takes ~5 minutes.
    """
    api_key = os.environ.get("OPENAI_API_KEY")
    if not api_key:
        raise HTTPException(
            status_code=400,
            detail="OPENAI_API_KEY environment variable not set. Set it before calling /baseline."
        )

    try:
        result = subprocess.run(
            ["python", "baseline.py"],
            capture_output=True,
            text=True,
            timeout=600,  # 10 minute timeout
            env={**os.environ, "OPENAI_API_KEY": api_key},
        )

        if result.returncode != 0:
            raise HTTPException(
                status_code=500,
                detail=f"Baseline script failed:\n{result.stderr}"
            )

        # Parse the JSON output from the last line of stdout
        lines = result.stdout.strip().split("\n")
        json_output = "\n".join(lines)
        return json.loads(json_output)

    except subprocess.TimeoutExpired:
        raise HTTPException(status_code=504, detail="Baseline script timed out after 10 minutes.")
    except json.JSONDecodeError as e:
        raise HTTPException(status_code=500, detail=f"Could not parse baseline output: {e}")


# ── Health check ──
@app.get("/health")
def health():
    return {"status": "ok", "environment": "SlotKeeper"}

def main():
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=7860)

if __name__ == "__main__":
    main()