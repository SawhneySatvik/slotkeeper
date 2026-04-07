"""
SlotKeeper Inference Script
============================
Required by Meta PyTorch OpenEnv Hackathon rules.

Environment variables required:
    API_BASE_URL   The API endpoint for the LLM (default: HuggingFace router)
    MODEL_NAME     The model identifier (default: Qwen/Qwen2.5-72B-Instruct)
    HF_TOKEN       Your HuggingFace API key

Stdout format (strictly followed):
    [START] task=<task_name> env=slotkeeper model=<model_name>
    [STEP]  step=<n> action=<action_str> reward=<0.00> done=<true|false> error=<msg|null>
    [END]   success=<true|false> steps=<n> score=<score> rewards=<r1,r2,...,rn>
"""

import os
import json
import sys
from typing import Optional

from openai import OpenAI

from environment import SlotKeeperEnv, Action, ActionType, Direction, EPISODE_BUDGET
from graders import grade_episode

# ── Configuration ──
API_BASE_URL = os.getenv("API_BASE_URL", "https://router.huggingface.co/v1")
MODEL_NAME = os.getenv("MODEL_NAME", "Qwen/Qwen2.5-72B-Instruct")
HF_TOKEN = os.getenv("HF_TOKEN") or os.getenv("OPENAI_API_KEY")

TASK_NAME = os.getenv("SLOTKEEPER_TASK", "STATIC_DEMAND")
BENCHMARK = "slotkeeper"
MAX_STEPS = 200
SEED = 42
SUCCESS_SCORE_THRESHOLD = 0.4

TASKS = ["STATIC_DEMAND", "SHIFTING_DEMAND", "CONSTRAINED_HOT_ZONE"]


# ── Stdout logging (strictly formatted for automated grader) ──

def log_start(task: str, env: str, model: str) -> None:
    print(f"[START] task={task} env={env} model={model}", flush=True)


def log_step(step: int, action: str, reward: float, done: bool, error: Optional[str]) -> None:
    error_val = error if error else "null"
    done_val = str(done).lower()
    # Sanitize action string — no spaces or newlines allowed in a single [STEP] line
    action_str = action.replace(" ", "_").replace("\n", "")
    print(f"[STEP] step={step} action={action_str} reward={reward:.2f} done={done_val} error={error_val}", flush=True)


def log_end(success: bool, steps: int, score: float, rewards: list) -> None:
    rewards_str = ",".join(f"{r:.2f}" for r in rewards)
    print(f"[END] success={str(success).lower()} steps={steps} score={score:.3f} rewards={rewards_str}", flush=True)


# ── System prompt ──

SYSTEM_PROMPT = """You are an agent controlling a warehouse robot in the SlotKeeper environment.

GOAL: Fulfill customer orders efficiently. Each order requires you to:
  1. Navigate to where the item is stored
  2. Pick it up (PICK action)
  3. Carry it to the dispatch area (column 0 or 1)
  4. Deliver it (DELIVER action)

STRATEGIC INSIGHT: Items stored closer to dispatch (lower column index) take fewer steps to retrieve.
Watch the demand_history to see which items are ordered most — keep them near the dispatch area.

ACTIONS (respond with exactly one JSON object per step):
  {"type": "MOVE", "direction": "UP"}
  {"type": "MOVE", "direction": "DOWN"}
  {"type": "MOVE", "direction": "LEFT"}
  {"type": "MOVE", "direction": "RIGHT"}
  {"type": "PICK"}
  {"type": "PLACE", "target_slot": [row, col]}
  {"type": "DELIVER"}
  {"type": "WAIT"}

RULES:
  - You can only hold ONE item at a time.
  - DELIVER only works when holding the CURRENT ORDER item and in col 0 or 1.
  - Placing in col 0 is not allowed.
  - Grid is 8 rows (0-7) x 8 cols (0-7). Top-left is [0,0].

Respond with a JSON object containing your thought and action:
{
  "thought": "brief reasoning here",
  "action": {"type": "MOVE", "direction": "RIGHT"}
}
No markdown, no extra text. Just the JSON."""


def build_user_prompt(obs: dict, current_order: str, step: int) -> str:
    occupied = []
    target_location = "Unknown (you may be holding it)"

    for r, row in enumerate(obs["grid"]):
        for c, item in enumerate(row):
            if item:
                zone = "hot" if c <= 1 else "warm" if c <= 4 else "cold"
                occupied.append(f"  [{r},{c}] {item} ({zone})")
                if item == current_order:
                    target_location = f"[{r}, {c}]"

    grid_str = "\n".join(occupied[:25]) or "  (all cells empty)"

    demand = obs["demand_history"]
    top_demand = sorted(demand.items(), key=lambda x: x[1], reverse=True)[:5]
    demand_str = ", ".join(f"{sku}({cnt})" for sku, cnt in top_demand) or "no history yet"

    return f"""Step {step}/{EPISODE_BUDGET}

CURRENT ORDER: {current_order}  ← fulfill this next!
TARGET LOCATION: {target_location}
YOUR POSITION: {obs['agent_position']}
HOLDING: {obs['holding'] or 'nothing'}
BUDGET LEFT: {obs['budget_remaining']} steps

UPCOMING ORDERS: {', '.join(obs['order_queue'][:5])}
TOP DEMANDED ITEMS: {demand_str}

OCCUPIED GRID CELLS:
{grid_str}

What is your next action? (respond with JSON only)"""


def parse_action(response_text: str) -> tuple:
    """Parse model response into (Action, thought_str)."""
    text = response_text.strip()

    # Strip markdown fences if model disobeys
    if text.startswith("```"):
        lines = text.split("\n")
        text = "\n".join(lines[1:-1]).strip()

    # Extract JSON object
    if "{" in text and "}" in text:
        text = text[text.find("{"):text.rfind("}") + 1]

    data = json.loads(text)
    thought = data.get("thought", "")
    action_data = data.get("action", data)

    return Action(**action_data), thought


def call_llm(client: OpenAI, user_prompt: str) -> str:
    """Call the LLM via OpenAI-compatible API and return raw text."""
    response = client.chat.completions.create(
        model=MODEL_NAME,
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_prompt},
        ],
        max_tokens=200,
        temperature=0.0,
    )
    return response.choices[0].message.content or ""


def run_task(task: str, client: Optional[OpenAI]) -> dict:
    """
    Run one full episode for a task.
    Returns dict with score, rewards, steps.
    """
    env = SlotKeeperEnv(task=task, seed=SEED)
    obs = env.reset()

    log_start(task=task, env=BENCHMARK, model=MODEL_NAME)

    rewards = []
    steps_taken = 0
    score = 0.0
    success = False

    try:
        for step in range(1, MAX_STEPS + 1):
            if env.episode_done:
                break

            current_order = env.state()["current_order"] or "?"
            error_msg = None
            action_str = "WAIT"

            try:
                if client is not None:
                    user_prompt = build_user_prompt(obs.model_dump(), current_order, step)
                    response_text = call_llm(client, user_prompt)
                    action, _ = parse_action(response_text)
                else:
                    # Fallback heuristic when no API key provided
                    action = _heuristic_action(env)

                action_str = _action_to_str(action)

            except Exception as e:
                error_msg = str(e)[:80]
                action = Action(type=ActionType.WAIT)
                action_str = "WAIT"

            obs, reward, done, info = env.step(action)
            rewards.append(reward.value)
            steps_taken = step

            log_step(step=step, action=action_str, reward=reward.value, done=done, error=error_msg)

            if done:
                break

        # Grade the episode
        grade_result = grade_episode(env)
        score = grade_result["score"]
        success = score >= SUCCESS_SCORE_THRESHOLD

    except Exception as e:
        print(f"[DEBUG] Episode error: {e}", file=sys.stderr, flush=True)

    log_end(success=success, steps=steps_taken, score=score, rewards=rewards)

    return {"task": task, "score": score, "steps": steps_taken, "rewards": rewards}


def _action_to_str(action: Action) -> str:
    """Convert Action to a single-word string for [STEP] log.
    Note: Action uses use_enum_values=True, so .type and .direction are plain strings.
    """
    # action.type is already a string ("MOVE", "PICK", etc.) due to use_enum_values=True
    action_type = action.type if isinstance(action.type, str) else action.type.value
    parts = [action_type]
    if action.direction:
        direction = action.direction if isinstance(action.direction, str) else action.direction.value
        parts.append(direction)
    if action.target_slot:
        parts.append(f"{action.target_slot[0]}_{action.target_slot[1]}")
    return "_".join(parts)


def _heuristic_action(env: SlotKeeperEnv) -> Action:
    """
    Fallback heuristic when no LLM API key is available.
    Mimics the fast heuristic baseline: go to target, pick, deliver.
    """
    state = env.state()
    pos = env.agent_pos
    holding = env.holding
    target_sku = state["current_order"]
    grid = state["grid"]

    def move_toward(target):
        r, c = pos
        tr, tc = target
        if r > tr:
            return Action(type=ActionType.MOVE, direction=Direction.UP)
        if r < tr:
            return Action(type=ActionType.MOVE, direction=Direction.DOWN)
        if c > tc:
            return Action(type=ActionType.MOVE, direction=Direction.LEFT)
        if c < tc:
            return Action(type=ActionType.MOVE, direction=Direction.RIGHT)
        return None

    # Holding target → deliver
    if holding == target_sku:
        if pos[1] <= 1:
            return Action(type=ActionType.DELIVER)
        return Action(type=ActionType.MOVE, direction=Direction.LEFT)

    # Holding wrong item → drop it nearby in col 1
    if holding and holding != target_sku:
        empty_hot = [(r, 1) for r in range(8) if grid[r][1] is None]
        if empty_hot:
            slot = min(empty_hot, key=lambda s: abs(s[0] - pos[0]))
            if pos == slot:
                return Action(type=ActionType.PLACE, target_slot=slot)
            return move_toward(slot) or Action(type=ActionType.WAIT)
        return Action(type=ActionType.PLACE, target_slot=(pos[0], max(pos[1], 1)))

    # Empty handed → find target
    if holding is None:
        for r in range(8):
            for c in range(8):
                if grid[r][c] == target_sku:
                    if pos == (r, c):
                        return Action(type=ActionType.PICK)
                    return move_toward((r, c)) or Action(type=ActionType.WAIT)

    return Action(type=ActionType.WAIT)


def main():
    """
    Entry point.
    Runs all 3 tasks sequentially and emits structured stdout for each.
    """
    # Build OpenAI-compatible client (works with HF router, OpenAI, etc.)
    client = None
    if HF_TOKEN:
        client = OpenAI(base_url=API_BASE_URL, api_key=HF_TOKEN)
    else:
        print(
            "[DEBUG] No HF_TOKEN or OPENAI_API_KEY found. "
            "Running heuristic fallback (no LLM calls).",
            file=sys.stderr,
            flush=True,
        )

    results = {}
    for task in TASKS:
        result = run_task(task, client)
        results[task] = result

    # Summary to stderr (doesn't affect grader parsing)
    print("\n=== SUMMARY ===", file=sys.stderr)
    for task, r in results.items():
        print(f"  {task}: score={r['score']:.4f} steps={r['steps']}", file=sys.stderr)
    avg = sum(r["score"] for r in results.values()) / len(results)
    print(f"  AVERAGE: {avg:.4f}", file=sys.stderr)


if __name__ == "__main__":
    main()