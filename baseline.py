"""
SlotKeeper Baseline Inference Script
=====================================
Runs a GPT-4o-mini agent against all 3 tasks and reports scores.

Usage:
    export OPENAI_API_KEY="your-key-here"
    python baseline.py

What this does:
  1. Starts a fresh episode for each task
  2. At each step, asks the LLM agent: "here's what you see, what action do you take?"
  3. Parses the LLM's response into a valid Action
  4. Steps the environment
  5. At episode end, runs the grader and reports score

The LLM is the AGENT. Your environment is the WORLD it plays in.
You're measuring how well a frontier model can learn your task.
"""

import os
import json
import time
from openai import OpenAI

from environment import SlotKeeperEnv, Action, ActionType, Direction, EPISODE_BUDGET
from graders import grade_episode

# ── Config ──
MODEL = "gpt-4o-mini"         # Cheap model for baseline — judges re-run with Nemotron
MAX_STEPS_PER_TASK = 100      # Cap steps to control cost during baseline
TASKS = ["STATIC_DEMAND", "SHIFTING_DEMAND", "CONSTRAINED_HOT_ZONE"]
SEED = 42                     # Fixed seed for reproducibility


def build_system_prompt() -> str:
    return """You are an agent controlling a warehouse robot in the SlotKeeper environment.

GOAL: Fulfill customer orders efficiently. Each order requires you to:
  1. Navigate to where the item is stored
  2. Pick it up (PICK action)
  3. Carry it to the dispatch area (column 0)
  4. Deliver it (DELIVER action)

STRATEGIC INSIGHT: Items stored closer to dispatch (lower column index) take fewer steps 
to retrieve. Reorganize the warehouse by placing high-demand items in columns 0-1 (hot zone).
Watch the demand_history and order_queue to learn which items are ordered frequently.

ACTIONS (respond with exactly one JSON action per step):
  {"type": "MOVE", "direction": "UP"}          - move up one cell
  {"type": "MOVE", "direction": "DOWN"}        - move down one cell  
  {"type": "MOVE", "direction": "LEFT"}        - move left one cell
  {"type": "MOVE", "direction": "RIGHT"}       - move right one cell
  {"type": "PICK"}                             - pick up item at current position
  {"type": "PLACE", "target_slot": [row, col]} - place held item at grid position
  {"type": "DELIVER"}                          - deliver held item (must be in column 0 or 1)
  {"type": "WAIT"}                             - do nothing (avoid this)

RULES:
  - You can only hold ONE item at a time
  - DELIVER only works when holding the CURRENT ORDER item and in col 0 or 1
  - Placing in col 0 is not allowed (dispatch lane)
  - Grid is 8 rows x 8 cols. agent_position is [row, col]

Respond ONLY with a JSON object like: {"type": "MOVE", "direction": "RIGHT"}
No explanation, no markdown, just the JSON."""


def build_user_prompt(obs: dict, current_order: str, step: int) -> str:
    """Build the prompt the agent sees each step."""
    # Summarise grid — show only occupied cells to save tokens
    occupied = []
    for r, row in enumerate(obs["grid"]):
        for c, item in enumerate(row):
            if item:
                zone = "hot" if c <= 1 else "warm" if c <= 4 else "cold"
                occupied.append(f"  [{r},{c}] {item} ({zone} zone)")

    grid_str = "\n".join(occupied[:20]) or "  (all cells empty)"  # cap at 20 items

    # Top 5 most demanded items
    demand = obs["demand_history"]
    top_demand = sorted(demand.items(), key=lambda x: x[1], reverse=True)[:5]
    demand_str = ", ".join(f"{sku}({count})" for sku, count in top_demand) or "no history yet"

    return f"""Step {step} / {EPISODE_BUDGET}

CURRENT ORDER: {current_order}  ← fulfill this next!
YOUR POSITION: {obs['agent_position']}
HOLDING: {obs['holding'] or 'nothing'}
BUDGET LEFT: {obs['budget_remaining']} steps

UPCOMING ORDERS: {', '.join(obs['order_queue'][:5])}

TOP DEMANDED ITEMS (from history): {demand_str}

OCCUPIED GRID CELLS:
{grid_str}

HOT ZONE items (cols 0-1): {', '.join(obs['zone_summary'].get('hot', [])) or 'empty'}

What is your next action? (respond with JSON only)"""


def parse_action(response_text: str) -> Action:
    """Parse LLM JSON response into an Action object."""
    # Clean up response (remove markdown code blocks if present)
    text = response_text.strip()
    if text.startswith("```"):
        lines = text.split("\n")
        text = "\n".join(lines[1:-1])  # strip ``` lines

    data = json.loads(text)
    return Action(**data)


def run_task_baseline(task: str, client: OpenAI) -> dict:
    """
    Run one full episode for a task using the LLM agent.
    Returns score and episode stats.
    """
    print(f"\n{'='*50}")
    print(f"  Task: {task}")
    print(f"{'='*50}")

    env = SlotKeeperEnv(task=task, seed=SEED)
    obs = env.reset()
    system_prompt = build_system_prompt()

    step = 0
    done = False
    total_reward = 0.0
    errors = 0

    while not done and step < MAX_STEPS_PER_TASK:
        step += 1

        # Get current order from env state
        current_state = env.state()
        current_order = current_state["current_order"] or "?"

        # Ask LLM for next action
        try:
            response = client.chat.completions.create(
                model=MODEL,
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": build_user_prompt(obs.model_dump(), current_order, step)},
                ],
                max_tokens=60,
                temperature=0.0,  # Deterministic for reproducibility
            )

            action_text = response.choices[0].message.content
            action = parse_action(action_text)

        except (json.JSONDecodeError, Exception) as e:
            # If LLM gives bad JSON, default to WAIT
            print(f"  [step {step}] Parse error: {e} — defaulting to WAIT")
            action = Action(type=ActionType.WAIT)
            errors += 1

        # Step the environment
        obs, reward, done, info = env.step(action)
        total_reward += reward.value

        # Progress log every 20 steps
        if step % 20 == 0:
            state = env.state()
            print(f"  [step {step:3d}] reward={reward.value:+.3f} | "
                  f"fulfilled={state['orders_fulfilled']} | "
                  f"pos={env.agent_pos} | holding={env.holding or '-'}")

        # Small delay to respect rate limits
        time.sleep(0.05)

    # Grade the episode
    grade_result = grade_episode(env)
    grade_result["total_reward"] = round(total_reward, 4)
    grade_result["steps_taken"] = step
    grade_result["parse_errors"] = errors

    print(f"\n  RESULT: score={grade_result['score']:.4f} | "
          f"fulfilled={grade_result['orders_fulfilled']}/{grade_result['total_orders']} | "
          f"reward={total_reward:.2f}")

    return grade_result


def main():
    """Entry point — run all 3 tasks and report aggregate."""
    api_key = os.environ.get("OPENAI_API_KEY")
    if not api_key:
        raise EnvironmentError(
            "OPENAI_API_KEY environment variable not set.\n"
            "Run: export OPENAI_API_KEY='your-key-here'"
        )

    client = OpenAI(api_key=api_key)

    print("SlotKeeper Baseline Evaluation")
    print(f"Model: {MODEL} | Max steps: {MAX_STEPS_PER_TASK} | Seed: {SEED}")

    results = {}
    for task in TASKS:
        result = run_task_baseline(task, client)
        results[task] = result

    # ── Summary Report ──
    print(f"\n{'='*50}")
    print("  BASELINE SCORES SUMMARY")
    print(f"{'='*50}")
    for task, result in results.items():
        print(f"  {task:<30} {result['score']:.4f}")

    avg_score = sum(r["score"] for r in results.values()) / len(results)
    print(f"  {'AVERAGE':<30} {avg_score:.4f}")
    print(f"{'='*50}\n")

    # Return results as dict (for /baseline HTTP endpoint)
    return {
        "model": MODEL,
        "seed": SEED,
        "tasks": results,
        "average_score": round(avg_score, 4),
    }


if __name__ == "__main__":
    result = main()
    print(json.dumps(result, indent=2))