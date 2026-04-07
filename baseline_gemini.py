"""
SlotKeeper Gemini Baseline Inference Script
===========================================
Runs a Gemini-powered agent against all 3 tasks and reports scores.

Usage:
    export GEMINI_API_KEY="your-key-here"
    python baseline_gemini.py
"""

import os
import json
import time
from collections import deque

# Import the latest Google GenAI SDK
from google import genai
from google.genai import types

from environment import SlotKeeperEnv, Action, ActionType, EPISODE_BUDGET
from graders import grade_episode

# ── Config ──
MODEL = "gemma-4-31b-it"
MAX_STEPS_PER_TASK = 100
TASKS = ["STATIC_DEMAND", "SHIFTING_DEMAND", "CONSTRAINED_HOT_ZONE"]
SEED = 42

# ── Rate Limiter ──
class RateLimiter:
    """A sliding window rate limiter for RPM and TPM."""
    def __init__(self, rpm: int, tpm: int):
        self.rpm = rpm
        self.tpm = tpm
        self.history = deque()

    def _cleanup(self, current_time: float):
        while self.history and current_time - self.history[0][0] >= 60.0:
            self.history.popleft()

    def wait_for_capacity(self, estimated_tokens: int):
        while True:
            current_time = time.time()
            self._cleanup(current_time)

            current_rpm = len(self.history)
            current_tpm = sum(tokens for _, tokens in self.history)

            if current_rpm < self.rpm and (current_tpm + estimated_tokens) <= self.tpm:
                break
            
            # print(f"  [RateLimiter] Capacity reached (RPM: {current_rpm}/{self.rpm}, TPM: {current_tpm}/{self.tpm}). Waiting...")
            time.sleep(1.0)

    def add_usage(self, tokens: int):
        self.history.append((time.time(), tokens))

# Safe rate limits to avoid Google API quotas
rate_limiter = RateLimiter(rpm=15, tpm=25000)


def build_system_prompt() -> str:
    return """You are an agent controlling a warehouse robot in the SlotKeeper environment.

GOAL: Fulfill customer orders efficiently. Each order requires you to:
  1. Navigate to where the item is stored
  2. Pick it up (PICK action)
  3. Carry it to the dispatch area (column 0)
  4. Deliver it (DELIVER action)

STRATEGIC INSIGHT: Items stored closer to dispatch (lower column index) take fewer steps to retrieve.

You MUST THINK before you act. Analyze your position, the target item's position, and the path to get there.

ACTIONS (respond with exactly one JSON action per step):
  {"type": "MOVE", "direction": "UP"}          - move up (row - 1)
  {"type": "MOVE", "direction": "DOWN"}        - move down (row + 1)
  {"type": "MOVE", "direction": "LEFT"}        - move left (col - 1)
  {"type": "MOVE", "direction": "RIGHT"}       - move right (col + 1)
  {"type": "PICK"}                              - pick up item at current position
  {"type": "PLACE", "target_slot": [row, col]} - place held item at grid position
  {"type": "DELIVER"}                           - deliver held item (must be in column 0 or 1)
  {"type": "WAIT"}                              - do nothing

RULES:
  - You can only hold ONE item at a time.
  - DELIVER only works when holding the CURRENT ORDER item and in col 0 or 1.
  - Placing in col 0 is not allowed (dispatch lane).
  - Grid is 8 rows (0 to 7) x 8 cols (0 to 7). Top left is [0,0].

Respond ONLY with a JSON object in this EXACT format:
{
  "thought": "I am at [0,1]. The target is at [5,4]. I need to move DOWN to reach row 5.",
  "action": {"type": "MOVE", "direction": "DOWN"}
}
No markdown, no extra text, just the JSON object."""


def build_user_prompt(obs: dict, current_order: str, step: int) -> str:
    """Build the prompt the agent sees each step."""
    occupied = []
    target_location = "Unknown (maybe you are holding it?)"
    
    for r, row in enumerate(obs["grid"]):
        for c, item in enumerate(row):
            if item:
                zone = "hot" if c <= 1 else "warm" if c <= 4 else "cold"
                occupied.append(f"  [{r},{c}] {item} ({zone} zone)")
                if item == current_order:
                    target_location = f"[{r}, {c}]"

    grid_str = "\n".join(occupied) or "  (all cells empty)"

    demand = obs["demand_history"]
    top_demand = sorted(demand.items(), key=lambda item: item[1], reverse=True)[:5]
    demand_str = ", ".join(f"{sku}({count})" for sku, count in top_demand) or "no history yet"

    return f"""Step {step} / {EPISODE_BUDGET}

CURRENT ORDER: {current_order}  ← fulfill this next!
TARGET LOCATION: {target_location}
YOUR POSITION: {obs['agent_position']}
HOLDING: {obs['holding'] or 'nothing'}

UPCOMING ORDERS: {', '.join(obs['order_queue'][:5])}
TOP DEMANDED ITEMS (from history): {demand_str}

OCCUPIED GRID CELLS:
{grid_str}

What is your next thought and action? (respond with JSON only)"""


def parse_action(response_text: str) -> tuple[Action, str]:
    """Parse model JSON response into an Action object and extract the thought."""
    text = response_text.strip()

    # Clean up common markdown formatting if the model disobeys instructions
    if text.startswith("```"):
        lines = text.split("\n")
        text = "\n".join(lines[1:-1]).strip()
        if text.startswith("json"):
            text = text[4:].strip()

    if "{" in text and "}" in text:
        text = text[text.find("{"): text.rfind("}") + 1]

    data = json.loads(text)
    
    # Extract the thought for observability
    thought = data.get("thought", "No thought provided.")
    
    # Extract the nested action payload
    action_data = data.get("action", data)
    
    return Action(**action_data), thought


def call_gemini_action(api_key: str, system_prompt: str, user_prompt: str) -> str:
    """Call Gemini/Gemma API using the official Google GenAI SDK and return the text."""
    client = genai.Client(api_key=api_key)
    
    combined_prompt = f"{system_prompt}\n\n{user_prompt}"
    
    # Increased token estimate because we added the CoT "thought" string
    estimated_tokens = len(combined_prompt) // 4 + 250
    
    rate_limiter.wait_for_capacity(estimated_tokens)
    
    response = client.models.generate_content(
        model=MODEL,
        contents=combined_prompt, 
        config=types.GenerateContentConfig(
            temperature=0.0,
            max_output_tokens=250, # Increased to allow for thoughts
        )
    )

    actual_tokens = estimated_tokens
    if hasattr(response, 'usage_metadata') and response.usage_metadata:
        actual_tokens = response.usage_metadata.total_token_count
        
    rate_limiter.add_usage(actual_tokens)

    if not response.text:
        raise ValueError("Empty model output from GenAI API.")

    return response.text


def run_task_baseline(task: str, api_key: str) -> dict:
    """Run one full episode for a task using the Gemini agent."""
    print(f"\n{'=' * 50}")
    print(f"  Task: {task}")
    print(f"{'=' * 50}")

    env = SlotKeeperEnv(task=task, seed=SEED)
    obs = env.reset()
    system_prompt = build_system_prompt()

    step = 0
    done = False
    total_reward = 0.0
    errors = 0

    while not done and step < MAX_STEPS_PER_TASK:
        step += 1

        current_state = env.state()
        current_order = current_state["current_order"] or "?"

        thought = ""
        try:
            user_prompt = build_user_prompt(obs.model_dump(), current_order, step)
            action_text = call_gemini_action(api_key, system_prompt, user_prompt)
            action, thought = parse_action(action_text)

        except (json.JSONDecodeError, Exception) as error:
            print(f"  [step {step}] Parse/API error: {error} — defaulting to WAIT")
            action = Action(type=ActionType.WAIT)
            errors += 1

        obs, reward, done, info = env.step(action)
        total_reward += reward.value

        # --- Observability ---
        action_str = action.type.name if hasattr(action.type, 'name') else str(action.type)
        if action.direction: 
            action_str += f" {action.direction.name if hasattr(action.direction, 'name') else action.direction}"
        if action.target_slot: 
            action_str += f" {action.target_slot}"
            
        print(f"\n  [step {step:3d}] Order: {current_order:<8} | Pos: {env.agent_pos} | Hold: {env.holding or '-':<8} | Reward: {reward.value:+.3f}")
        if thought:
            print(f"      [Thought]: {thought}")
        print(f"      [Action] : {action_str}")

        if step % 20 == 0:
            state = env.state()
            print(f"  --- Subtotal at step {step:3d}: fulfilled={state['orders_fulfilled']} | total_reward={total_reward:+.3f} ---")

        time.sleep(0.05)

    grade_result = grade_episode(env)
    grade_result["total_reward"] = round(total_reward, 4)
    grade_result["steps_taken"] = step
    grade_result["parse_errors"] = errors

    print(
        f"\n  RESULT: score={grade_result['score']:.4f} | "
        f"fulfilled={grade_result['orders_fulfilled']}/{grade_result['total_orders']} | "
        f"reward={total_reward:.2f}"
    )

    return grade_result


def main():
    """Entry point — run all 3 tasks and report aggregate."""
    api_key = os.environ.get("GEMINI_API_KEY") or os.environ.get("GEMEIN_API_KEY")
    if not api_key:
        raise EnvironmentError(
            "GEMINI_API_KEY environment variable not set.\n"
            "Run: export GEMINI_API_KEY='your-key-here'"
        )

    print("SlotKeeper Gemini Baseline Evaluation")
    print(f"Model: {MODEL} | Max steps: {MAX_STEPS_PER_TASK} | Seed: {SEED}")

    results = {}
    for task in TASKS:
        result = run_task_baseline(task, api_key)
        results[task] = result

    print(f"\n{'=' * 50}")
    print("  BASELINE SCORES SUMMARY")
    print(f"{'=' * 50}")
    for task, result in results.items():
        print(f"  {task:<30} {result['score']:.4f}")

    avg_score = sum(entry["score"] for entry in results.values()) / len(results)
    print(f"  {'AVERAGE':<30} {avg_score:.4f}")
    print(f"{'=' * 50}\n")

    return {
        "provider": "gemini",
        "model": MODEL,
        "seed": SEED,
        "tasks": results,
        "average_score": round(avg_score, 4),
    }


if __name__ == "__main__":
    result = main()
    # Print the final JSON payload cleanly to a file or stdout
    with open("gemini_results_2.json", "w") as f:
        json.dump(result, f, indent=2)
    print(f"Final results saved to gemini_results.json")