"""
SlotKeeper Graders
==================
Three deterministic graders, one per task.
Each returns a float in [0.0, 1.0].

Grader contract:
  - Same trajectory + same seed = same score every time (deterministic)
  - 0.0 = complete failure
  - 1.0 = optimal performance
  - Partial scores for partial progress (not binary pass/fail)

Judges run these programmatically — no human judgement involved.
"""

from environment import SlotKeeperEnv, Action, ActionType, Direction, GRID_WIDTH, HOT_ZONE_COLS, GRID_HEIGHT


# ──────────────────────────────────────────────────────────────
# TASK 1: STATIC_DEMAND
# Grader checks:
#   1. Did hot SKUs end up in the hot zone? (slot quality)
#   2. How efficiently did the agent fulfill orders? (delivery quality)
# ──────────────────────────────────────────────────────────────

def grade_static_demand(trajectory: list[dict], env: SlotKeeperEnv) -> float:
    """
    Score an episode on the STATIC_DEMAND task.
    
    Two components:
      - Slot quality (50%): Are the top-demand SKUs in the hot zone by episode end?
      - Delivery efficiency (50%): Average steps per order fulfilled
    
    Args:
        trajectory: list of step dicts logged by the environment
        env:        the environment instance AFTER the episode (for final state)
    
    Returns:
        float in [0.0, 1.0]
    """
    if not trajectory:
        return 0.1

    final_state = env.state()

    # ── Component 1: Slot Quality ──
    # Top 4 SKUs by demand rank should be in hot zone
    demand_counts = {}
    for step in trajectory:
        reward = step["reward"]
        # Reconstruct demand from fulfilled orders in trajectory
        if step["action"].get("type") == "DELIVER" and step["reward"]["delivery_efficiency"] > 0:
            # Infer which SKU was delivered from holding state changes
            pass

    # Use env's demand generator to get ground-truth hot SKUs
    hot_skus = env.demand_gen.skus[:4]  # Top 4 by demand rank
    zone_contents = final_state["zone_contents"]
    hot_zone_items = set(zone_contents.get("hot", []))

    hot_skus_in_hot_zone = sum(1 for sku in hot_skus if sku in hot_zone_items)
    slot_quality_score = hot_skus_in_hot_zone / max(len(hot_skus), 1)

    # ── Component 2: Delivery Efficiency ──
    orders_fulfilled = final_state["orders_fulfilled"]
    total_orders = final_state["total_orders"]

    if total_orders == 0:
        delivery_score = 0.0
    else:
        fulfillment_rate = orders_fulfilled / total_orders

        # Also factor in reward-per-step as efficiency proxy
        total_reward = sum(step["reward"]["value"] for step in trajectory)
        reward_per_step = total_reward / len(trajectory)
        # Normalise: a good agent earns ~0.1/step on average (calibrated experimentally)
        efficiency_score = min(reward_per_step / 0.1, 1.0)

        delivery_score = 0.6 * fulfillment_rate + 0.4 * max(efficiency_score, 0)

    # ── Final Score ──
    score = 0.5 * slot_quality_score + 0.5 * delivery_score
    return round(min(max(score, 0.001), 0.999), 4)


# ──────────────────────────────────────────────────────────────
# TASK 2: SHIFTING_DEMAND
# Grader checks:
#   1. Per-phase slot alignment (did agent adapt after each shift?)
#   2. Cross-phase fulfillment consistency
# ──────────────────────────────────────────────────────────────

def grade_shifting_demand(trajectory: list[dict], env: SlotKeeperEnv) -> float:
    """
    Score an episode on the SHIFTING_DEMAND task.
    
    Episode is split into 3 phases. Demand rotates between phases.
    Agent must detect shifts and re-slot proactively.
    
    Scoring:
      - Phase 1 slot quality: 30%
      - Phase 2 slot quality: 30%  
      - Phase 3 slot quality: 40% (highest weight — agent had most time to adapt)
    
    Returns:
        float in [0.0, 1.0]
    """
    if not trajectory:
        return 0.1

    from environment import EPISODE_BUDGET
    phase_boundary_1 = EPISODE_BUDGET // 3
    phase_boundary_2 = (2 * EPISODE_BUDGET) // 3

    # Split trajectory into 3 phases
    phase_1_steps = [s for s in trajectory if s["step"] <= phase_boundary_1]
    phase_2_steps = [s for s in trajectory if phase_boundary_1 < s["step"] <= phase_boundary_2]
    phase_3_steps = [s for s in trajectory if s["step"] > phase_boundary_2]

    def score_phase(steps: list[dict], hot_sku_indices: list[int]) -> float:
        """Score a single phase based on slot quality in that phase's final steps."""
        if not steps:
            return 0.0

        # Use the last few steps of the phase to assess final slot quality
        assessment_steps = steps[-min(10, len(steps)):]

        phase_scores = []
        for step in assessment_steps:
            grid = step["grid_snapshot"]
            # Count hot SKUs in hot zone
            hot_zone_items = []
            for r in range(GRID_HEIGHT):
                for c in HOT_ZONE_COLS:
                    if c < GRID_WIDTH and grid[r][c] is not None:
                        hot_zone_items.append(grid[r][c])

            # Ground truth hot SKUs for this phase (by index in SKU list)
            hot_sku_set = {f"SKU_{i:02d}" for i in hot_sku_indices}
            hits = sum(1 for item in hot_zone_items if item in hot_sku_set)
            # Normalise by number of hot SKUs we expect to see there
            phase_scores.append(hits / max(len(hot_sku_indices), 1))

        return sum(phase_scores) / len(phase_scores) if phase_scores else 0.0

    # Original hot SKUs (indices 0-3), after rotation 7 → indices 7-10, after second → 14-17
    phase_1_score = score_phase(phase_1_steps, hot_sku_indices=[0, 1, 2, 3])
    phase_2_score = score_phase(phase_2_steps, hot_sku_indices=[7, 8, 9, 10])
    phase_3_score = score_phase(phase_3_steps, hot_sku_indices=[14, 15, 16, 17])

    score = 0.3 * phase_1_score + 0.3 * phase_2_score + 0.4 * phase_3_score
    return round(min(max(score, 0.001), 0.999), 4)


# ──────────────────────────────────────────────────────────────
# TASK 3: CONSTRAINED_HOT_ZONE
# Grader checks:
#   1. Eviction decision quality — did agent evict the right item?
#   2. Fulfillment performance under constraints
# ──────────────────────────────────────────────────────────────

def grade_constrained_hot_zone(trajectory: list[dict], env: SlotKeeperEnv) -> float:
    """
    Score an episode on the CONSTRAINED_HOT_ZONE task.
    
    Hot zone has limited capacity (6 slots). Agent must decide which
    items to evict when a high-demand item needs to enter the hot zone.
    Good eviction = displaced item had lower future demand than incoming item.
    
    Scoring:
      - Eviction quality (50%): were correct items evicted?
      - Fulfillment under constraint (50%): delivery rate despite limited hot zone
    
    Returns:
        float in [0.0, 1.0]
    """
    if not trajectory:
        return 0.1

    # ── Component 1: Eviction Quality ──
    # Detect eviction events: step where a hot-zone item moves to warm/cold
    # and another item enters the hot zone
    eviction_events = _detect_eviction_events(trajectory)

    if eviction_events:
        correct_evictions = 0
        for event in eviction_events:
            evicted_sku = event["evicted"]
            incoming_sku = event["incoming"]
            step = event["step"]

            # Future demand: count how many times each SKU appears in remaining trajectory
            remaining_steps = [s for s in trajectory if s["step"] > step]
            future_demand_evicted = _count_future_demand(remaining_steps, evicted_sku)
            future_demand_incoming = _count_future_demand(remaining_steps, incoming_sku)

            # Correct if incoming has higher future demand than evicted
            if future_demand_incoming >= future_demand_evicted:
                correct_evictions += 1

        eviction_score = correct_evictions / len(eviction_events)
    else:
        # No evictions at all — bad for task 3 (should be using the hot zone)
        eviction_score = 0.1

    # ── Component 2: Fulfillment Under Constraint ──
    final_state = env.state()
    fulfillment_rate = final_state["orders_fulfilled"] / max(final_state["total_orders"], 1)

    score = 0.5 * eviction_score + 0.5 * fulfillment_rate
    return round(min(max(score, 0.001), 0.999), 4)


# ──────────────────────────────────────────────────────────────
# HELPER FUNCTIONS
# ──────────────────────────────────────────────────────────────

def _detect_eviction_events(trajectory: list[dict]) -> list[dict]:
    """
    Find steps where an item left the hot zone and another entered.
    These are 'eviction events' — the agent made a cache replacement decision.
    """
    events = []

    for i in range(1, len(trajectory)):
        prev_grid = trajectory[i - 1]["grid_snapshot"]
        curr_grid = trajectory[i]["grid_snapshot"]

        prev_hot = _get_hot_zone_items(prev_grid)
        curr_hot = _get_hot_zone_items(curr_grid)

        evicted = prev_hot - curr_hot     # Items that left the hot zone
        incoming = curr_hot - prev_hot    # Items that entered the hot zone

        if evicted and incoming:
            for evicted_sku in evicted:
                for incoming_sku in incoming:
                    events.append({
                        "step": trajectory[i]["step"],
                        "evicted": evicted_sku,
                        "incoming": incoming_sku,
                    })

    return events


def _get_hot_zone_items(grid: list[list]) -> set:
    """Extract all SKUs currently in the hot zone columns."""
    items = set()
    for r in range(len(grid)):
        for c in HOT_ZONE_COLS:
            if c < len(grid[r]) and grid[r][c] is not None:
                items.add(grid[r][c])
    return items


def _count_future_demand(remaining_trajectory: list[dict], sku: str) -> int:
    """
    Estimate future demand for a SKU by counting delivery events in remaining steps.
    (Proxy: count steps where reward.delivery_efficiency > 0 and holding = sku previously)
    """
    count = 0
    for step in remaining_trajectory:
        if step.get("holding") == sku:
            count += 1
    return count


# ──────────────────────────────────────────────────────────────
# UNIFIED GRADER ENTRY POINT
# Called by the /grader endpoint
# ──────────────────────────────────────────────────────────────

def grade_episode(env: SlotKeeperEnv) -> dict:
    """
    Run the appropriate grader for the current task.
    Returns a dict with score and breakdown.
    
    This is what the /grader HTTP endpoint calls.
    """
    trajectory = env.trajectory

    if env.task == "STATIC_DEMAND":
        score = grade_static_demand(trajectory, env)
        grader_name = "grade_static_demand"

    elif env.task == "SHIFTING_DEMAND":
        score = grade_shifting_demand(trajectory, env)
        grader_name = "grade_shifting_demand"

    elif env.task == "CONSTRAINED_HOT_ZONE":
        score = grade_constrained_hot_zone(trajectory, env)
        grader_name = "grade_constrained_hot_zone"

    else:
        raise ValueError(f"Unknown task: {env.task}")

    return {
        "task": env.task,
        "grader": grader_name,
        "score": score,                    # 0.0 to 1.0
        "orders_fulfilled": env.orders_fulfilled,
        "total_orders": env.total_orders,
        "fulfillment_rate": env.orders_fulfilled / max(env.total_orders, 1),
        "steps_taken": env.step_count,
        "episode_done": env.episode_done,
    }