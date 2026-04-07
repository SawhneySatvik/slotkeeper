"""
SlotKeeper — Adaptive Warehouse Slotting Environment
=====================================================
An RL environment where an agent learns WHERE to store items in a warehouse
based on evolving demand patterns — essentially learning cache eviction policy
in physical space.

Key concept:
  - Dispatch station is at column 0 (left edge) — think of it as the "CPU"
  - Items stored closer to dispatch = faster to retrieve = higher reward
  - Hot items should live in Hot Zone (cols 0-1)
  - Cold items can live in Cold Zone (cols 5-7)
  - Demand shifts over time — agent must re-slot proactively

OpenEnv interface (all you need to implement):
  - reset()  → returns initial Observation
  - step()   → takes Action, returns (Observation, Reward, done, info)
  - state()  → returns full internal state dict (for graders/debuggers)
"""

import random
import numpy as np
from enum import Enum
from typing import Optional
from pydantic import BaseModel, Field


# ─────────────────────────────────────────────
# CONSTANTS — tweak these to adjust difficulty
# ─────────────────────────────────────────────

GRID_WIDTH = 8
GRID_HEIGHT = 8
DISPATCH_COL = 0          # Dispatch is the entire left column
DISPATCH_ROW = 4          # Agent starts here at episode start
HOT_ZONE_COLS = [0, 1]    # Closest to dispatch — like L1 cache
WARM_ZONE_COLS = [2, 3, 4]
COLD_ZONE_COLS = [5, 6, 7] # Farthest — like disk storage

NUM_SKUS = 20             # Total unique items in the warehouse
DEMAND_WINDOW = 20        # How many past steps the agent sees demand for
ORDER_QUEUE_VISIBLE = 5   # How many upcoming orders agent can see
EPISODE_BUDGET = 200      # Max steps per episode
ZIPF_ALPHA = 1.5          # Controls demand skew (higher = more concentrated)


# ─────────────────────────────────────────────
# ENUMS — clean action types
# ─────────────────────────────────────────────

class ActionType(str, Enum):
    MOVE = "MOVE"       # Move agent one step in a direction
    PICK = "PICK"       # Pick up item at agent's current cell
    PLACE = "PLACE"     # Put down held item at a target slot
    DELIVER = "DELIVER" # Deliver held item to dispatch (complete an order)
    WAIT = "WAIT"       # Do nothing (penalised)

class Direction(str, Enum):
    UP = "UP"
    DOWN = "DOWN"
    LEFT = "LEFT"
    RIGHT = "RIGHT"


# ─────────────────────────────────────────────
# PYDANTIC MODELS — the OpenEnv contract
# These are the typed interfaces judges will validate
# ─────────────────────────────────────────────

class Action(BaseModel):
    """What the agent sends each step."""
    type: ActionType
    direction: Optional[Direction] = None          # Required for MOVE
    target_slot: Optional[tuple[int, int]] = None  # Required for PLACE (row, col)

    class Config:
        use_enum_values = True


class Observation(BaseModel):
    """What the agent sees after each step."""
    agent_position: tuple[int, int]                # (row, col)
    grid: list[list[Optional[str]]]                # 8x8 grid, each cell = SKU string or None
    demand_history: dict[str, int]                 # SKU → count of requests in last DEMAND_WINDOW steps
    order_queue: list[str]                         # Next ORDER_QUEUE_VISIBLE orders (upcoming demand)
    holding: Optional[str]                         # SKU currently being carried, or None
    step_count: int                                # Steps elapsed this episode
    budget_remaining: int                          # Steps left before episode ends
    zone_summary: dict[str, list[str]]             # Which SKUs are in hot/warm/cold zones (debug aid)


class Reward(BaseModel):
    """Detailed reward breakdown for interpretability."""
    value: float                         # Total reward this step (sum of all components)
    delivery_efficiency: float = 0.0    # Reward for fulfilling an order efficiently
    slot_alignment: float = 0.0         # Ongoing signal for having hot items near dispatch
    step_cost: float = 0.0              # Small penalty every step to encourage efficiency
    reorg_cost: float = 0.0             # Penalty for repositioning (pays off later)
    idle_penalty: float = 0.0           # Penalty for WAIT action
    invalid_penalty: float = 0.0        # Penalty for illegal actions


# ─────────────────────────────────────────────
# DEMAND GENERATOR — the "workload" the agent must adapt to
# Uses Zipf distribution: a small set of SKUs gets most of the demand
# ─────────────────────────────────────────────

class DemandGenerator:
    """
    Generates a realistic order stream using Zipf's law.
    In real warehouses: 20% of items = 80% of picks (same as web traffic).
    
    The 'hot SKUs' are the top-ranked items by demand probability.
    In SHIFTING_DEMAND tasks, we rotate which SKUs are hot mid-episode.
    """

    def __init__(self, n_skus: int = NUM_SKUS, alpha: float = ZIPF_ALPHA, seed: int = 42):
        self.n_skus = n_skus
        self.alpha = alpha
        self.rng = random.Random(seed)
        self.skus = [f"SKU_{i:02d}" for i in range(n_skus)]  # SKU_00, SKU_01, ...

        # Zipf weights: SKU_00 gets the most demand, SKU_19 the least
        ranks = np.arange(1, n_skus + 1)
        raw_weights = 1.0 / (ranks ** alpha)
        self.weights = (raw_weights / raw_weights.sum()).tolist()

    def next_order(self) -> str:
        """Draw the next order according to current demand distribution."""
        return self.rng.choices(self.skus, weights=self.weights, k=1)[0]

    def get_demand_rank(self, sku: str) -> int:
        """Return 1-indexed rank of this SKU by demand (1 = hottest)."""
        return self.skus.index(sku) + 1

    def shift_demand(self, rotation: int = 7):
        """
        Rotate the demand distribution.
        Used in Task 2 (SHIFTING_DEMAND) to simulate time-of-day demand changes.
        After rotation, different SKUs become 'hot'.
        """
        self.skus = self.skus[rotation:] + self.skus[:rotation]

    def preview_orders(self, n: int) -> list[str]:
        """Generate n upcoming orders (gives agent lookahead for planning)."""
        return self.rng.choices(self.skus, weights=self.weights, k=n)


# ─────────────────────────────────────────────
# WAREHOUSE GRID — the physical world
# ─────────────────────────────────────────────

class WarehouseGrid:
    """
    8x8 grid. Each cell holds one SKU string, or None if empty.
    Agent is a separate entity (not stored in the grid).
    Dispatch is the left column (col 0) — agent delivers here.
    """

    def __init__(self, width: int = GRID_WIDTH, height: int = GRID_HEIGHT):
        self.width = width
        self.height = height
        # grid[row][col] = SKU string or None
        self.grid: list[list[Optional[str]]] = [[None] * width for _ in range(height)]

    def place_item(self, sku: str, row: int, col: int) -> bool:
        """Place an item. Returns False if cell is occupied."""
        if self.grid[row][col] is not None:
            return False
        self.grid[row][col] = sku
        return True

    def remove_item(self, row: int, col: int) -> Optional[str]:
        """Remove and return item at position, or None if empty."""
        item = self.grid[row][col]
        self.grid[row][col] = None
        return item

    def find_sku(self, sku: str) -> Optional[tuple[int, int]]:
        """Find where a SKU is located. Returns (row, col) or None."""
        for r in range(self.height):
            for c in range(self.width):
                if self.grid[r][c] == sku:
                    return (r, c)
        return None

    def manhattan_distance(self, pos_a: tuple[int, int], pos_b: tuple[int, int]) -> int:
        """Steps needed to walk from pos_a to pos_b."""
        return abs(pos_a[0] - pos_b[0]) + abs(pos_a[1] - pos_b[1])

    def distance_to_dispatch(self, row: int, col: int) -> int:
        """
        Distance from a slot to the nearest dispatch cell.
        Dispatch spans the entire left column (col 0), so we only care about col distance
        for horizontal component + row distance to closest dispatch row.
        Simplified: just use col as proxy (agent walks left to reach dispatch).
        """
        return col  # col 0 = dispatch, so distance = col index

    def get_empty_slots(self) -> list[tuple[int, int]]:
        """Return all (row, col) positions that are empty."""
        return [
            (r, c)
            for r in range(self.height)
            for c in range(self.width)
            if self.grid[r][c] is None
        ]

    def get_zone(self, col: int) -> str:
        """Which zone is this column in?"""
        if col in HOT_ZONE_COLS:
            return "hot"
        elif col in WARM_ZONE_COLS:
            return "warm"
        else:
            return "cold"

    def get_zone_contents(self) -> dict[str, list[str]]:
        """Returns which SKUs are in hot/warm/cold zones."""
        zones: dict[str, list[str]] = {"hot": [], "warm": [], "cold": []}
        for r in range(self.height):
            for c in range(self.width):
                if self.grid[r][c] is not None:
                    zones[self.get_zone(c)].append(self.grid[r][c])
        return zones

    def snapshot(self) -> list[list[Optional[str]]]:
        """Return a deep copy of the grid (for Observation)."""
        return [row[:] for row in self.grid]


# ─────────────────────────────────────────────
# SLOTKEEPER ENVIRONMENT — the main class
# This is what OpenEnv wraps and exposes as HTTP endpoints
# ─────────────────────────────────────────────

class SlotKeeperEnv:
    """
    The main environment class.
    
    OpenEnv will call:
      - env.reset()        → start a new episode
      - env.step(action)   → advance one step
      - env.state()        → get full internal state
    """

    def __init__(self, task: str = "STATIC_DEMAND", seed: int = 42):
        """
        task: one of "STATIC_DEMAND", "SHIFTING_DEMAND", "CONSTRAINED_HOT_ZONE"
        seed: random seed for reproducibility (graders need this)
        """
        assert task in ("STATIC_DEMAND", "SHIFTING_DEMAND", "CONSTRAINED_HOT_ZONE"), \
            f"Unknown task: {task}. Must be one of STATIC_DEMAND, SHIFTING_DEMAND, CONSTRAINED_HOT_ZONE"

        self.task = task
        self.seed = seed
        self.demand_gen = DemandGenerator(seed=seed)
        self.grid = WarehouseGrid()

        # These get set properly in reset()
        self.agent_pos: tuple[int, int] = (DISPATCH_ROW, 0)
        self.holding: Optional[str] = None
        self.step_count: int = 0
        self.demand_history: list[str] = []   # raw history, we'll window it for obs
        self.episode_done: bool = False
        self.current_order: Optional[str] = None
        self.orders_fulfilled: int = 0
        self.total_orders: int = 0
        self.order_queue_buffer: list[str] = []
        self.phase: int = 1   # For SHIFTING_DEMAND (phases 1, 2, 3)

        # CONSTRAINED_HOT_ZONE: only 6 hot slots available
        self.hot_zone_capacity = 6 if task == "CONSTRAINED_HOT_ZONE" else (
            len(HOT_ZONE_COLS) * GRID_HEIGHT  # full hot zone otherwise
        )

        # Trajectory log — graders read this
        self.trajectory: list[dict] = []

        # Records where the agent picked an item FROM — used by _handle_deliver
        # to compute slot efficiency reward without searching the trajectory.
        self.last_pick_location: Optional[tuple[int, int]] = None

    # ─────────────────────────────────
    # OPENENV REQUIRED: reset()
    # ─────────────────────────────────

    def reset(self) -> Observation:
        """
        Start a new episode.
        - Clear the grid
        - Place all SKUs in random positions
        - Reset agent to dispatch area
        - Generate the first order
        Returns the initial Observation.
        """
        # Re-seed for reproducibility
        random.seed(self.seed)
        np.random.seed(self.seed)
        self.demand_gen = DemandGenerator(seed=self.seed)

        # Clear state
        self.grid = WarehouseGrid()
        self.agent_pos = (DISPATCH_ROW, 1)  # Start just right of dispatch
        self.holding = None
        self.step_count = 0
        self.demand_history = []
        self.episode_done = False
        self.orders_fulfilled = 0
        self.total_orders = 0
        self.phase = 1
        self.trajectory = []
        self.last_pick_location = None

        # Place all SKUs in random slots
        # Leave col 0 (dispatch column) completely empty for agent movement
        available_slots = [
            (r, c) for r in range(GRID_HEIGHT) for c in range(1, GRID_WIDTH)
        ]
        random.shuffle(available_slots)

        for i, sku in enumerate(self.demand_gen.skus):
            if i < len(available_slots):
                r, c = available_slots[i]
                self.grid.place_item(sku, r, c)

        # Pre-generate order queue buffer (gives agent lookahead)
        self.order_queue_buffer = self.demand_gen.preview_orders(50)
        self.current_order = self.order_queue_buffer.pop(0)
        self.total_orders += 1

        return self._build_observation()

    # ─────────────────────────────────
    # OPENENV REQUIRED: step()
    # ─────────────────────────────────

    def step(self, action: Action) -> tuple[Observation, Reward, bool, dict]:
        """
        Apply one action. Returns:
          - Observation: what agent sees now
          - Reward:      reward breakdown for this step
          - done:        True if episode is over
          - info:        extra debug info
        """
        if self.episode_done:
            raise RuntimeError("Episode is done. Call reset() to start a new one.")

        reward = Reward(value=0.0)
        info = {"action": action.type, "valid": True}

        # ── Apply the action ──

        if action.type == ActionType.MOVE:
            reward = self._handle_move(action, reward)

        elif action.type == ActionType.PICK:
            reward = self._handle_pick(reward)

        elif action.type == ActionType.PLACE:
            reward = self._handle_place(action, reward)

        elif action.type == ActionType.DELIVER:
            reward = self._handle_deliver(reward, info)

        elif action.type == ActionType.WAIT:
            reward.idle_penalty = -0.2
            reward.value += reward.idle_penalty

        # ── Always-on slot alignment signal ──
        # Give small reward every step for having hot SKUs near dispatch
        # This is the "dense" part — agent gets feedback even without deliveries
        alignment_bonus = self._compute_slot_alignment_bonus()
        reward.slot_alignment = alignment_bonus
        reward.value += alignment_bonus

        # ── Step cost — small penalty to encourage speed ──
        reward.step_cost = -0.02
        reward.value += reward.step_cost

        # ── Advance time ──
        self.step_count += 1

        # ── Task 2: demand shifts at 1/3 and 2/3 of episode ──
        if self.task == "SHIFTING_DEMAND":
            if self.step_count == EPISODE_BUDGET // 3 and self.phase == 1:
                self.demand_gen.shift_demand(rotation=7)
                self.phase = 2
                info["event"] = "demand_shift_phase_2"
                # Regenerate queue buffer with new distribution
                self.order_queue_buffer = self.demand_gen.preview_orders(50)

            elif self.step_count == (2 * EPISODE_BUDGET) // 3 and self.phase == 2:
                self.demand_gen.shift_demand(rotation=7)
                self.phase = 3
                info["event"] = "demand_shift_phase_3"
                self.order_queue_buffer = self.demand_gen.preview_orders(50)

        # ── Check episode end ──
        if self.step_count >= EPISODE_BUDGET:
            self.episode_done = True
            info["reason"] = "budget_exhausted"

        # ── Log trajectory step for graders ──
        self.trajectory.append({
            "step": self.step_count,
            "action": action.model_dump(),
            "reward": reward.model_dump(),
            "agent_pos": self.agent_pos,
            "holding": self.holding,
            "orders_fulfilled": self.orders_fulfilled,
            "phase": self.phase,
            "grid_snapshot": self.grid.snapshot(),
        })

        obs = self._build_observation()
        return obs, reward, self.episode_done, info

    # ─────────────────────────────────
    # OPENENV REQUIRED: state()
    # ─────────────────────────────────

    def state(self) -> dict:
        """
        Full internal state dump.
        Graders use this to verify correctness.
        Debuggers use this to inspect what's happening.
        """
        return {
            "task": self.task,
            "seed": self.seed,
            "step_count": self.step_count,
            "budget_remaining": EPISODE_BUDGET - self.step_count,
            "episode_done": self.episode_done,
            "agent_position": self.agent_pos,
            "holding": self.holding,
            "current_order": self.current_order,
            "orders_fulfilled": self.orders_fulfilled,
            "total_orders": self.total_orders,
            "fulfillment_rate": self.orders_fulfilled / max(self.total_orders, 1),
            "grid": self.grid.snapshot(),
            "zone_contents": self.grid.get_zone_contents(),
            "demand_history_raw": self.demand_history[-DEMAND_WINDOW:],
            "demand_history_counts": self._get_demand_counts(),
            "phase": self.phase,
            "trajectory_length": len(self.trajectory),
            "hot_zone_capacity": self.hot_zone_capacity,
        }

    # ─────────────────────────────────
    # ACTION HANDLERS (private)
    # ─────────────────────────────────

    def _handle_move(self, action: Action, reward: Reward) -> Reward:
        """Move agent one cell in a direction. Walls block movement."""
        if not action.direction:
            reward.invalid_penalty = -0.3
            reward.value += reward.invalid_penalty
            return reward

        r, c = self.agent_pos
        dr, dc = {"UP": (-1, 0), "DOWN": (1, 0), "LEFT": (0, -1), "RIGHT": (0, 1)}[action.direction]
        new_r, new_c = r + dr, c + dc

        # Boundary check
        if 0 <= new_r < GRID_HEIGHT and 0 <= new_c < GRID_WIDTH:
            self.agent_pos = (new_r, new_c)
        else:
            # Walked into a wall — penalise
            reward.invalid_penalty = -0.1
            reward.value += reward.invalid_penalty

        return reward

    def _handle_pick(self, reward: Reward) -> Reward:
        """Pick up item at agent's current position."""
        if self.holding is not None:
            # Already holding something — invalid
            reward.invalid_penalty = -0.3
            reward.value += reward.invalid_penalty
            return reward

        r, c = self.agent_pos
        item = self.grid.remove_item(r, c)

        if item is None:
            # Nothing here — invalid
            reward.invalid_penalty = -0.2
            reward.value += reward.invalid_penalty
        else:
            self.holding = item
            self.last_pick_location = (r, c)  # snapshot position before item leaves grid

        return reward

    def _handle_place(self, action: Action, reward: Reward) -> Reward:
        """Place held item at a target slot."""
        if self.holding is None:
            reward.invalid_penalty = -0.3
            reward.value += reward.invalid_penalty
            return reward

        if not action.target_slot:
            reward.invalid_penalty = -0.3
            reward.value += reward.invalid_penalty
            return reward

        target_r, target_c = action.target_slot

        # Validate target is in bounds and not col 0 (dispatch lane)
        if not (0 <= target_r < GRID_HEIGHT and 1 <= target_c < GRID_WIDTH):
            reward.invalid_penalty = -0.3
            reward.value += reward.invalid_penalty
            return reward

        # CONSTRAINED_HOT_ZONE: check hot zone capacity
        if self.task == "CONSTRAINED_HOT_ZONE" and target_c in HOT_ZONE_COLS:
            hot_items = self.grid.get_zone_contents()["hot"]
            if len(hot_items) >= self.hot_zone_capacity:
                # Hot zone full — must evict something first
                reward.invalid_penalty = -0.4
                reward.value += reward.invalid_penalty
                return reward

        success = self.grid.place_item(self.holding, target_r, target_c)
        if not success:
            # Target occupied
            reward.invalid_penalty = -0.2
            reward.value += reward.invalid_penalty
            return reward

        # Penalise reorganisation moves (placing when not fulfilling an order)
        # The idea: reorganising costs now, but pays off in future delivery efficiency
        if self.holding != self.current_order:
            reward.reorg_cost = -0.15
            reward.value += reward.reorg_cost

        self.holding = None
        return reward

    def _handle_deliver(self, reward: Reward, info: dict) -> Reward:
        """Deliver held item to dispatch. Must be in col 0 or 1."""
        if self.holding is None:
            reward.invalid_penalty = -0.3
            reward.value += reward.invalid_penalty
            return reward

        if self.holding != self.current_order:
            # Delivering wrong item
            reward.invalid_penalty = -0.5
            reward.value += reward.invalid_penalty
            return reward

        r, c = self.agent_pos
        # Must be in dispatch column or adjacent
        if c > 1:
            reward.invalid_penalty = -0.3
            reward.value += reward.invalid_penalty
            return reward

        # ── Successful delivery! ──
        sku = self.holding
        # self.holding = None # Satvik made change here
        self.orders_fulfilled += 1

        # Reward scales with how well the item was slotted BEFORE being picked.
        # last_pick_location is recorded at PICK time so it is always accurate —
        # no trajectory search needed (item is already off the grid by this point).
        if self.last_pick_location:
            slot_col = self.last_pick_location[1]
            # col 1 (hot zone)  → efficiency 1.0  → delivery reward 2.5  (max)
            # col 7 (cold zone) → efficiency 0.125 → delivery reward 1.625 (min)
            slot_efficiency = max(0.0, 1.0 - (slot_col / GRID_WIDTH))
            reward.delivery_efficiency = round(1.5 + slot_efficiency, 4)
        else:
            reward.delivery_efficiency = 1.5

        self.last_pick_location = None  # clear after use — ready for next PICK

        reward.value += reward.delivery_efficiency
        info["fulfilled_sku"] = sku
        info["orders_fulfilled"] = self.orders_fulfilled

        # Generate next order, then record IT as the demand signal.
        # Demand reflects what was REQUESTED (new order), not what was fulfilled.
        if self.order_queue_buffer:
            self.current_order = self.order_queue_buffer.pop(0)
        else:
            self.order_queue_buffer = self.demand_gen.preview_orders(20)
            self.current_order = self.order_queue_buffer.pop(0)

        self.demand_history.append(self.current_order)  # signal on generation
        self.total_orders += 1

        return reward

    # ─────────────────────────────────
    # HELPER METHODS (private)
    # ─────────────────────────────────

    def _compute_slot_alignment_bonus(self) -> float:
        """
        Ongoing reward signal for having high-demand SKUs near dispatch.
        
        Principle: rank each SKU by demand (1=hottest), rank each slot by
        distance to dispatch (1=closest). Reward = how well these ranks align.
        
        This gives dense feedback every step — agent doesn't need to wait
        for a delivery event to know if its slotting is improving.
        """
        bonus = 0.0
        demand_counts = self._get_demand_counts()
        sorted_skus = sorted(demand_counts.keys(), key=lambda s: demand_counts[s], reverse=True)
        demand_ranks = {sku: rank + 1 for rank, sku in enumerate(sorted_skus)}

        for r in range(GRID_HEIGHT):
            for c in range(GRID_WIDTH):
                sku = self.grid.grid[r][c]
                if sku and sku in demand_ranks:
                    demand_rank = demand_ranks[sku]
                    distance = self.grid.distance_to_dispatch(r, c)
                    # Closer = col index is small = slot_rank is small (good)
                    # If demand_rank is 1 and distance is 0 → perfect alignment
                    alignment = 1.0 / (1 + abs(demand_rank - (distance + 1)))
                    bonus += alignment * 0.002  # Small per-step signal

        return round(bonus, 4)

    def _get_demand_counts(self) -> dict[str, int]:
        """Count how many times each SKU was requested in the recent history window."""
        window = self.demand_history[-DEMAND_WINDOW:]
        counts: dict[str, int] = {}
        for sku in window:
            counts[sku] = counts.get(sku, 0) + 1
        return counts

    def _build_observation(self) -> Observation:
        """Assemble the Observation object from current state."""
        upcoming_orders = self.order_queue_buffer[:ORDER_QUEUE_VISIBLE]
        if self.current_order:
            upcoming_orders = [self.current_order] + upcoming_orders

        return Observation(
            agent_position=self.agent_pos,
            grid=self.grid.snapshot(),
            demand_history=self._get_demand_counts(),
            order_queue=upcoming_orders[:ORDER_QUEUE_VISIBLE],
            holding=self.holding,
            step_count=self.step_count,
            budget_remaining=EPISODE_BUDGET - self.step_count,
            zone_summary=self.grid.get_zone_contents(),
        )