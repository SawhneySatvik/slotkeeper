---
title: SlotKeeper
emoji: 📦
colorFrom: blue
colorTo: purple
sdk: docker
pinned: false
---

# SlotKeeper — Adaptive Warehouse Slotting RL Environment

## What This Is

Warehouse slotting — deciding which products belong near the dispatch station — is one of the highest-leverage optimization problems in fulfillment operations. A misslotted warehouse at Amazon scale adds millions of unnecessary walking steps per day. SlotKeeper models this as an RL problem: an agent must learn cache-like eviction policies in physical space, reorganizing inventory proactively as demand distributions evolve. The hard task (CONSTRAINED_HOT_ZONE) requires the agent to solve a variant of the online caching problem under physical movement constraints — a problem with no known polynomial-time optimal solution.

**This is not a game.** SlotKeeper is a benchmark for a real operations research problem at the intersection of physical logistics and learned cache replacement policy. The same algorithmic challenge exists at Amazon, Flipkart, Meesho, and every large fulfillment center that uses slotting software. The environment maps directly to this domain: the dispatch station is the CPU, the hot zone is L1/L2 cache, the cold zone is disk storage, and the agent must continuously decide which SKUs deserve fast access under shifting demand.

---

## Environment Overview

```
Col 0   Col 1   Col 2   Col 3   Col 4   Col 5   Col 6   Col 7
────── ─────── ─────── ─────── ─────── ─────── ─────── ───────
DISP  HOT     HOT     WARM    WARM    COLD    COLD    COLD
ATCH  ZONE    ZONE    ZONE    ZONE    ZONE    ZONE    ZONE
      (L1     (L2     ──────────────  ─────────────────────
      cache)  cache)  RAM            DISK
```

- **Grid:** 8 rows × 8 columns. Each cell holds one SKU or is empty.
- **Dispatch column (col 0):** Always empty. Agent walks here to deliver orders.
- **Hot Zone (cols 1–2):** Like L1/L2 cache — items here cost the fewest steps to retrieve.
- **Warm Zone (cols 3–4):** Like RAM.
- **Cold Zone (cols 5–7):** Like disk — farthest from dispatch, highest retrieval cost.
- **Agent:** Moves one cell per step. Carries at most one item at a time.
- **Demand:** Zipf-distributed (alpha=1.5) — 20% of SKUs drive 80% of orders, mirroring real warehouse pick frequency distributions.

---

## Observation Space

Every call to `step()` and `reset()` returns an `Observation` object:

| Field              | Type                      | Description                                     |
| ------------------ | ------------------------- | ----------------------------------------------- |
| `agent_position`   | `tuple[int, int]`         | Current `(row, col)` of the robot               |
| `grid`             | `list[list[str \| null]]` | 8×8 grid — each cell is a SKU string or `null`  |
| `demand_history`   | `dict[str, int]`          | SKU → request count over last 20 steps          |
| `order_queue`      | `list[str]`               | Next 5 upcoming orders (current order is first) |
| `holding`          | `str \| null`             | SKU currently carried, or null                  |
| `step_count`       | `int`                     | Steps elapsed this episode                      |
| `budget_remaining` | `int`                     | Steps remaining before episode ends             |
| `zone_summary`     | `dict[str, list[str]]`    | Which SKUs are in hot / warm / cold zones       |

---

## Action Space

| Action    | Parameters                               | Description                                                      |
| --------- | ---------------------------------------- | ---------------------------------------------------------------- |
| `MOVE`    | `direction: UP \| DOWN \| LEFT \| RIGHT` | Move one cell                                                    |
| `PICK`    | —                                        | Pick up item at agent's current cell                             |
| `PLACE`   | `target_slot: [row, col]`                | Place held item at a grid position                               |
| `DELIVER` | —                                        | Deliver held item (must be in col 0 or 1, holding current order) |
| `WAIT`    | —                                        | Do nothing (penalized)                                           |

```json
// Examples
{"type": "MOVE", "direction": "RIGHT"}
{"type": "PICK"}
{"type": "PLACE", "target_slot": [3, 1]}
{"type": "DELIVER"}
```

---

## Reward Function

Each step returns a `Reward` breakdown:

```
reward.value = delivery_efficiency + slot_alignment + step_cost + reorg_cost + idle_penalty + invalid_penalty
```

| Component             | Range        | Trigger                                                                   |
| --------------------- | ------------ | ------------------------------------------------------------------------- |
| `delivery_efficiency` | +1.5 to +2.5 | Successful delivery. Scales with how close the pick slot was to dispatch. |
| `slot_alignment`      | ~+0.002–0.05 | Every step. Bonus for having high-demand SKUs near dispatch.              |
| `step_cost`           | –0.02        | Every step. Encourages efficiency.                                        |
| `reorg_cost`          | –0.15        | Placing a non-order item. Costs now, pays off in future deliveries.       |
| `idle_penalty`        | –0.20        | WAIT action.                                                              |
| `invalid_penalty`     | –0.1 to –0.5 | Illegal actions (walk into wall, pick empty cell, etc.)                   |

**Reward range:** `[-2.0, 2.5]`

The reward is dense — the agent gets signal every step (via `slot_alignment`), not only on delivery events.

---

## Tasks

### Task 1: STATIC_DEMAND (Easy)

Demand distribution is fixed for the entire episode. The same 4 SKUs (SKU_00–SKU_03) are always the hottest. Agent should learn to relocate them to the hot zone (cols 1–2) while fulfilling orders.

- **Grader:** 50% slot quality (top SKUs in hot zone) + 50% delivery efficiency
- **Expected frontier model score:** 0.70–0.85

### Task 2: SHIFTING_DEMAND (Medium)

Demand distribution rotates twice mid-episode (at steps 67 and 134). Different SKUs become "hot" in each phase. Agent must detect the shift from `demand_history` and `order_queue`, then proactively re-slot inventory.

- **Grader:** Weighted per-phase slot quality (30% / 30% / 40%)
- **Expected frontier model score:** 0.45–0.60

### Task 3: CONSTRAINED_HOT_ZONE (Hard)

Hot zone capacity is limited to 6 slots. 12 SKUs compete for placement under bursty demand. Agent must implement an eviction policy (analogous to LRU/LFU/ARC in CPU caches) in physical space — deciding which item to displace when a new hot item needs a slot.

- **Grader:** 50% eviction quality (did the right item get evicted?) + 50% fulfillment rate
- **Expected frontier model score:** 0.25–0.40

---

## API Endpoints

| Endpoint    | Method | Description                                                                 |
| ----------- | ------ | --------------------------------------------------------------------------- |
| `/reset`    | POST   | Start new episode. Body optional. Defaults to `{"task": "STATIC_DEMAND", "seed": 42}`            |
| `/step`     | POST   | Take one action. Body: `{"action": {"type": "MOVE", "direction": "RIGHT"}}` |
| `/state`    | GET    | Full internal state dump                                                    |
| `/tasks`    | GET    | List all tasks with descriptions and action schema                          |
| `/grader`   | POST   | Score current episode trajectory. Returns `{"score": 0.0–1.0, ...}`         |
| `/baseline` | GET    | Run LLM baseline agent (requires `OPENAI_API_KEY` env var)                  |
| `/health`   | GET    | Health check — returns `{"status": "ok"}`                                   |

---

## Setup & Quick Start

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Start the server
uvicorn server:app --host 0.0.0.0 --port 7860

# 3. Verify it's running
curl http://localhost:7860/health

# 4. Start an episode
curl -X POST http://localhost:7860/reset \
  -H "Content-Type: application/json" \
  -d '{"task": "STATIC_DEMAND", "seed": 42}'

# 5. Take a step
curl -X POST http://localhost:7860/step \
  -H "Content-Type: application/json" \
  -d '{"action": {"type": "MOVE", "direction": "RIGHT"}}'

# 6. Get score
curl -X POST http://localhost:7860/grader
```

### Docker

```bash
docker build -t slotkeeper .
docker run -p 7860:7860 slotkeeper

# With LLM baseline enabled:
docker run -p 7860:7860 -e OPENAI_API_KEY=sk-... slotkeeper
```

### Run Smoke Test (no API key needed, ~5 seconds)

```bash
python smoke_test.py
# Expected: ✓ ALL TESTS PASSED — safe to commit
```

### Run LLM Baseline

```bash
export OPENAI_API_KEY="sk-..."
python baseline.py
```

### Run Inference Script (Hackathon Format)

```bash
export HF_TOKEN="hf_..."
export MODEL_NAME="Qwen/Qwen2.5-72B-Instruct"
python inference.py
```

---

## Baseline Scores

Scores from running `baseline_gemini.py` with `gemma-4-31b-it` (100 steps, seed=42):

| Task                 | Score     | Orders Fulfilled | Notes                     |
| -------------------- | --------- | ---------------- | ------------------------- |
| STATIC_DEMAND        | 0.8592    | 18/19            | High fulfillment rate     |
| SHIFTING_DEMAND      | 0.2250    | 16/17            | Demand adaptation is hard |
| CONSTRAINED_HOT_ZONE | 0.5237    | 18/19            | Eviction policy matters   |
| **Average**          | **0.536** |                  |                           |

Heuristic baselines (no LLM, near-instant):

| Policy         | STATIC | SHIFTING | CONSTRAINED |
| -------------- | ------ | -------- | ----------- |
| Fast Heuristic | ~0.72  | ~0.38    | ~0.41       |
| Physical LRU   | ~0.74  | ~0.41    | ~0.48       |
| Physical LFU   | ~0.71  | ~0.39    | ~0.45       |

---

## Motivation & Real-World Utility

This environment was designed from two production engineering experiences:

**Juspay (payment infrastructure):** Building per-cell Redis sliding window scoring for active-active distributed cells maps directly to the hot zone tracking system here. Each SKU's demand score is a sliding window count — exactly the pattern used in production to decide which data belongs in fast-access memory vs. persistent storage.

**3-tier data access pattern (memory → Redis → DB):** The hot/warm/cold zone structure in SlotKeeper is a physical manifestation of the canonical 3-tier caching hierarchy. The agent is essentially learning when to promote and evict data across tiers — the same decision a cache replacement algorithm makes, but under the constraint of physical robot movement.

The insight that makes SlotKeeper novel: **most RL environments treat the cache policy problem as a pure algorithmic decision.** SlotKeeper adds the physical cost: to move an item from cold to hot zone, the agent must pay 6+ steps of movement. This creates a tradeoff that doesn't exist in software caches — the cost of rearrangement must be weighed against the benefit of faster future retrievals. This is the exact economic calculation a warehouse operations team makes when deciding whether to re-slot a product category.

---

## File Structure

```
slotkeeper/
├── environment.py     # SlotKeeperEnv — the world
├── graders.py         # Three deterministic graders (0.0–1.0 each)
├── server.py          # FastAPI HTTP layer (OpenEnv endpoints)
├── inference.py       # Hackathon inference script (LLM agent)
├── baseline.py        # GPT-4o-mini baseline
├── smoke_test.py      # Pre-commit sanity check (no API key needed)
├── openenv.yaml       # OpenEnv metadata spec
├── Dockerfile         # Python 3.11-slim, port 7860
└── requirements.txt
```
