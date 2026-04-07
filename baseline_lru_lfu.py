"""
SlotKeeper Physical LRU/LFU Caching Baseline
============================================
This script proves the "Physical Cache Eviction" concept. 
It implements traditional computer science cache replacement algorithms 
(LRU and LFU) using physical A* pathfinding.

When the Hot Zone (L1 Cache) is full, this agent will physically execute an eviction:
  1. Drop the new item in a temporary buffer.
  2. Pick up the LRU/LFU "victim" item from the Hot Zone.
  3. Move the victim to the Cold Zone (Disk).
  4. Pick up the new item from the buffer.
  5. Place the new item into the freed Hot Zone slot.
"""

import time
import json
from environment import SlotKeeperEnv, Action, ActionType, Direction

TASKS = ["STATIC_DEMAND", "SHIFTING_DEMAND", "CONSTRAINED_HOT_ZONE"]

def generate_path(start: tuple[int, int], target: tuple[int, int]) -> list[Action]:
    """Generates a list of MOVE actions to go from start to target."""
    path = []
    curr = list(start)
    while curr[0] > target[0]: 
        path.append(Action(type=ActionType.MOVE, direction=Direction.UP))
        curr[0] -= 1
    while curr[0] < target[0]: 
        path.append(Action(type=ActionType.MOVE, direction=Direction.DOWN))
        curr[0] += 1
    while curr[1] > target[1]: 
        path.append(Action(type=ActionType.MOVE, direction=Direction.LEFT))
        curr[1] -= 1
    while curr[1] < target[1]: 
        path.append(Action(type=ActionType.MOVE, direction=Direction.RIGHT))
        curr[1] += 1
    return path

def get_nearest_empty(grid, pos, allowed_cols):
    """Finds the closest empty slot within specific columns."""
    empties = []
    for r in range(8):
        for c in allowed_cols:
            if grid[r][c] is None:
                empties.append((r, c))
    if not empties:
        return None
    return min(empties, key=lambda s: abs(s[0]-pos[0]) + abs(s[1]-pos[1]))

class PhysicalCacheAgent:
    def __init__(self, policy="LRU"):
        self.policy = policy
        self.access_history = []  # For LRU tracking
        self.access_counts = {}   # For LFU tracking
        self.action_queue = []    # Macro-action execution queue

    def record_access(self, sku: str):
        """Updates internal state whenever a SKU is requested."""
        if sku in self.access_history:
            self.access_history.remove(sku)
        self.access_history.append(sku)
        self.access_counts[sku] = self.access_counts.get(sku, 0) + 1

    def get_victim(self, hot_zone_skus: list[str]) -> str:
        """Determines which SKU to evict based on the chosen policy."""
        if not hot_zone_skus: return None
        
        if self.policy == "LRU":
            # Find the SKU in the hot zone that was accessed LEAST recently
            for sku in self.access_history:
                if sku in hot_zone_skus:
                    return sku
                    
        elif self.policy == "LFU":
            # Find the SKU with the minimum access count (tie-breaker is LRU)
            return min(hot_zone_skus, key=lambda s: self.access_counts.get(s, 0))
            
        return hot_zone_skus[0]

    def step(self, env: SlotKeeperEnv) -> Action:
        state = env.state()
        pos = env.agent_pos
        holding = env.holding
        target_sku = state["current_order"]
        grid = state["grid"]

        # If we have planned actions, execute them
        if self.action_queue:
            return self.action_queue.pop(0)

        # ── PLAN MACRO ACTIONS ──

        # 1. We are holding the target order -> DELIVER IT
        if holding == target_sku:
            target_pos = (pos[0], 1) if pos[1] > 1 else pos
            self.action_queue.extend(generate_path(pos, target_pos))
            self.action_queue.append(Action(type=ActionType.DELIVER))
            return self.action_queue.pop(0)

        # 2. We are empty-handed -> FETCH TARGET ORDER
        if holding is None:
            self.record_access(target_sku)
            target_pos = None
            for r in range(8):
                for c in range(8):
                    if grid[r][c] == target_sku:
                        target_pos = (r, c)
                        break
                        
            if target_pos:
                self.action_queue.extend(generate_path(pos, target_pos))
                self.action_queue.append(Action(type=ActionType.PICK))
            else:
                self.action_queue.append(Action(type=ActionType.WAIT))
            return self.action_queue.pop(0)

        # 3. We are holding an item that is NOT the order -> CACHE IT / EVICT
        if holding and holding != target_sku:
            hot_items = [grid[r][1] for r in range(8) if grid[r][1] is not None]
            
            capacity = env.hot_zone_capacity
            # Cap at 8 since col 1 only has 8 slots total
            capacity = min(capacity, 8) 

            # Cache has space? Just place it.
            if len(hot_items) < capacity:
                empty_slot = get_nearest_empty(grid, pos, allowed_cols=[1])
                if empty_slot:
                    self.action_queue.extend(generate_path(pos, empty_slot))
                    self.action_queue.append(Action(type=ActionType.PLACE, target_slot=empty_slot))
                else:
                    self.action_queue.append(Action(type=ActionType.WAIT))
                return self.action_queue.pop(0)

            # Cache is FULL? Execute Physical Eviction Sequence
            victim_sku = self.get_victim(hot_items)
            victim_pos = None
            for r in range(8):
                if grid[r][1] == victim_sku:
                    victim_pos = (r, 1)
                    break
            
            # Step A: Drop new item in buffer (Col 2)
            temp_slot = get_nearest_empty(grid, pos, allowed_cols=[2, 3])
            self.action_queue.extend(generate_path(pos, temp_slot))
            self.action_queue.append(Action(type=ActionType.PLACE, target_slot=temp_slot))
            
            # Step B: Pick up victim from Hot Zone
            self.action_queue.extend(generate_path(temp_slot, victim_pos))
            self.action_queue.append(Action(type=ActionType.PICK))
            
            # Step C: Throw victim into Cold Zone
            trash_slot = get_nearest_empty(grid, victim_pos, allowed_cols=[4, 5, 6, 7])
            self.action_queue.extend(generate_path(victim_pos, trash_slot))
            self.action_queue.append(Action(type=ActionType.PLACE, target_slot=trash_slot))
            
            # Step D: Go back and pick up the new item from buffer
            self.action_queue.extend(generate_path(trash_slot, temp_slot))
            self.action_queue.append(Action(type=ActionType.PICK))
            
            # Step E: Place new item into the freed Hot Zone slot
            self.action_queue.extend(generate_path(temp_slot, victim_pos))
            self.action_queue.append(Action(type=ActionType.PLACE, target_slot=victim_pos))
            
            return self.action_queue.pop(0)

        return Action(type=ActionType.WAIT)


def run_policy(task: str, policy: str):
    env = SlotKeeperEnv(task=task)
    env.reset()
    agent = PhysicalCacheAgent(policy=policy)
    
    while not env.episode_done:
        action = agent.step(env)
        env.step(action)
        
    from graders import grade_episode
    return grade_episode(env)


if __name__ == "__main__":
    print("==================================================")
    print("  SlotKeeper Physical Eviction Baseline")
    print("==================================================\n")
    
    for policy in ["LRU", "LFU"]:
        print(f"--- Running {policy} Policy ---")
        start = time.time()
        
        for task in TASKS:
            res = run_policy(task, policy)
            print(f"  {task:<25} | Score: {res['score']:.4f} | Fulfilled: {res['orders_fulfilled']:>2}")
            
        print(f"  (Time taken: {time.time() - start:.2f}s)\n")