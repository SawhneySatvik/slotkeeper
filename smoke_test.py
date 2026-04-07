"""
smoke_test.py — Run this before EVERY commit.
Verifies the environment works end-to-end without the HTTP layer.
Takes about 5 seconds. No API keys needed.
"""

from environment import SlotKeeperEnv, Action, ActionType, Direction
from graders import grade_episode


def test_task(task: str):
    print(f"\n── Testing {task} ──")
    env = SlotKeeperEnv(task=task, seed=42)

    # Test reset
    obs = env.reset()
    assert obs is not None, "reset() returned None"
    assert obs.agent_position is not None
    assert len(obs.grid) == 8
    assert len(obs.grid[0]) == 8
    print(f"  ✓ reset() works | agent at {obs.agent_position}")

    # Test state
    s = env.state()
    assert s["task"] == task
    assert s["step_count"] == 0
    print(f"  ✓ state() works | current order: {s['current_order']}")

    # Test basic actions (40 random steps)
    import random
    random.seed(0)
    done = False
    steps = 0

    actions_to_try = [
        Action(type=ActionType.MOVE, direction=Direction.RIGHT),
        Action(type=ActionType.MOVE, direction=Direction.DOWN),
        Action(type=ActionType.PICK),
        Action(type=ActionType.MOVE, direction=Direction.LEFT),
        Action(type=ActionType.MOVE, direction=Direction.LEFT),
        Action(type=ActionType.DELIVER),
        Action(type=ActionType.WAIT),
    ]

    while not done and steps < 40:
        action = random.choice(actions_to_try)
        obs, reward, done, info = env.step(action)

        # Validate reward bounds
        assert -5.0 <= reward.value <= 5.0, f"Reward out of bounds: {reward.value}"
        # Validate observation integrity
        assert 0 <= obs.agent_position[0] < 8
        assert 0 <= obs.agent_position[1] < 8
        steps += 1

    print(f"  ✓ step() works over {steps} steps | done={done}")
    print(f"  ✓ reward bounds OK | fulfilled={env.orders_fulfilled}")

    # Test grader (episode may not be done, but grader should handle it)
    score = grade_episode(env)
    assert 0.0 <= score["score"] <= 1.0, f"Score out of [0,1]: {score['score']}"
    print(f"  ✓ grader() works | score={score['score']:.4f}")

    return True


def main():
    print("SlotKeeper Smoke Test")
    print("=" * 40)

    all_passed = True
    for task in ["STATIC_DEMAND", "SHIFTING_DEMAND", "CONSTRAINED_HOT_ZONE"]:
        try:
            test_task(task)
        except Exception as e:
            print(f"  ✗ FAILED: {e}")
            all_passed = False

    print("\n" + "=" * 40)
    if all_passed:
        print("✓ ALL TESTS PASSED — safe to commit")
    else:
        print("✗ SOME TESTS FAILED — do not submit")
    print("=" * 40)


if __name__ == "__main__":
    main()