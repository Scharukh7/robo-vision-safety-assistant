from typing import List


SafetyGrid = List[List[str]]  # 2D grid: safety_grid[row][col] in {"safe","risky","blocked"}


def decide_action_from_grid(grid: SafetyGrid) -> str:
    """
    Very simple navigation policy based on a 3x3 safety grid.

    We assume:
    - grid[0] = top row (far in front)
    - grid[1] = middle row (mid-distance)
    - grid[2] = bottom row (near the robot)
    - columns: [left, center, right]

    Robot is at the bottom-center looking "up" into the image.
    """

    rows = len(grid)
    cols = len(grid[0]) if rows > 0 else 0

    if rows != 3 or cols != 3:
        # For now we only handle 3x3
        return "UNKNOWN_GRID_SHAPE"

    # Unpack grid cells with readable names
    top_left, top_center, top_right = grid[0]
    mid_left, mid_center, mid_right = grid[1]
    bot_left, bot_center, bot_right = grid[2]

    # Helper to check if a cell is considered passable
    def is_passable(cell: str) -> bool:
        return cell in ("safe", "risky")

    # 1) Check the path directly in front (center column: top + mid)
    front_clear = is_passable(top_center) and is_passable(mid_center)

    # 2) Check left side (top-left + mid-left)
    left_clear = is_passable(top_left) and is_passable(mid_left)

    # 3) Check right side (top-right + mid-right)
    right_clear = is_passable(top_right) and is_passable(mid_right)

    # 4) Check immediate collision risk (bottom row)
    immediate_block = (bot_center == "blocked")

    # Basic rule-based policy:
    # - If front is clear and no immediate block: go forward
    # - Else, prefer rotating toward the clearest side
    # - If everything is bad: stop.

    if front_clear and not immediate_block:
        return "MOVE_FORWARD"

    # Prefer side that is clearer
    if left_clear and not right_clear:
        return "ROTATE_LEFT"
    if right_clear and not left_clear:
        return "ROTATE_RIGHT"

    # If both sides are clear but front isn't, choose one consistently
    if left_clear and right_clear:
        return "ROTATE_LEFT"

    # Nothing seems good, better stop
    return "STOP"
