"""Motion feedback shared by the simulator adapters."""


def axis_error(start, target, final, axis: int) -> str:
    """Describe the final position along one axis relative to the requested move."""
    move = target[axis] - start[axis]
    remaining = target[axis] - final[axis]
    if move * remaining < 0:
        relation = "past the target"
    elif move * remaining > 0 and abs(remaining) <= abs(move):
        relation = "short"
    else:
        relation = "from the target"
    return (
        f"{abs(remaining) * 100:.1f} cm {relation} on {'xyz'[axis]} "
        f"(target minus actual {remaining * 100:+.1f} cm)"
    )
