def pulse_command(selected, limit, elapsed, start=None):
    level = start if start is not None and elapsed < .15 else selected
    return max(0, min(level, limit))


def balanced_pair(level, balance, starting=False):
    """Negative trims left, positive trims right. Start trim is scaled 6:5."""
    cut = abs(balance)
    if starting:
        cut = (6*cut + 2)//5
    reduced = max(0, level-cut)
    return (reduced, level) if balance < 0 else (level, reduced)


def launch_pair(goal, limit, trim, elapsed, steering=0.):
    """Start both wheels together and blend into steering without re-triggering."""
    start = balanced_pair(min(140, limit), trim, True)
    # Reduce only the inner wheel. The bench pulse uses steering=0.
    cut = min(20, round(abs(steering)*240))
    start = (max(0, start[0]-(cut if steering < 0 else 0)),
             max(0, start[1]-(cut if steering > 0 else 0)))
    weight = min(1., max(0., (elapsed-.15)/.20))
    return tuple(round(a+(b-a)*weight) for a,b in zip(start, goal))
