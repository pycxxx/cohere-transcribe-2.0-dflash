"""Give way to timing runs: long GPU jobs call `wait()` between steps."""

import os
import time
from pathlib import Path

import mlx.core as mx

# Batches have many shapes, and MLX keeps every freed buffer for reuse. Uncapped, that pushes the machine into swap.
mx.set_cache_limit(2 << 30)


def wait():
    """Pause while the file named by GPU_QUIET_FILE exists. Returns the seconds paused."""
    path = os.environ.get("GPU_QUIET_FILE")
    if not path or not Path(path).exists():
        return 0.0
    print(f"pausing: {path} exists", flush=True)
    start = time.time()
    while Path(path).exists():
        time.sleep(5)
    print(f"resuming after {time.time() - start:.0f} s", flush=True)
    return time.time() - start
