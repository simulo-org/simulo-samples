"""Check the lidar racing task before training; this preview makes no policy."""

import simulo

from task import F1TenthLidarTask, app


@app.job(type="preview", system=simulo.SystemType.TIER_1, timeout=15 * 60)
def preview(num_envs: int = 4, checks: str = "all"):
    return simulo.preview(F1TenthLidarTask(), num_envs=num_envs, checks=checks, video=True)
