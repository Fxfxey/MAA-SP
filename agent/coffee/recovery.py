"""Recognize the live coffee scene before resuming work."""

from typing import Literal

import numpy as np

from agent.coffee import matcher as m

CoffeeScene = Literal["end", "pause", "receipt", "reward", "daily_reward", "play", "peak_result"]

# 1080p client positions from cap_060 and cap_061.
CONTINUE_ICON = (91, 896)
END_CANCEL = (788, 641)


def is_playing(frame: np.ndarray) -> bool:
    return any(
        m.match_template(frame, name) > threshold
        for name, threshold in (("beans", 0.78), ("mix", 0.78), ("heat", 0.75), ("foam", 0.69))
    )


def live_scene(frame: np.ndarray) -> CoffeeScene | None:
    match = m.match_template
    if match(frame, "endrun") > 0.80:
        return "end"
    if match(frame, "paused") > 0.75:
        return "pause"
    if m.is_claim_receipt(frame):
        return "receipt"
    if match(frame, "claim3") > 0.75 and match(frame, "skip3") > 0.75:
        return "reward"
    if match(frame, "claim") > 0.75 and match(frame, "cost") > 0.72:
        return "daily_reward"
    if is_playing(frame):
        return "play"
    if match(frame, "done") > 0.8 and match(frame, "rating") > 0.8:
        return "peak_result"
    return None
