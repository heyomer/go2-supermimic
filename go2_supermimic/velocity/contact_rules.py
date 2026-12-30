"""When a landing counts as a step, shared by the contact sensor and the world model (no simulator needed)."""

FORCE_THRESHOLD = 1.0  # [N]
MIN_AIR_TIME = 0.10  # shorter flights are bounces, not steps [s]
IMPACT_WINDOW = 0.030  # time after touchdown in which the peak contact force is taken [s]
MIN_TAP_TIME = 0.010  # a shorter loss of contact is contact noise, not a tap [s]
TAP_WINDOW = 0.10  # time after touchdown in which touching the ground again is a tap [s]
NO_STEP = 10.0  # age of the last step before the first one [s]
