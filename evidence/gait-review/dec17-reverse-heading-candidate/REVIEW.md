# Reverse heading hold candidate

## Status before the trial

This file records the candidate setup before simulation. The measured trial and
acceptance decision are recorded in
[`../dec17-reverse-heading-six-1/REVIEW.md`](../dec17-reverse-heading-six-1/REVIEW.md).

The comparison is the six-direction trial in `../dec17-turn-hold-six-1/`.
That run used the straight tracker with `heading_gain: 1.8` and
`max_heading_correction: 0.18`. Reverse produced about 4 degrees of heading
drift while the command was active, followed by about 4 degrees during the
stop interval. The full trial reported 10.73 degrees of accumulated heading
change by the end of the reverse phase.

The candidate will set `reverse_heading_gain: 2.4` while retaining the
existing `max_heading_correction: 0.18`. The stronger feedback should engage
the existing correction limit at a smaller heading error. The maximum yaw
correction remains unchanged, and all other motion directions should retain
their existing parameters.

## Compatibility impact recorded before editing

This parameter changes reverse straight-line tracking wherever the project
loads this CHAMP tracker and `tracking.yaml`, including the standard flat
navigation and grasp/place flow. Other CHAMP entry points that reuse this
profile may also change when they command reverse. Forward, lateral, and
pure-turn branches are intended to remain unchanged. The stair RL controller
uses a separate control path and is outside this change.

## Trial and review plan

The isolated trial ran on a private GUI display with its own ROS domain,
Gazebo partition, logs, and evidence directory. The measured reverse results,
full-video review, and decision are recorded alongside that trial.
