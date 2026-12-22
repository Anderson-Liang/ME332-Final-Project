# CHAMP reverse-heading candidate review

## Trial

- Video screen.mp4（本地记录）, 128.10 s, 1100 x 850, 20 fps, no audio
- Data data.csv（本地记录）, commands commands.csv（本地记录）, corrected commands corrected.csv（本地记录）
- Foot support support.csv（本地记录）, metrics metrics.csv（本地记录）
- ROS domain 99, Gazebo partition `me332_gait_214967_4c991a11`
- Candidate parameter `reverse_heading_gain: 2.4`
- Existing correction limit retained at `max_heading_correction: 0.18`

## Quantitative comparison

| Action | Baseline yaw | Candidate yaw | Baseline stop drift | Candidate stop drift | Candidate cross-track / radius |
| --- | ---: | ---: | ---: | ---: | ---: |
| Forward | 2.36 deg | 1.22 deg | -1.15 deg | -1.83 deg | 35.6 mm |
| Reverse | 10.73 deg | 7.14 deg | +3.94 deg | +1.93 deg | 41.7 mm |
| Left | -1.38 deg | -3.40 deg | -2.14 deg | -2.98 deg | 34.7 mm |
| Right | 1.22 deg | 0.21 deg | -0.65 deg | -1.23 deg | 21.3 mm |
| Turn left | 94.91 deg | 93.85 deg | -2.53 deg | -0.85 deg | 44.2 mm radius |
| Turn right | -96.38 deg | -96.74 deg | -1.76 deg | -1.59 deg | 37.8 mm radius |

The reverse active-phase heading change improved from 6.79 deg to 5.21 deg. The
full reverse phase including the following rest improved from 10.73 deg to
7.14 deg. Stop drift improved from 3.94 deg to 1.93 deg. Reverse forward-axis
travel remained comparable at -0.837 m versus -0.829 m. Candidate support had
0 ms detected flight and a maximum 5 ms sample gap. Reverse height span was
26.6 mm and maximum tilt was 5.1 degrees, comparable to the prior trial.

## Video review

I reviewed the complete 128.10 s recording with sparse samples across the full
clip, then reviewed the reverse interval at roughly 1.25 s intervals and the
remaining action intervals across the full clip. The opening view transition
shows a brief overhead camera view before the test view settles. During the
six actions the body moves continuously in the commanded direction. I did not
observe a sudden lateral jump, visible hop, airborne body, or abrupt posture
collapse. The reverse interval shows smooth backward travel and a gradual
heading correction. The later lateral and turn intervals retain the same
stable stance seen in the baseline.

## Decision

**Candidate accepted for the isolated CHAMP six-direction trial.** The stronger
reverse-only heading gain reduces reverse yaw and stopping drift without a
visible gait regression in this recording. This is still a gait-level trial,
not the complete flat navigation and grasp/place acceptance.

## Compatibility impact

The change is in the shared flat CHAMP tracker profile. Any standard flat
navigation or grasp/place flow that loads this profile and issues reverse
commands receives the stronger reverse heading feedback. Forward, lateral and
pure-turn branches are unchanged by this parameter. Stair RL uses a separate
control path and was not modified.
