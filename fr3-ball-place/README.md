# fr3-ball-place

The RealSense finds the yellow ball and the grey support (an upright tube) on the table, the twin draws
both, and the FR3 picks the ball, puts it on top of the support and goes home.

## How it works

- **Detector** (`ball_place_detector`, robot PC): lifts the colour + aligned depth image into the robot base
  frame with the calibrated camera pose (and the calibration's depth scale) and fits the table plane.
  Ball = yellow blob; its centre is on the ray through the blob, one radius above the table. Support = grey
  object 5–25 cm tall standing on the table, axis from its top rim. Median of the last 7 frames. Publishes
  `/ball_place/detections` (JSON) and `/twin/objects`, which the twin draws.
- **Sequencer** (`ball_place`): look at the support → look at the ball → above the ball → down → close →
  lift → above the support → down → open → retreat → home (ready pose).
  - *Look:* the arm hovers with the wrist camera aimed at each object (~30 cm away) and corrects the
    RealSense position (ball: yellow blob; support: best-fitting silhouette). The rest is then re-planned.
    Without a usable wrist image it keeps the RealSense position and says so.
  - The gripper points down. The ball is let go with its bottom 3 mm above the support's top. Vertical moves
    are split until they stay within 6 mm of a straight line.
  - IK and checks use the commander's model and planner, plus hand clearance from the support and the ball.
    Each step then goes to the commander, is checked again there, and executed.
  - After each move the arm gets 1.5 s to settle; the run stops if the TCP is more than 5 mm (or a joint
    0.05 rad) from the goal. It also stops if the gripper does not open, or closes on nothing.
- **Reach:** straight down works for objects 0.32–0.55 m from the robot's base. Closer, joint 4 runs into
  its limit on the way down.

## Run

On the robot PC (`fr3ballplace`, like `fr3twin`):
```bash
fr3ballplace start [--live] [--bg]   # twin stack with cameras (fr3twin's checks) + detector + sequencer
fr3ballplace check                   # find the ball and the support, plan every step; nothing moves
fr3ballplace run                     # pick, place, go home; Ctrl+C stops the robot
fr3ballplace home                    # after a stopped run: straight up, then the ready pose
fr3ballplace status | stop | logs
```
`start` uses a twin stack that already runs with cameras, or starts one (`fr3twin start --cameras --bg`)
and stops it again on `fr3ballplace stop` or Ctrl+C. On the workstation, `./run.sh gui` in
`franka-digital-twin` shows the ball, the support and the arm.

## Safety

- The robot moves only after `fr3ballplace start --live`. Without it the commander cannot move the robot,
  and `run` has every step planned and checked by it.
- The commander does not know the ball or the support; only the sequencer's clearance check does.
- Ctrl+C during `run`, `fr3ballplace stop`, the twin's STOP or the robot's stop button stop the robot.
- Tested against `mock_robot` (with rendered wrist images) and `--fake`; one real run before the wrist-camera step.

## Setup

```bash
./deploy.sh     # after franka-digital-twin's ./run.sh deploy-robot; uses its site.env
```

## Test without the robot

Record a frame on the robot PC (`ros2 run fr3_ball_place record --ros-args -p file:=frame.npz`) into
`data/` (git-ignored), then:
```bash
PYTHONPATH=fr3_ball_place:../../franka-digital-twin/robot_side/fr3_twin_commander python3 -m pytest fr3_ball_place/test -q
```
Whole chain with the mock robot (any domain but 0), built in a workspace with `fr3_twin_commander`:
```bash
export ROS_DOMAIN_ID=77 ROS_AUTOMATIC_DISCOVERY_RANGE=LOCALHOST
ros2 run fr3_twin_commander mock_robot &
ros2 run fr3_twin_commander commander --ros-args -r __node:=twin_commander -p dry_run:=false \
    --params-file $(ros2 pkg prefix fr3_twin_commander)/share/fr3_twin_commander/config/commander.yaml &
ros2 run fr3_ball_place replay --ros-args -p file:=data/frame.npz &
ros2 launch fr3_ball_place ball_place.launch.py allow_motion:=true
```
The twin joins with `ROS_DOMAIN_ID=77 ROS_AUTOMATIC_DISCOVERY_RANGE=LOCALHOST ./run.sh gui`.
