# fr3-ball-place

The RealSense finds the yellow ball and the grey support (an upright tube) on the table, the twin draws
both, and the FR3 picks the ball, puts it on top of the support and goes home.

## How it works

- **Detector** (`ball_place_detector`, robot PC): lifts the colour + aligned depth image into the robot base
  frame with the calibrated camera pose and fits the table plane. Ball = yellow blob, sized from its pixel
  width. Support = grey object 5–25 cm tall standing on the table, axis from its top rim. Median of the
  last 7 frames. Publishes `/ball_place/detections` (JSON) and `/twin/objects`, which the twin draws.
  Live: 60 / 60 frames detected, ~1 mm standard deviation, ~30 ms per frame.
- **Sequencer** (`ball_place`): gripper pointing down: above the ball → down → close → lift → above the
  support → down → open → retreat → home (ready pose). The ball sits on top of the support: it is let
  go with its bottom 3 mm above the support's top. Vertical moves are split until they stay within 6 mm
  of a straight line. IK and checks use the commander's own
  model and planner, plus hand clearance from the support (and from the ball until it is grasped). Each
  step then goes to the commander as a goal, is planned and checked again there, and executed. After
  each move the arm gets up to 1.5 s to settle; the run stops if the TCP ends more than 5 mm (or a
  joint more than 0.05 rad) from the goal.
  The detection is taken once, at the start (during the run the arm hides the objects).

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
- Tested against `mock_robot` and `--fake`, not on the real robot.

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
