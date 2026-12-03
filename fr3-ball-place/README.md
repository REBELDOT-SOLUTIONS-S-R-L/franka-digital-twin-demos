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
  step then goes to the commander as a goal, is planned and checked again there, and executed.
  The detection is taken once, at the start (during the run the arm hides the objects).

## Safety

- The robot moves only with `fr3twin start --live` **and** `allow_motion:=true`. With a dry-run commander,
  `~/run` sends every step to the commander for planning, and nothing moves.
- The commander does not know the ball or the support; only the sequencer's clearance check does.
- `/ball_place/stop` or the twin's STOP stops the robot.
- Tested against `mock_robot` only, not on the real robot.

## Run

On the robot PC:
```bash
fr3twin start --cameras                                  # + --live only when the robot may move
ros2 launch fr3_ball_place ball_place.launch.py          # + allow_motion:=true with --live
ros2 service call /ball_place/check std_srvs/srv/Trigger # plan only
ros2 service call /ball_place/run std_srvs/srv/Trigger
ros2 service call /ball_place/stop std_srvs/srv/Trigger
```
On the workstation, `./run.sh gui` in `franka-digital-twin` shows the ball, the support and the arm.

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
