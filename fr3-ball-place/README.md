# fr3-ball-place

The RealSense finds the yellow ball and the grey support on the table. Both are rendered in the twin,
then the FR3 picks the ball and places it on the support.

**Status:** not implemented yet.

## Plan

1. **Detect:** RealSense colour + aligned depth → ball and support positions in the robot base frame.
2. **Render:** spawn the ball and the support in the twin scene at the detected poses; update while they move.
3. **Pick and place:** approach, grasp, lift, move over the support, lower, release, retract. Every motion goes
   through the twin's commander (Plan → Execute, gripper open/close), so its checks still apply.

## Needs

- `franka-digital-twin` next to this repo, with the twin running.
- On the robot PC: `fr3twin start --cameras` (add `--live` to move the real arm).
