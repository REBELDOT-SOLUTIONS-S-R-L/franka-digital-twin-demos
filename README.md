# FR3 digital twin demos

Demos built on [franka-digital-twin](https://github.com/REBELDOT-SOLUTIONS-S-R-L/franka-digital-twin):
the twin provides the Isaac Sim scene, the mirrored robot, the cameras and the checked commander that
moves the real arm. Demos draw what they see in the twin on `/twin/objects`. Clone both next to each other:

```
IsaacTasks/
  franka-digital-twin/
  franka-digital-twin-demos/
```

| Demo | What it does |
|---|---|
| [fr3-ball-place](fr3-ball-place) | finds the yellow ball and the grey support on the table, places the ball on the support |
