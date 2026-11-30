# generic_ik

Inverse kinematics for any serial arm, straight from its URDF. Give it a robot description, a tip frame and a
target `x y z` (optionally an orientation), and it returns joint angles.

It is a single file, [`generic_ik.py`](generic_ik.py), usable as a command-line tool or as a Python library. It
uses the same damped-least-squares solver as `quest_ik_node.py`, without any Quest or LeRobot parts, and adds
random restarts so one-shot solves don't depend on a good starting guess.

> **Status:** written but not yet run against a real robot. Run `python generic_ik.py --selftest` first (see
> [Self-test](#self-test)).

## Install

```bash
pip install numpy pin          # `pin` is the PyPI name of Pinocchio
# or, on Ubuntu 22.04 with ROS 2 Humble:
sudo apt install ros-humble-pinocchio
```

`rclpy` is only needed if you read the robot description from a ROS topic. `xacro` is only needed for `.xacro`
files.

## Quick start

```bash
# 1. See what is in the robot: joints with limits, and the frames you can use as --base / --tip
python generic_ik.py --urdf arm.urdf --list

# 2. Solve for a position (orientation left free)
python generic_ik.py --urdf arm.urdf --tip tool0 --xyz 0.4 0.1 0.3

# 3. Solve for a full pose (roll pitch yaw in radians)
python generic_ik.py --urdf arm.urdf --tip tool0 --xyz 0.4 0.1 0.3 --rpy 3.14 0 0

# 4. Read the description from the running robot and seed from its current joint state
python generic_ik.py --tip link_eef --base link_base --xyz 0.4 0 0.3 --seed-from-joint-states
```

Example output:

```
chain link_base -> link_eef  (7 joints)
converged  iterations=41  restarts=0
position error 0.012 mm, orientation error free

joint                              rad       deg
joint1                          0.1234      7.07
...
```

The exit code is `0` if the solver converged and `1` if not. On failure it still prints the closest attempt, so
check the exit code or the `success` field before commanding hardware.

## Where the robot description comes from

| Source | How |
|---|---|
| URDF file | `--urdf path/to/arm.urdf` |
| Xacro file | `--urdf path/to/arm.urdf.xacro --xacro-args "dof:=7 add_gripper:=true"` (runs the `xacro` command) |
| ROS topic | omit `--urdf`; reads `/robot_description` by default, or set `--description-topic /ns/robot_description` |

In topic mode a ROS 2 environment must be sourced and `robot_state_publisher` must be running. The tool waits up to
`--timeout` seconds (default 10).

**Frames come from the URDF, not from TF.** A tip frame that is only defined in a launch file or a static
transform publisher will not be found. If you need a frame at the tool tip, add a fixed joint and link to the
xacro.

## How the chain is chosen

The chain is every movable joint between `--base` and `--tip`. `--base` defaults to the URDF's root link. All other
joints (gripper fingers, other branches, mimic joints) are locked at their neutral value and take no part in the
solve. Use `--joints j1 j2 ...` to give an explicit joint order instead.

Joint limits come from the URDF. Continuous joints (no limits) are not supported, and the tool says so if it meets
one.

## Command-line reference

| Option | Meaning |
|---|---|
| `--urdf PATH` | URDF or xacro file. Without it, the description topic is used. |
| `--xacro-args "..."` | Extra arguments passed to `xacro`. |
| `--description-topic T` | Robot description topic (default `/robot_description`). |
| `--tip FRAME` | Tip / end-effector frame. Required for solving. |
| `--base FRAME` | Base frame. Default: the URDF root link. Targets are expressed in this frame. |
| `--joints J...` | Explicit joint list instead of auto-detecting the chain. |
| `--xyz X Y Z` | Target position in metres, in the base frame. Required for solving. |
| `--rpy R P Y` | Target orientation in radians, in the base frame. Omit to leave the orientation free. |
| `--seed Q...` | Starting joint angles in chain order (also the preferred posture). |
| `--seed-from-joint-states [T]` | Use one `JointState` message as the seed (default topic `/joint_states`). |
| `--restarts N` | Random restarts if the seed fails (default 10). |
| `--max-iter N` | Iterations per attempt (default 300). |
| `--tol-pos M` | Position tolerance in metres (default `1e-4`). |
| `--tol-ori R` | Orientation tolerance in radians (default `1e-3`). |
| `--timeout S` | Seconds to wait for ROS topics (default 10). |
| `--json` | Print the result as JSON. |
| `--list` | List joints and frames, then exit. |
| `--selftest` | Run the built-in round-trip test, then exit. |

`--rpy` uses fixed-axis roll-pitch-yaw (`R = Rz(yaw) · Ry(pitch) · Rx(roll)`), the same convention as ROS.

JSON output:

```json
{
  "success": true,
  "joints": {"joint1": 0.1234, "joint2": -0.5},
  "pos_error_m": 1.2e-05,
  "ori_error_rad": null,
  "iterations": 41,
  "restarts_used": 0
}
```

## Library use

```python
from generic_ik import ChainIK

ik = ChainIK(open("arm.urdf").read(), tip="tool0", base="base_link")
print(ik.joint_names)                        # the detected chain, in order

res = ik.solve([0.4, 0.1, 0.3], seed=current_q)             # position only
res = ik.solve([0.4, 0.1, 0.3], rpy=[3.14, 0, 0], seed=q)   # full pose

if res.success:
    send(res.q)                              # numpy array in ik.joint_names order
print(res.as_dict())

T = ik.fk(res.q)                             # forward kinematics: tip pose in the base frame (pin.SE3)
```

`solve()` arguments beyond the CLI options, with their defaults:

| Argument | Default | Meaning |
|---|---|---|
| `damping` | `0.03` | Damping of the pseudo-inverse. Larger is more stable near singularities but slower to converge. |
| `orient_weight` | `0.5` | Weight of orientation error relative to position error. |
| `step_limit` | `0.2` | Largest joint change per iteration (rad). |
| `null_gain` | `0.1` | Pull toward the seed posture in the null space, for redundant arms. |
| `rng_seed` | `0` | Seed for the random restarts, so results are repeatable. |

`IKResult` fields: `success`, `joint_names`, `q`, `pos_error_m`, `ori_error_rad` (`None` in position-only mode),
`iterations`, `restarts_used`, and `as_dict()`.

## How it works

1. Load the URDF into Pinocchio and keep only the chain joints from base to tip.
2. Starting from the seed (or a point near mid-range if there is none), iterate damped-least-squares steps: the
   position (and optionally orientation) error is mapped through the Jacobian pseudo-inverse, with the step size
   limited and the joints clamped to their limits.
3. For arms with spare degrees of freedom, a small null-space term keeps the solution close to the seed posture.
4. If the attempt doesn't converge, try random starting points inside the joint limits, up to `--restarts`. The
   first success is returned. If none succeed, the closest attempt is returned with `success = false`.

Because it starts near the seed, a redundant arm lands on the solution closest to its current posture, which is
usually what you want for motion.

## Self-test

```bash
python generic_ik.py --selftest
```

Builds a 6-DoF arm in code, picks 20 random reachable poses using forward kinematics, and checks that IK recovers
a solution for each, once for position-only and once for full pose. It prints how many were solved. Use it to
confirm the install before trying a real robot.

## Troubleshooting

| Symptom | Likely cause and fix |
|---|---|
| `tip frame '...' not found` | The frame name is wrong or only exists in TF. Run `--list` and pick one of the frames it prints. |
| `'...' is not a descendant of '...'` | `--base` and `--tip` are on different branches. Check them with `--list`. |
| `nothing on '/robot_description'` | `robot_state_publisher` isn't running, or the topic is namespaced. Use `--description-topic`, or pass `--urdf`. |
| `chain contains continuous ... joints` | Give those joints finite limits in the URDF. |
| Not converging | The target may be unreachable or outside the joint limits. Check the units (metres, radians) and the frame (targets are in the base frame). On a 6-DoF arm, a full-pose target is much harder to hit than a position-only one. Try more `--restarts` or a different `--seed`. |
| Solution is far from the current posture | Pass the current joint angles as the seed (`--seed-from-joint-states`). |
| `xacro: command not found` | Install `ros-humble-xacro` or pre-generate the URDF and pass `--urdf file.urdf`. |

## Limitations

- No collision checking. It finds a pose, not a safe path.
- No trajectory or velocity handling. It is a one-shot pose solver.
- Serial chains only, and no continuous joints.
- Joint limits are taken from the URDF as given, with no safety margin, so a solution can sit exactly on a limit.
  Add your own margin before sending commands to hardware.