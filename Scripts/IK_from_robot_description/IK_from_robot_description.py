#!/usr/bin/env python3
"""
generic_ik.py - position (optionally pose) IK for any serial arm, straight from its URDF.

Give it a URDF (file, .xacro, or the /robot_description topic), a base frame and a tip frame, and a target
x, y, z (plus optional roll, pitch, yaw). It returns joint angles. Same damped-least-squares solver as
quest_ik_node.py, but with no Quest/LeRobot parts and with random restarts for one-shot solves.

Needs: numpy and pinocchio (`pip install pin` or `sudo apt install ros-humble-pinocchio`).
rclpy is only imported if you read the robot description from a topic.

CLI examples
    python generic_ik.py --urdf arm.urdf --list                               # joints and frames, to find the tip
    python generic_ik.py --urdf arm.urdf --tip tool0 --xyz 0.4 0.1 0.3        # position only (orientation free)
    python generic_ik.py --urdf arm.urdf --tip tool0 --xyz 0.4 0.1 0.3 --rpy 3.14 0 0
    python generic_ik.py --tip link_eef --base link_base --xyz 0.4 0 0.3 --seed-from-joint-states
    python generic_ik.py --urdf arm.urdf.xacro --xacro-args "dof:=7" --tip tool0 --xyz 0.4 0 0.3 --json
    python generic_ik.py --selftest                                           # FK -> IK round trip on a built-in arm

Library use
    from generic_ik import ChainIK
    ik = ChainIK(open("arm.urdf").read(), tip="tool0", base="base_link")
    res = ik.solve([0.4, 0.1, 0.3], seed=current_q)       # res.success, res.q, res.joint_names, res.as_dict()

Notes
    * Targets are in the base frame you pick (default: the URDF's root link), in metres and radians.
    * The chain is every movable joint between base and tip; all other joints (gripper fingers, other
      branches) are locked at their neutral value.
    * Limits come from the URDF. Continuous joints are not supported (the tool tells you if it meets one).
    * No collision checking and no joint-velocity/trajectory logic: this is a pure pose solver.
    * Redundant arms (7 DoF, or position-only on 6 DoF) land on the solution closest to the seed.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from dataclasses import dataclass

import numpy as np
import pinocchio as pin


# ----------------------------------------------------------------------------- result type
@dataclass
class IKResult:
    success: bool
    joint_names: list[str]
    q: np.ndarray
    pos_error_m: float
    ori_error_rad: float | None
    iterations: int
    restarts_used: int

    def as_dict(self) -> dict:
        return {
            "success": bool(self.success),
            "joints": {n: float(v) for n, v in zip(self.joint_names, self.q)},
            "pos_error_m": float(self.pos_error_m),
            "ori_error_rad": None if self.ori_error_rad is None else float(self.ori_error_rad),
            "iterations": int(self.iterations),
            "restarts_used": int(self.restarts_used),
        }


def _frame_joint(frame) -> int:
    """Parent joint id of a frame (attribute name differs between Pinocchio 2.x and 3.x)."""
    for attr in ("parentJoint", "parent"):
        if hasattr(frame, attr):
            return int(getattr(frame, attr))
    raise AttributeError("cannot read the parent joint of a Pinocchio frame")


# ----------------------------------------------------------------------------- solver
class ChainIK:
    def __init__(self, urdf_xml: str, tip: str, base: str | None = None, joints: list[str] | None = None):
        full = pin.buildModelFromXML(urdf_xml)
        if not full.existFrame(tip):
            raise ValueError(f"tip frame '{tip}' not found. Use --list to see the available frames.")
        if base is None:
            base = next((f.name for f in full.frames if f.type == pin.FrameType.BODY), None)
            if base is None:
                raise ValueError("could not find a root link; pass base= explicitly")
        elif not full.existFrame(base):
            raise ValueError(f"base frame '{base}' not found. Use --list to see the available frames.")

        if joints is None:
            chain = self._chain_joints(full, base, tip)
        else:
            for j in joints:
                if not full.existJointName(j):
                    raise ValueError(f"joint '{j}' not found in the URDF")
            chain = [full.getJointId(j) for j in joints]
        keep = set(chain)
        lock = [j for j in range(1, full.njoints) if j not in keep]
        model = pin.buildReducedModel(full, lock, pin.neutral(full))
        if model.nq != model.nv:
            raise ValueError(
                "the chain contains continuous (or planar/spherical) joints, which this tool does not support. "
                "Give those joints finite limits in the URDF."
            )
        self.model = model
        self.data = model.createData()
        self.base, self.tip = base, tip
        self.joint_names = [full.names[j] for j in chain]
        self.q_idx = [model.joints[model.getJointId(n)].idx_q for n in self.joint_names]
        self.v_idx = [model.joints[model.getJointId(n)].idx_v for n in self.joint_names]
        self.lo = np.array(model.lowerPositionLimit)[self.q_idx]
        self.hi = np.array(model.upperPositionLimit)[self.q_idx]
        self.tip_fid = model.getFrameId(tip)
        pin.framesForwardKinematics(model, self.data, pin.neutral(model))
        self.base_inv = self.data.oMf[model.getFrameId(base)].inverse()

    @property
    def n(self) -> int:
        return len(self.joint_names)

    @staticmethod
    def _chain_joints(model, base: str, tip: str) -> list[int]:
        tip_j = _frame_joint(model.frames[model.getFrameId(tip)])
        base_j = _frame_joint(model.frames[model.getFrameId(base)])
        chain, j = [], tip_j
        while j != base_j and j != 0:
            chain.append(j)
            j = model.parents[j]
        if j != base_j:
            raise ValueError(f"'{tip}' is not a descendant of '{base}'")
        if not chain:
            raise ValueError(f"no movable joints between '{base}' and '{tip}'")
        return chain[::-1]

    # -- kinematics
    def _q_full(self, q) -> np.ndarray:
        qq = pin.neutral(self.model)
        qq[self.q_idx] = q
        return qq

    def fk(self, q) -> pin.SE3:
        """Tip pose in the base frame."""
        pin.framesForwardKinematics(self.model, self.data, self._q_full(q))
        return self.base_inv * self.data.oMf[self.tip_fid]

    def _kin(self, q):
        qq = self._q_full(q)
        pin.computeJointJacobians(self.model, self.data, qq)
        pin.updateFramePlacements(self.model, self.data)
        T = self.base_inv * self.data.oMf[self.tip_fid]
        J = pin.getFrameJacobian(self.model, self.data, self.tip_fid, pin.ReferenceFrame.LOCAL)
        return T, np.array(J)[:, self.v_idx]

    # -- one damped-least-squares run
    def _attempt(self, q0, T_t, use_ori, tol_pos, tol_ori, max_iter, damping, orient_w, step_limit, null_gain):
        q = np.clip(q0, self.lo, self.hi)
        q_ref = q.copy()
        eye_n = np.eye(self.n)
        for it in range(1, max_iter + 1):
            T, J = self._kin(q)
            R = np.array(T.rotation)
            e_pos = R.T @ (np.array(T_t.translation) - np.array(T.translation))  # in the tip frame
            if use_ori:
                e_ori = np.array(pin.log3(R.T @ np.array(T_t.rotation)))
                err = np.concatenate([e_pos, orient_w * e_ori])
                Jt = J.copy()
                Jt[3:] *= orient_w
            else:
                e_ori, err, Jt = None, e_pos, J[:3]
            if np.linalg.norm(e_pos) < tol_pos and (not use_ori or np.linalg.norm(e_ori) < tol_ori):
                return q, it, True
            Jp = Jt.T @ np.linalg.inv(Jt @ Jt.T + damping**2 * np.eye(Jt.shape[0]))
            dq = Jp @ err + (eye_n - Jp @ Jt) @ (null_gain * (q_ref - q))
            if not np.all(np.isfinite(dq)):
                break
            mx = float(np.max(np.abs(dq)))
            if mx > step_limit:
                dq *= step_limit / mx
            q = np.clip(q + dq, self.lo, self.hi)
        return q, max_iter, False

    def _errors(self, q, T_t, use_ori):
        T = self.fk(q)
        pos = float(np.linalg.norm(np.array(T_t.translation) - np.array(T.translation)))
        ori = None
        if use_ori:
            ori = float(np.linalg.norm(pin.log3(np.array(T.rotation).T @ np.array(T_t.rotation))))
        return pos, ori

    def solve(
        self,
        xyz,
        rpy=None,
        seed=None,
        restarts: int = 10,
        tol_pos: float = 1e-4,
        tol_ori: float = 1e-3,
        max_iter: int = 300,
        damping: float = 0.03,
        orient_weight: float = 0.5,
        step_limit: float = 0.2,
        null_gain: float = 0.1,
        rng_seed: int = 0,
    ) -> IKResult:
        """
        xyz: target position in the base frame [m]. rpy: optional target orientation [rad] in the base frame;
        if None the orientation is left free. seed: starting joints (also the preferred posture). If the seed
        fails, up to `restarts` random starts inside the joint limits are tried. Returns the first success,
        otherwise the closest attempt with success=False.
        """
        p_t = np.asarray(xyz, dtype=float).reshape(3)
        use_ori = rpy is not None
        R_t = np.array(pin.rpy.rpyToMatrix(*[float(x) for x in rpy])) if use_ori else np.eye(3)
        T_t = pin.SE3(R_t, p_t)

        rng = np.random.default_rng(rng_seed)
        lo_s = np.where(np.isfinite(self.lo), self.lo, -np.pi)
        hi_s = np.where(np.isfinite(self.hi), self.hi, np.pi)
        if seed is not None:
            seed = np.asarray(seed, dtype=float).reshape(-1)
            if seed.size != self.n:
                raise ValueError(f"seed has {seed.size} values, the chain has {self.n} joints: {self.joint_names}")
            starts = [seed]
        else:
            # near mid-range but nudged off it: all-zero / mid-range poses are often singular
            starts = [0.5 * (lo_s + hi_s) + 0.05 * rng.standard_normal(self.n)]
        starts += [rng.uniform(lo_s, hi_s) for _ in range(restarts)]

        best, best_score, total_it = None, np.inf, 0
        for k, q0 in enumerate(starts):
            q, it, ok = self._attempt(
                q0, T_t, use_ori, tol_pos, tol_ori, max_iter, damping, orient_weight, step_limit, null_gain
            )
            total_it += it
            pos, ori = self._errors(q, T_t, use_ori)
            res = IKResult(ok, list(self.joint_names), q, pos, ori, total_it, k)
            if ok:
                return res
            score = pos + (ori or 0.0)
            if score < best_score:
                best, best_score = res, score
        best.iterations = total_it
        best.restarts_used = len(starts) - 1
        return best


# ----------------------------------------------------------------------------- input helpers
def load_urdf(path: str, xacro_args: str = "") -> str:
    if path.endswith(".xacro") or path.endswith(".urdf.xacro"):
        out = subprocess.run(["xacro", path, *xacro_args.split()], check=True, capture_output=True, text=True)
        return out.stdout
    with open(path) as f:
        return f.read()


def fetch_from_ros(desc_topic: str | None, js_topic: str | None, timeout: float):
    """Read /robot_description (latched) and optionally one JointState message."""
    import rclpy
    from rclpy.node import Node
    from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy, qos_profile_sensor_data
    from sensor_msgs.msg import JointState
    from std_msgs.msg import String

    got: dict = {}
    rclpy.init()
    node = Node("generic_ik_cli")
    try:
        if desc_topic:
            latched = QoSProfile(
                depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL, reliability=ReliabilityPolicy.RELIABLE
            )
            node.create_subscription(String, desc_topic, lambda m: got.__setitem__("urdf", m.data), latched)
        if js_topic:
            node.create_subscription(
                JointState,
                js_topic,
                lambda m: got.__setitem__("js", dict(zip(m.name, m.position))),
                qos_profile_sensor_data,
            )
        t0 = time.monotonic()
        while time.monotonic() - t0 < timeout:
            if (not desc_topic or "urdf" in got) and (not js_topic or "js" in got):
                break
            rclpy.spin_once(node, timeout_sec=0.1)
    finally:
        node.destroy_node()
        rclpy.shutdown()
    if desc_topic and "urdf" not in got:
        raise TimeoutError(f"nothing on '{desc_topic}' within {timeout}s (is robot_state_publisher running?)")
    if js_topic and "js" not in got:
        raise TimeoutError(f"nothing on '{js_topic}' within {timeout}s")
    return got.get("urdf"), got.get("js")


def describe(urdf_xml: str) -> None:
    m = pin.buildModelFromXML(urdf_xml)
    print("Movable joints (name, parent joint, limits):")
    for j in range(1, m.njoints):
        lo, hi = m.lowerPositionLimit[m.joints[j].idx_q], m.upperPositionLimit[m.joints[j].idx_q]
        print(f"  {m.names[j]:<28} parent={m.names[m.parents[j]]:<22} [{lo:+.3f}, {hi:+.3f}]  {m.joints[j].shortname()}")
    print("\nFrames you can use as --base / --tip (links and fixed-joint frames):")
    for f in m.frames:
        if f.type in (pin.FrameType.BODY, pin.FrameType.OP_FRAME, pin.FrameType.FIXED_JOINT):
            print(f"  {f.name}")


# ----------------------------------------------------------------------------- self test
def _selftest_urdf() -> str:
    spec = [("z", (0, 0, 0.15)), ("y", (0, 0, 0.1)), ("y", (0.3, 0, 0)), ("x", (0.25, 0, 0)), ("y", (0.1, 0, 0)), ("x", (0.08, 0, 0))]
    axes = {"x": "1 0 0", "y": "0 1 0", "z": "0 0 1"}
    inertial = '<inertial><mass value="1"/><inertia ixx="0.01" ixy="0" ixz="0" iyy="0.01" iyz="0" izz="0.01"/></inertial>'
    names = ["base"] + [f"l{i}" for i in range(1, 7)]
    xml = ['<robot name="selftest">']
    xml += [f'<link name="{n}">{inertial}</link>' for n in names]
    for i, (ax, o) in enumerate(spec):
        xml.append(
            f'<joint name="j{i + 1}" type="revolute"><parent link="{names[i]}"/><child link="{names[i + 1]}"/>'
            f'<origin xyz="{o[0]} {o[1]} {o[2]}"/><axis xyz="{axes[ax]}"/>'
            f'<limit lower="-2.8" upper="2.8" effort="10" velocity="3"/></joint>'
        )
    xml.append(f'<link name="tool">{inertial}</link>')
    xml.append('<joint name="tool_fixed" type="fixed"><parent link="l6"/><child link="tool"/><origin xyz="0.1 0 0"/></joint>')
    xml.append("</robot>")
    return "".join(xml)


def selftest() -> int:
    ik = ChainIK(_selftest_urdf(), tip="tool", base="base")
    print(f"chain: {ik.joint_names}")
    rng = np.random.default_rng(1)
    trials = 20
    for label, use_ori in (("position only", False), ("full pose", True)):
        ok = 0
        for _ in range(trials):
            T = ik.fk(rng.uniform(-2.0, 2.0, ik.n))
            rpy = pin.rpy.matrixToRpy(np.array(T.rotation)) if use_ori else None
            ok += ik.solve(T.translation, rpy=rpy, seed=np.full(ik.n, 0.1)).success
        print(f"{label}: {ok}/{trials} reachable targets solved")
    return 0


# ----------------------------------------------------------------------------- CLI
def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Generic IK from a URDF or /robot_description.")
    src = ap.add_argument_group("robot description (default: the /robot_description topic)")
    src.add_argument("--urdf", help="path to a .urdf or .xacro file")
    src.add_argument("--xacro-args", default="", help='extra xacro arguments, e.g. "dof:=7 add_gripper:=true"')
    src.add_argument("--description-topic", default=None, help="robot description topic (default /robot_description)")
    ap.add_argument("--tip", help="tip / end-effector frame")
    ap.add_argument("--base", help="base frame (default: the URDF root link)")
    ap.add_argument("--joints", nargs="+", help="explicit joint order instead of auto-detecting the chain")
    ap.add_argument("--xyz", nargs=3, type=float, metavar=("X", "Y", "Z"), help="target position in the base frame [m]")
    ap.add_argument("--rpy", nargs=3, type=float, metavar=("R", "P", "Y"), help="target orientation [rad]; omit to leave it free")
    ap.add_argument("--seed", nargs="+", type=float, help="start joints in chain order [rad]")
    ap.add_argument("--seed-from-joint-states", nargs="?", const="/joint_states", metavar="TOPIC",
                    help="use one JointState message as the seed (default topic /joint_states)")
    ap.add_argument("--restarts", type=int, default=10)
    ap.add_argument("--max-iter", type=int, default=300)
    ap.add_argument("--tol-pos", type=float, default=1e-4, help="position tolerance [m]")
    ap.add_argument("--tol-ori", type=float, default=1e-3, help="orientation tolerance [rad]")
    ap.add_argument("--timeout", type=float, default=10.0, help="seconds to wait for ROS topics")
    ap.add_argument("--json", action="store_true", help="print the result as JSON")
    ap.add_argument("--list", action="store_true", help="list joints and frames, then exit")
    ap.add_argument("--selftest", action="store_true", help="FK -> IK round trip on a built-in 6-DoF arm")
    a = ap.parse_args(argv)

    if a.selftest:
        return selftest()

    js = None
    if a.urdf:
        xml = load_urdf(a.urdf, a.xacro_args)
        if a.seed_from_joint_states:
            _, js = fetch_from_ros(None, a.seed_from_joint_states, a.timeout)
    else:
        xml, js = fetch_from_ros(a.description_topic or "/robot_description", a.seed_from_joint_states, a.timeout)

    if a.list:
        describe(xml)
        return 0
    if not a.tip or not a.xyz:
        ap.error("--tip and --xyz are required (use --list to see the frames)")

    ik = ChainIK(xml, tip=a.tip, base=a.base, joints=a.joints)
    seed = a.seed
    if seed is None and js is not None:
        missing = [n for n in ik.joint_names if n not in js]
        if missing:
            print(f"warning: joints {missing} not in the JointState; ignoring it as a seed", file=sys.stderr)
        else:
            seed = [js[n] for n in ik.joint_names]

    res = ik.solve(a.xyz, rpy=a.rpy, seed=seed, restarts=a.restarts, tol_pos=a.tol_pos, tol_ori=a.tol_ori,
                   max_iter=a.max_iter)
    if a.json:
        print(json.dumps(res.as_dict(), indent=2))
    else:
        ori = "free" if res.ori_error_rad is None else f"{res.ori_error_rad:.4f} rad"
        print(f"chain {ik.base} -> {ik.tip}  ({ik.n} joints)")
        print(f"{'converged' if res.success else 'NOT converged (closest attempt)'}  "
              f"iterations={res.iterations}  restarts={res.restarts_used}")
        print(f"position error {res.pos_error_m * 1000:.3f} mm, orientation error {ori}\n")
        print(f"{'joint':<28}{'rad':>10}{'deg':>10}")
        for n, v in zip(res.joint_names, res.q):
            print(f"{n:<28}{v:>10.4f}{np.degrees(v):>10.2f}")
    return 0 if res.success else 1


if __name__ == "__main__":
    sys.exit(main())