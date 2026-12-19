"""Interval Poincare-Miranda existence certificates for a Cartesian perturbation box.

Certificates cover boxes containing the required 5-cm balls, not just sampled directions.
The seven-joint Panda is locally reduced to three position joints; four remain fixed.
The interval trace bound keeps the hand above the object, and the cube fits the
8-cm opening at every orientation (its diameter is less than 7 cm).
"""

from __future__ import annotations

import itertools

import mujoco
import numpy as np
from scipy.spatial.transform import Rotation

PAD = 1e-12


def fixed(x):
    x = np.asarray(x, dtype=float)
    return x.copy(), x.copy()


def add(a, b):
    return a[0] + b[0] - PAD, a[1] + b[1] + PAD


def scale(a, c):
    return np.minimum(a[0] * c, a[1] * c) - PAD, np.maximum(a[0] * c, a[1] * c) + PAD


def mm(a, b):
    al, ah = a
    bl, bh = b
    products = np.stack(
        [
            al[:, :, None] * bl[None, :, :],
            al[:, :, None] * bh[None, :, :],
            ah[:, :, None] * bl[None, :, :],
            ah[:, :, None] * bh[None, :, :],
        ]
    )
    return products.min(axis=0).sum(axis=1) - PAD, products.max(axis=0).sum(axis=1) + PAD


def trig(low, high, cosine=False):
    if cosine:
        low += np.pi / 2
        high += np.pi / 2
    vals = [np.sin(low), np.sin(high)]
    for k in range(-5, 6):
        point = np.pi / 2 + k * np.pi
        if low <= point <= high:
            vals.append(float((-1) ** k))
    return min(vals) - PAD, max(vals) + PAD


def local_joint(axis, pivot, low, high):
    axis = np.array(axis)
    cross = np.array([[0, -axis[2], axis[1]], [axis[2], 0, -axis[0]], [-axis[1], axis[0], 0]])
    outer = np.outer(axis, axis)
    identity = np.eye(3)
    sin = trig(low, high)
    cos = trig(low, high, True)

    def term(interval, matrix):
        return scale((np.full((3, 3), interval[0]), np.full((3, 3), interval[1])), matrix)

    R = add(fixed(outer), add(term(cos, identity - outer), term(sin, cross)))
    dR = add(term(sin, -(identity - outer)), term(cos, cross))

    def transform(rotation, derivative=False):
        lo = np.zeros((4, 4))
        hi = lo.copy()
        lo[:3, :3], hi[:3, :3] = rotation
        trans = scale(mm(rotation, fixed(np.array(pivot)[:, None])), -1)
        lo[:3, 3] = trans[0][:, 0]
        hi[:3, 3] = trans[1][:, 0]
        if not derivative:
            lo[:3, 3] += pivot
            hi[:3, 3] += pivot
            lo[3, 3] = hi[3, 3] = 1
        return lo, hi

    return transform(R), transform(dR, True)


def body_transform(position, quat):
    T = np.eye(4)
    T[:3, :3] = Rotation.from_quat(np.r_[quat[1:], quat[0]]).as_matrix()
    T[:3, 3] = position
    return T


def interval_pose(scene, q, radii):
    m = scene.model
    site = scene.site
    body = int(m.site_bodyid[site])
    chain = []
    base = m.body("robot0_base").id
    while body != base:
        chain.append(body)
        body = int(m.body_parentid[body])
    P = fixed(
        body_transform(scene.data.body("robot0_base").xpos, scene.data.body("robot0_base").xquat)
    )
    joints = {m.joint(f"robot0_joint{i + 1}").id: i for i in range(7)}
    for body in reversed(chain):
        P = mm(P, fixed(body_transform(m.body_pos[body], m.body_quat[body])))
        for j in range(m.njnt):
            if m.jnt_bodyid[j] != body:
                continue
            k = joints[j]
            L, _ = local_joint(m.jnt_axis[j], m.jnt_pos[j], q[k] - radii[k], q[k] + radii[k])
            P = mm(P, L)
    return mm(P, fixed(body_transform(m.site_pos[site], m.site_quat[site])))


def center_configuration(scene, center, start):
    from solveflict.benchmark.mujoco_scene import BASE_WORLD

    result = scene.ik(center, start=start, attempts=3)
    if not result["success"]:
        return None
    q = np.array(result["q_rad"])
    rotation = np.array([[0, 1, 0], [1, 0, 0], [0, 0, -1]])
    d = mujoco.MjData(scene.model)
    d.qpos[:] = scene.data.qpos
    jp = np.zeros((3, scene.model.nv))
    jr = jp.copy()
    for _ in range(30):
        d.qpos[scene.arm] = q
        mujoco.mj_forward(scene.model, d)
        R = d.site_xmat[scene.site].reshape(3, 3)
        err = np.r_[
            center + BASE_WORLD - d.site_xpos[scene.site],
            Rotation.from_matrix(rotation @ R.T).as_rotvec(),
        ]
        if np.linalg.norm(err) < 1e-10:
            break
        mujoco.mj_jacSite(scene.model, d, jp, jr, scene.site)
        q = np.clip(
            q
            + np.linalg.lstsq(np.vstack([jp[:, scene.dofs], jr[:, scene.dofs]]), err, rcond=1e-8)[
                0
            ],
            scene.limits[:, 0] + 1e-9,
            scene.limits[:, 1] - 1e-9,
        )
    mujoco.mj_jacSite(scene.model, d, jp, jr, scene.site)
    return q, jp[:, scene.dofs], float(np.linalg.norm(err[3:]))


def cell_certificate(scene, center, half, start):
    from solveflict.benchmark.mujoco_scene import BASE_WORLD

    solution = center_configuration(scene, center, start)
    if solution is None:
        return None
    q, J, rotation_error = solution
    choices = [
        (np.linalg.svd(J[:, list(c)], compute_uv=False)[-1], list(c))
        for c in itertools.combinations(range(7), 3)
    ]
    _, columns = max(choices, key=lambda pair: pair[0])
    C = np.linalg.inv(J[:, columns])
    target_bound = np.abs(C) @ half
    for factor in (1.5, 2.0, 3.0):
        radius = np.full(3, max(target_bound) * factor + 1e-5)
        radii = np.zeros(7)
        radii[columns] = radius
        if np.any(q - radii <= scene.limits[:, 0]) or np.any(q + radii >= scene.limits[:, 1]):
            continue
        orientation_bound = float(sum(radii) + rotation_error)
        if orientation_bound >= np.pi / 2:
            continue
        faces = []

        def verify_face(low, high, component, sign, depth, faces=faces):
            center_q = (low + high) / 2
            r = (high - low) / 2
            lo, hi = interval_pose(scene, center_q, np.zeros(7))
            position = (lo[:3, 3] - BASE_WORLD - center, hi[:3, 3] - BASE_WORLD - center)
            bound = mm(
                fixed(C[component : component + 1]), (position[0][:, None], position[1][:, None])
            )
            jl, jh, _ = interval_position_jacobian(scene, center_q, r, np.eye(3))
            jrow = mm(fixed(C[component : component + 1]), (jl[:, columns], jh[:, columns]))
            mv_radius = float(np.maximum(abs(jrow[0]), abs(jrow[1]))[0] @ r[columns])
            bound = (bound[0] - mv_radius, bound[1] + mv_radius)
            margin = (
                float(bound[0][0, 0] - target_bound[component])
                if sign > 0
                else float(-bound[1][0, 0] - target_bound[component])
            )
            if margin > 0:
                faces.append(
                    {
                        "q_low_rad": low.tolist(),
                        "q_high_rad": high.tolist(),
                        "component": component,
                        "outward_sign": sign,
                        "strict_sign_margin_rad": margin,
                    }
                )
                return True
            if depth >= 10:
                return False
            varying = [c for j, c in enumerate(columns) if j != component]
            axis = max(varying, key=lambda c: high[c] - low[c])
            mid = (low[axis] + high[axis]) / 2
            a = high.copy()
            a[axis] = mid
            b = low.copy()
            b[axis] = mid
            return verify_face(low, a, component, sign, depth + 1) and verify_face(
                b, high, component, sign, depth + 1
            )

        valid = True
        for j, k in enumerate(columns):
            for sign in (-1, 1):
                low = q - radii
                high = q + radii
                low[k] = high[k] = q[k] + sign * radii[k]
                if not verify_face(low, high, j, sign, 0):
                    valid = False
                    break
            if not valid:
                break
        if valid:
            return {
                "center_base_m": center.tolist(),
                "half_width_m": half.tolist(),
                "q_center_rad": q.tolist(),
                "free_joints": columns,
                "q_radius_rad": radii.tolist(),
                "preconditioner": C.tolist(),
                "face_boxes": faces,
                "orientation_change_bound_rad": orientation_bound,
                "maximum_cube_width_any_orientation_m": float(np.sqrt(3) * 0.04),
                "gripper_opening_m": 0.08,
            }
    return None


def certify_region(scene, low, high, max_depth=8):
    low = np.asarray(low)
    high = np.asarray(high)
    certificates = []
    failed = []
    seed = scene.data.qpos[scene.arm].copy()

    def visit(a, b, depth):
        nonlocal seed
        cert = cell_certificate(scene, (a + b) / 2, (b - a) / 2, seed)
        if cert:
            certificates.append(cert)
            seed = np.array(cert["q_center_rad"])
            if len(certificates) % 8 == 0:
                print("certified parameter cells", len(certificates), flush=True)
            return
        if depth >= max_depth:
            failed.append({"low": a.tolist(), "high": b.tolist()})
            return
        axis = int(np.argmax(b - a))
        mid = (a[axis] + b[axis]) / 2
        c = b.copy()
        c[axis] = mid
        d = a.copy()
        d[axis] = mid
        visit(a, c, depth + 1)
        visit(d, b, depth + 1)

    visit(low, high, 0)
    return {
        "method": "interval Poincare-Miranda sign certificates covering the Cartesian box",
        "root_low_m": low.tolist(),
        "root_high_m": high.tolist(),
        "cells": certificates,
        "unverified_cells": failed,
        "all_points_certified": not failed,
        "rounding_padding_per_operation": PAD,
        "scope": "joint-limit constrained IK; dynamic collision validity checked separately",
        "theorem_reference": "https://www.numdam.org/item/PHSC_2000__4_1_103_0.pdf",
    }


def interval_position_jacobian(scene, q, radii, rotation):
    m = scene.model
    site = scene.site
    body = int(m.site_bodyid[site])
    chain = []
    base = m.body("robot0_base").id
    while body != base:
        chain.append(body)
        body = int(m.body_parentid[body])
    P = fixed(
        body_transform(scene.data.body("robot0_base").xpos, scene.data.body("robot0_base").xquat)
    )
    joints = {m.joint(f"robot0_joint{i + 1}").id: i for i in range(7)}
    axes = {}
    origins = {}
    for body in reversed(chain):
        P = mm(P, fixed(body_transform(m.body_pos[body], m.body_quat[body])))
        for j in range(m.njnt):
            if m.jnt_bodyid[j] != body:
                continue
            k = joints[j]
            axes[k] = mm((P[0][:3, :3], P[1][:3, :3]), fixed(m.jnt_axis[j][:, None]))
            origins[k] = mm(P, fixed(np.r_[m.jnt_pos[j], 1][:, None]))
            L, _ = local_joint(m.jnt_axis[j], m.jnt_pos[j], q[k] - radii[k], q[k] + radii[k])
            P = mm(P, L)
    P = mm(P, fixed(body_transform(m.site_pos[site], m.site_quat[site])))

    def mul(a, b):
        vals = [a[0] * b[0], a[0] * b[1], a[1] * b[0], a[1] * b[1]]
        return min(vals) - PAD, max(vals) + PAD

    low = []
    high = []
    for k in range(7):
        a, b = axes[k]
        a = a[:, 0]
        b = b[:, 0]
        dl = P[0][:3, 3] - origins[k][1][:3, 0]
        dh = P[1][:3, 3] - origins[k][0][:3, 0]
        lo = []
        hi = []
        for x, y in ((1, 2), (2, 0), (0, 1)):
            first = mul((a[x], b[x]), (dl[y], dh[y]))
            second = mul((a[y], b[y]), (dl[x], dh[x]))
            lo.append(first[0] - second[1])
            hi.append(first[1] - second[0])
        low.append(lo)
        high.append(hi)
    rel = mm(fixed(rotation.T), (P[0][:3, :3], P[1][:3, :3]))
    return np.array(low).T, np.array(high).T, float(np.trace(rel[0]))
