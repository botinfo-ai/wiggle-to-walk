# What did the learner learn about its body? Runs a learner (selfmodel_walk.py with the
# simulator's trunk pose, or selfmodel_imu.py with the IMU env) only up to the end of its identification (cut just
# before its trot), then scores, against the hidden wiring and the simulator's own kinematics:
#  1) hip+knee pairs right (all 4 legs);
#  2) foot points: the learner's estimate of each foot's position relative to its trunk vs the true contact point (cm);
#  3) FOOT CONTROL: for each leg, the learner's own map turns "move this foot 2 cm forward" and "2 cm up"
#     into joint changes on its scrambled channels; we apply them to the true joints (trunk held fixed, kinematics only)
#     and measure where the true foot went: direction error (deg) and size (actual / commanded);
#  4) the same for an ORACLE map (the true leg Jacobian), the ceiling for a hip+knee-only foot map.
# usage: python idfoot.py walk|imu BODY SEED0 SEED1  -> one JSON line per wiring
import json, os, sys
import numpy as np
import mujoco
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import env_any as E
import env_imu as EI

LEARNER = {"walk": "selfmodel_walk.py", "imu": "selfmodel_imu.py"}
CUT = "    # ---- 4) foot-space trot + small search\n"


class IDR(BaseException):
    pass


def cut_learner(name):
    src = open(os.path.join(HERE, LEARNER[name])).read()
    assert src.count(CUT) == 1
    return src.replace(CUT, "    raise IDR(legs, B, J, hk_idx)\n" + CUT)


def foot_geoms(m):
    feet, _ = E.feet_of(m)
    calf = {}
    for L in range(4):
        jid = m.actuator_trnid[3 * L + 2, 0]
        calf[int(m.jnt_bodyid[jid])] = L
    out = {}
    for g in feet:
        b = int(m.geom_bodyid[g])
        while b and b not in calf:
            b = int(m.body_parentid[b])
        if b in calf:
            out[calf[b]] = g
    assert len(out) == 4, out
    return out


def foot_point(m, d, g):
    p = d.geom_xpos[g].copy()
    if m.geom_type[g] == mujoco.mjtGeom.mjGEOM_SPHERE:
        p[2] -= m.geom_size[g][0]
    return p


def ang(a, b):
    c = np.dot(a, b) / max(np.linalg.norm(a) * np.linalg.norm(b), 1e-12)
    return float(np.degrees(np.arccos(np.clip(c, -1, 1))))


def main(variant, body, s0, s1):
    src = cut_learner(variant)
    m = E.load(body)
    d = mujoco.MjData(m)
    FG = foot_geoms(m)
    key = m.key_qpos[0].copy()
    d.qpos[:] = key
    mujoco.mj_kinematics(m, d)
    trunk0 = d.qpos[0:3].copy()
    f_true = {L: foot_point(m, d, FG[L]) - trunk0 for L in range(4)}

    def foot_after(dq_true, L):
        d.qpos[:] = key
        d.qpos[7:19] += dq_true
        mujoco.mj_kinematics(m, d)
        return foot_point(m, d, FG[L]) - d.qpos[0:3]

    # oracle: true 3x2 Jacobian of each foot wrt its hip+knee joints at home (finite differences), inverse on (x, z)
    oracle = {}
    for L in range(4):
        Jt = np.zeros((3, 2))
        for c, j in enumerate((3 * L + 1, 3 * L + 2)):
            e = np.zeros(12)
            e[j] = 1e-4
            Jt[:, c] = (foot_after(e, L) - f_true[L]) / 1e-4
        oracle[L] = np.linalg.inv(Jt[[0, 2], :])     # joint change per (dx, dz)
    cmds = {"x": np.array([.02, 0., 0.]), "z": np.array([0., 0., .02])}
    for seed in range(s0, s1):
        P, S, C = E.wiring(seed)
        env, rec = (EI.make_env(body, scramble=seed) if variant == "imu" else E.make_env(body, scramble=seed))
        ns = {"IDR": IDR, "__name__": "learner"}
        exec(compile(src, LEARNER[variant], "exec"), ns)
        got = None
        try:
            ns["learn"](env, seed)
        except IDR as e:
            got = e.args
        except E.Done:
            got = None
        row = {"variant": variant, "body": body, "seed": seed, "used_s": round(rec["used_s"], 3)}
        if got is None:
            row["identified"] = False
            print(json.dumps(row))
            continue
        legs, B, J, hk_idx = got
        pairs = [len({int(P[j]) // 3 for j in l["hk"]}) == 1 and all(P[j] % 3 for j in l["hk"]) for l in legs]
        row["hip_knee_pairs_right"] = int(sum(pairs))
        ferr, fc, oc = [], [], []
        for l, ok in zip(legs, pairs):
            if not ok:
                continue
            L = int(P[l["hk"][0]]) // 3
            ferr.append(float(np.linalg.norm(np.asarray(l["f"]) - f_true[L])) * 100)
            for name, cvec in cmds.items():
                dq_obs = np.zeros(12)
                dq_obs[l["hk"]] = J[l["hk"], 0] * cvec[0] + J[l["hk"], 1] * cvec[2]
                dq_true = np.zeros(12)
                dq_true[P] = S * dq_obs
                a = foot_after(dq_true, L) - f_true[L]
                fc.append((name, ang(a, cvec), float(np.linalg.norm(a) / .02)))
                dqo = np.zeros(12)
                dqo[[3 * L + 1, 3 * L + 2]] = oracle[L] @ cvec[[0, 2]]
                a2 = foot_after(dqo, L) - f_true[L]
                oc.append((name, ang(a2, cvec), float(np.linalg.norm(a2) / .02)))
        row["foot_err_cm"] = [round(v, 2) for v in ferr]
        row["foot_ctrl"] = [(n, round(a, 1), round(r, 2)) for n, a, r in fc]
        row["oracle_ctrl"] = [(n, round(a, 1), round(r, 2)) for n, a, r in oc]
        row["true_height_m"] = round(float(-np.mean([f_true[L][2] for L in range(4)])), 4)
        row["est_height_m"] = round(float(-np.mean([l["f"][2] for l in legs])), 4)
        print(json.dumps(row), flush=True)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4]))
