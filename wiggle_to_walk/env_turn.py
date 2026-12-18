# env_any.py for walking to goals: the same bodies, wiring, conversions and episode() contract, with two changes: a try
# that walks 1 m no longer ends the run (nav_core.py and maze_core.py clear first_success_s before each try and set the
# longest try, T_MAX), and ANYmal C is listed (not used by the goal and wall runs). As in env_any.py:
#  - position actuators are turned into torque motors (gain 1, no bias) with ctrlrange = the model's own forcerange;
#  - feet = every geom touching the floor after 0.5 s holding home at kp 200; fall = trunk below 0.44 x home height or tilt > 72.5 deg.
import os
import mujoco
import numpy as np

MEN = os.environ.get("MENAGERIE", os.path.join(os.path.dirname(os.path.abspath(__file__)), "menagerie_98a70c5"))
BODIES = {"go2": "unitree_go2", "go1": "unitree_go1", "a1": "unitree_a1", "spot": "boston_dynamics_spot", "barkour": "google_barkour_vb",
          "anymal_c": "anybotics_anymal_c"}
# ANYmal C's scene.xml has no keyframe; we add the "standing" keyframe Menagerie publishes in anymal_c_mjx.xml (L251-254),
# on the full model (elliptic cone, default solver), since the MJX file's 1-iteration solver lets standing feet creep.
KEYS = {"anymal_c": [0.0, 0.0, 0.56, 1.0, 0.0, 0.0, 0.0, 0.0, 0.5235987755982988, -0.7853981, 0.0, 0.5235987755982988,
                     -0.7853981, 0.0, -0.5235987755982988, 0.7853981, 0.0, -0.5235987755982988, 0.7853981]}
BUDGET_S, T_MAX, X_GOAL = 1800.0, 4.0, 1.0
SALT = 20261211


class Done(BaseException):
    pass


def wiring(k):
    r = np.random.default_rng([SALT, int(k)])
    return r.permutation(12), r.choice([-1.0, 1.0], 12), r.uniform(-1.0, 1.0, 12)


def load(body):
    if body in KEYS:
        sp = mujoco.MjSpec.from_file(os.path.join(MEN, BODIES[body], "scene.xml"))
        sp.add_key(name="standing", qpos=KEYS[body])
        m = sp.compile()
    else:
        m = mujoco.MjModel.from_xml_path(os.path.join(MEN, BODIES[body], "scene.xml"))
    assert m.nq == 19 and m.nu == 12 and m.nkey >= 1, (body, m.nq, m.nu, m.nkey)
    jid = m.actuator_trnid[:, 0]
    assert list(m.jnt_qposadr[jid]) == list(range(7, 19)), "actuators must follow qpos order"
    if np.any(m.actuator_biastype != 0):                      # position servo -> torque motor
        fr = m.actuator_forcerange.copy()
        m.actuator_gaintype[:] = 0
        m.actuator_gainprm[:] = 0
        m.actuator_gainprm[:, 0] = 1.0
        m.actuator_biastype[:] = 0
        m.actuator_biasprm[:] = 0
        m.actuator_ctrlrange[:] = fr
        m.actuator_ctrllimited[:] = 1
    if abs(m.opt.timestep - 0.002) > 1e-12:
        m.opt.timestep = 0.002
    return m


def feet_of(m):
    d = mujoco.MjData(m)
    mujoco.mj_resetDataKeyframe(m, d, 0)
    home = m.key_qpos[0][7:19].copy()
    floor = 0
    found = set()
    for i in range(250):
        d.ctrl[:] = np.clip(200.0 * (home - d.qpos[7:19]) - 5.0 * d.qvel[6:18],
                            m.actuator_ctrlrange[:, 0], m.actuator_ctrlrange[:, 1])
        mujoco.mj_step(m, d)
    for c in d.contact[:d.ncon]:
        g = {c.geom1, c.geom2}
        if floor in g:
            found |= g - {floor}
    return found, float(d.qpos[2])


def make_env(body="go2", scramble=None, sub=1):
    m = load(body)
    d = mujoco.MjData(m)
    DT = m.opt.timestep
    m.opt.timestep = DT / sub
    lo, hi = m.actuator_ctrlrange[:, 0].copy(), m.actuator_ctrlrange[:, 1].copy()
    FLOOR = 0
    FEET, _ = feet_of(load(body))
    Z_FALL = 0.44 * float(m.key_qpos[0][2])
    TRUNK = 1
    P, S, C = (np.arange(12), np.ones(12), np.zeros(12)) if scramble is None else wiring(scramble)
    rec = {"used_s": 0.0, "episodes": 0, "first_success_s": None, "first_success_episode": None, "log": []}

    def episode(control, T=4.0):
        if rec["first_success_s"] is not None or rec["used_s"] >= BUDGET_S - 1e-9:
            raise Done()
        T = float(T)
        if not (0.0 < T <= T_MAX):
            raise ValueError("T must be in (0, 4]")
        T = min(T, BUDGET_S - rec["used_s"])
        mujoco.mj_resetDataKeyframe(m, d, 0)
        N = int(round(T / DT))
        out = {k: [] for k in ("t", "q", "dq", "quat", "gyro", "pos", "vel", "tau")}
        other, fell, steps, err = 0, False, 0, None
        for i in range(N):
            s = {"q": S * d.qpos[7:19][P] + C, "dq": S * d.qvel[6:18][P], "quat": d.qpos[3:7].copy(),
                 "gyro": d.qvel[3:6].copy(), "pos": d.qpos[0:3].copy(), "vel": d.qvel[0:3].copy()}
            try:
                r = control(i * DT, s)
                qd = np.asarray(r["q_des"], float).reshape(12)
                kp = np.broadcast_to(np.asarray(r.get("kp", 40.0), float), (12,))
                kd = np.broadcast_to(np.asarray(r.get("kd", 1.0), float), (12,))
                ff = np.broadcast_to(np.asarray(r.get("tau_ff", 0.0), float), (12,))
                tau_o = kp * (qd - s["q"]) - kd * s["dq"] + ff
                if not np.all(np.isfinite(tau_o)):
                    raise ValueError("non-finite torque")
            except Done:
                raise
            except Exception as e:
                err = "%s at t=%.3f s: %s" % (type(e).__name__, i * DT, str(e)[:120])
                break
            for j in range(sub):
                if j:
                    qo, dqo = S * d.qpos[7:19][P] + C, S * d.qvel[6:18][P]
                    tau_o = kp * (qd - qo) - kd * dqo + ff
                tau = np.empty(12)
                tau[P] = S * tau_o
                tau = np.clip(tau, lo, hi)
                d.ctrl[:] = tau
                mujoco.mj_step(m, d)
            steps += 1
            for k in ("q", "dq", "quat", "gyro", "pos", "vel"):
                out[k].append(s[k])
            out["t"].append(i * DT)
            out["tau"].append(S * tau[P])
            for c in d.contact[:d.ncon]:
                g = {c.geom1, c.geom2}
                if FLOOR in g and not (g - {FLOOR}) <= FEET:
                    other += 1
                    break
            if d.qpos[2] < Z_FALL or d.xmat[TRUNK][8] < 0.3:
                fell = True
                break
        used = steps * DT
        rec["used_s"] += used
        rec["episodes"] += 1
        x, y = float(d.qpos[0]), float(d.qpos[1])
        ok = bool(err is None and not fell and other == 0 and steps == int(round(T_MAX / DT)) and x >= X_GOAL)
        res = {k: np.array(v) for k, v in out.items()}
        res.update({"x": x, "y": y, "fell": fell, "error": err, "steps": steps, "nonfoot_steps": other,
                    "seconds": used, "success": ok, "used_total_s": rec["used_s"]})
        rec["log"].append((round(used, 3), round(x, 3), round(y, 3), fell, other, ok))
        if ok:
            rec["first_success_s"] = rec["used_s"]
            rec["first_success_episode"] = rec["episodes"]
        return res

    class Env:
        pass
    env = Env()
    env.episode = episode
    env.dt = DT
    env.home_q = S * m.key_qpos[0][7:19][P] + C
    env.budget_s = BUDGET_S
    env.tau_max = np.abs(hi)[P]
    return env, rec
