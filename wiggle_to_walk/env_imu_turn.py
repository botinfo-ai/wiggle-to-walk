# env_imu.py with one change: a try that walks 1 m no longer ends the run (the caller clears first_success_s).
# The same scrambled bodies as env_any.py, but the learner senses only what a real quadruped's own sensors report
# Differences from env_any, all stated:
#  - NO trunk position, velocity or orientation from the simulator reaches the learner ("pos", "vel", "quat" removed);
#  - an IMU at the trunk's origin instead: "gyro" = body-frame angular velocity, "acc" = body-frame specific force
#    R^T (a - g), each with white noise and a constant bias drawn per run (gyro 0.005 rad/s + bias 0.002 rad/s,
#    acc 0.05 m/s^2 + bias 0.05 m/s^2, per 2 ms sample);
#  - joint encoders with noise: "q" +- 0.001 rad, "dq" +- 0.02 rad/s (std);
#  - env.tau_max = ONE number on all 12 channels (the body's largest motor limit), so the
#    per-channel limit cannot mark the knees;
#  - env.home_q stays: the standing pose in the scrambled frame (the joints read while standing; zero offsets hidden).
# The grader side is unchanged: falls, non-foot contact, the forward distance x, y (a tape measure) and the 1 m goal.
import numpy as np
import mujoco
import env_any as base
from env_any import BODIES, BUDGET_S, T_MAX, X_GOAL, Done, wiring, load, feet_of

G = np.array([0.0, 0.0, -9.81])
NOISE = {"gyro": 0.005, "gyro_bias": 0.002, "acc": 0.05, "acc_bias": 0.05, "q": 0.001, "dq": 0.02}


def make_env(body="go2", scramble=None, sub=1, noise=True, equal_tau=True):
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
    nr = np.random.default_rng([base.SALT, 0 if scramble is None else int(scramble), 7])
    k = 1.0 if noise else 0.0
    bg = k * nr.normal(0, NOISE["gyro_bias"], 3)
    ba = k * nr.normal(0, NOISE["acc_bias"], 3)
    rec = {"used_s": 0.0, "episodes": 0, "first_success_s": None, "first_success_episode": None, "log": []}

    def sense():
        R = d.xmat[TRUNK].reshape(3, 3)
        acc = R.T @ (d.qacc[0:3] - G)
        return {"q": S * d.qpos[7:19][P] + C + k * nr.normal(0, NOISE["q"], 12),
                "dq": S * d.qvel[6:18][P] + k * nr.normal(0, NOISE["dq"], 12),
                "gyro": d.qvel[3:6].copy() + bg + k * nr.normal(0, NOISE["gyro"], 3),
                "acc": acc + ba + k * nr.normal(0, NOISE["acc"], 3)}

    def episode(control, T=4.0):
        if rec["first_success_s"] is not None or rec["used_s"] >= BUDGET_S - 1e-9:
            raise Done()
        T = float(T)
        if not (0.0 < T <= T_MAX):
            raise ValueError("T must be in (0, 4]")
        T = min(T, BUDGET_S - rec["used_s"])
        mujoco.mj_resetDataKeyframe(m, d, 0)
        N = int(round(T / DT))
        out = {k_: [] for k_ in ("t", "q", "dq", "gyro", "acc", "tau")}
        other, fell, steps, err = 0, False, 0, None
        for i in range(N):
            s = sense()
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
                    s2 = sense()
                    tau_o = kp * (qd - s2["q"]) - kd * s2["dq"] + ff
                tau = np.empty(12)
                tau[P] = S * tau_o
                tau = np.clip(tau, lo, hi)
                d.ctrl[:] = tau
                mujoco.mj_step(m, d)
            steps += 1
            for k_ in ("q", "dq", "gyro", "acc"):
                out[k_].append(s[k_])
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
        res = {k_: np.array(v) for k_, v in out.items()}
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
    env.tau_max = np.full(12, float(np.max(np.abs(hi)))) if equal_tau else np.abs(hi)[P]
    env.sensors = "imu"
    return env, rec
