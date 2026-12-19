# Walk to a goal with NO position, heading or orientation from the simulator. The learner (smi_turn.py: joint encoders
# and a noisy IMU only) learns to walk from its wiggle; then, from what it can measure itself:
#  1) a 1 s stand: the gyro's yaw bias;
#  2) its turn (as nav_core.py: two ways to turn, k = +-0.3, +-0.6, 4 s each; keeps the largest k usable both ways) and,
#     from the tape measure the env gives after every try (where it ended up, as in every lane), its speed at each k
#     (the arc length from the chord and its own gyro-measured turn, over the try minus half the 0.5 s ramp) and the angle
#     it slides sideways (the chord's angle minus half its turn), for each turn setting and for a straight try;
#  3) to a goal 3 m away at bearing b from where it stands: it counts its own position (speed at the k it commands along
#     its gyro-integrated heading), steers toward the goal from that count, and when the count says it is within 0.15 m
#     it stands still for 1 s and the try ends. Scored by where it really stopped (the tape after the try): reached when
#     it stopped within 0.5 m of the goal, did not fall and touched the floor only with its feet.
import os
import numpy as np

TAU, T_NAV, D_GOAL, R_STOP, R_OK = 1.0, 20.0, 3.0, 0.15, 0.5
BEARINGS = (-90.0, -30.0, 30.0, 90.0)
TRACE = os.environ.get("ODO_TRACE") == "1"


def odo_run(E, src, body, seed):
    E.T_MAX = 4.0
    env, rec = E.make_env(body, scramble=seed)
    real_ep = env.episode

    def ep(control, T=4.0):
        rec["first_success_s"] = None
        return real_ep(control, T)
    env.episode = ep
    ns = {"__name__": "learner"}
    exec(compile(src, "smi_turn.py", "exec"), ns)
    np.random.seed(seed)
    out = ns["learn"](env, seed)
    if out is None:
        return {"body": body, "seed": seed, "walk": False, "hits": 0, "goals": []}
    p, policy0 = out
    stand = np.array(p, dtype=float).copy()
    stand[1] = 0.0
    stand[2] = 0.0

    def pol(mode, k):
        if mode == "inner":
            q = np.array(p, dtype=float).copy()
            q[1] = q[1]*(1.0 - abs(k))
            return policy0(q, k/(1.0 - abs(k)))
        return policy0(p, k)
    walk_s = rec["used_s"]
    E.T_MAX = T_NAV
    r = env.episode(policy0(stand, 0.0), 1.0)
    n = len(r["gyro"])
    bz = float(np.mean(r["gyro"][n//4:, 2])) if n else 0.0

    def measure(ctl):
        r = env.episode(ctl, 4.0)
        n = len(r["gyro"])
        ok = (not r["fell"]) and r["nonfoot_steps"] == 0 and r["error"] is None
        w = float(np.mean(r["gyro"][n//4:, 2])) - bz if n else 0.0
        th = float(np.sum(r["gyro"][:, 2] - bz))*env.dt if n else 0.0
        c = float(np.hypot(r["x"], r["y"]))
        arc = c*(abs(th)/2)/np.sin(abs(th)/2) if abs(th) > 1e-3 else c
        v = arc/max(r["seconds"] - 0.25, 1e-6)
        drift = float(np.arctan2(r["y"], r["x"])) - th/2
        return ok, w, v, drift
    tries = {}
    for mode in ("free", "inner"):
        for k in (0.3, -0.3, 0.6, -0.6):
            tries[(mode, k)] = measure(pol(mode, k))
    both = [(m, k) for (m, k) in tries if k > 0 and tries[(m, k)][0] and tries[(m, -k)][0]]
    if both:
        mode, kmax = max(both, key=lambda c: (c[1], c[0] == "free"))
        use = [(k, t[1]) for (m, k), t in tries.items() if m == mode and t[0] and abs(k) <= kmax]
        ks, ws = np.array([u[0] for u in use]), np.array([u[1] for u in use])
        rate = float(ks @ ws / (ks @ ks))
    else:
        mode, kmax, rate = "free", 0.0, 0.0
    ok0, _, v0, drift = measure(pol(mode, 0.0))
    vk, dk = {0.0: v0}, {0.0: drift}                 # speed and sideways slide per signed k, from its own tries
    for kk in (0.3, -0.3, 0.6, -0.6):
        if abs(kk) <= kmax + 1e-9 and tries[(mode, kk)][0]:
            vk[kk], dk[kk] = tries[(mode, kk)][2], tries[(mode, kk)][3]
    kk_ = np.array(sorted(vk))
    vv_ = np.array([vk[x] for x in kk_])
    dd_ = np.array([dk[x] for x in kk_])
    cal_s = rec["used_s"] - walk_s
    rows = []
    for bdeg in BEARINGS:
        b = np.radians(bdeg)
        goal = D_GOAL*np.array([np.cos(b), np.sin(b)])
        st = {"x": 0.0, "y": 0.0, "yaw": 0.0, "t": 0.0, "k": 0.0, "stop": None}

        def nav(t, s):
            dt = t - st["t"]
            st["t"] = t
            if st["stop"] is None:
                v = float(np.interp(st["k"], kk_, vv_))*min(1.0, t/0.5)
                hd = st["yaw"] + float(np.interp(st["k"], kk_, dd_))
                st["x"] += v*np.cos(hd)*dt
                st["y"] += v*np.sin(hd)*dt
            st["yaw"] += (float(s["gyro"][2]) - bz)*dt
            if TRACE and int(round(t/0.002)) % 15 == 0:     # 30 a second: where it believes it is, for a video
                st.setdefault("trace", []).append([round(t, 3), round(st["x"], 3), round(st["y"], 3)])
            d = goal - np.array([st["x"], st["y"]])
            if st["stop"] is None and np.hypot(*d) < R_STOP:
                st["stop"] = t
            if st["stop"] is not None:
                if t - st["stop"] >= 1.0:
                    raise RuntimeError("stopped")
                return policy0(stand, 0.0)(t, s)
            brg = (np.arctan2(d[1], d[0]) - st["yaw"] + np.pi) % (2*np.pi) - np.pi
            st["k"] = float(np.clip(brg/(rate*TAU), -kmax, kmax)) if abs(rate) > 1e-3 else 0.0
            return pol(mode, st["k"])(t, s)
        rr = env.episode(nav, T_NAV)
        err = float(np.hypot(goal[0] - rr["x"], goal[1] - rr["y"]))
        stopped = st["stop"] is not None
        hit = stopped and err <= R_OK and not rr["fell"] and rr["nonfoot_steps"] == 0
        rows.append({"bearing": bdeg, "hit": bool(hit), "stopped": stopped, "t_stop": round(st["stop"], 2) if stopped else -1,
                     "err_m": round(err, 3), "believed": [round(st["x"], 3), round(st["y"], 3)],
                     "true": [round(rr["x"], 3), round(rr["y"], 3)], "fell": bool(rr["fell"]), "nonfoot": int(rr["nonfoot_steps"])})
        if TRACE:
            rows[-1]["trace"] = st.get("trace", [])
    E.T_MAX = 4.0
    return {"body": body, "seed": seed, "walk": True, "walk_s": round(walk_s, 1), "cal_s": round(cal_s, 1),
            "rate_deg_s_per_k": round(float(np.degrees(rate)), 1), "kmax": kmax, "turn_mode": mode,
            "v_by_k": {str(k): round(v, 3) for k, v in sorted(vk.items())},
            "drift_deg_by_k": {str(k): round(float(np.degrees(v)), 1) for k, v in sorted(dk.items())},
            "goals": rows, "hits": sum(x["hit"] for x in rows)}
