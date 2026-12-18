# Walk to a goal with a body learned from a wiggle. The learner measures two ways to turn and keeps the usable one with the most turn. Turn knob k: right legs step
# L(1+k), left legs L(1-k) ("free"); or the outer legs keep the L its walk test passed and the inner legs step L(1-2|k|)
# ("inner": the same stride difference, no leg longer than tested). Tries: each mode at k = +-0.3, +-0.6 (4 s each). A
# (mode, k) is usable when both +k and -k report no fall and nothing but feet on the floor; the learner keeps the largest
# usable k (free first on a tie, it walks faster), and steers that mode with k = clip(bearing / (rate * 1 s), -kmax, kmax),
# rate = gyro yaw rate per unit k (least squares through 0 over that mode's usable tries up to kmax).
# Before that, sm_turn.py (selfmodel_walk.py plus the turn knob; sides from the learner's own foot points) learns to walk.
# The turn rate is read from s['gyro'], the simulator's trunk angular velocity in the body frame (noise-free). When no k is usable both ways, kmax = 0.
# Steering: the bearing is the goal's direction in the body frame, computed from the SIMULATOR'S trunk position and yaw
# (a stand-in for a camera or a beacon plus odometry; the robot does not work out where it is itself).
# Goals: 3 m away at bearings -90, -30, 30 and 90 degrees, one 12 s try each from the standing start.
# Success: trunk within 0.3 m of the goal within 12 s, no fall, only feet on the floor. Scored with simulator truth.
import numpy as np

TAU, R_GOAL, T_NAV, BEARINGS = 1.0, 0.3, 12.0, (-90.0, -30.0, 30.0, 90.0)


def yaw_of(q):
    w, x, y, z = q
    return np.arctan2(2*(w*z + x*y), 1 - 2*(y*y + z*z))


def nav_run(E, sm_src, body, seed):
    E.T_MAX = 4.0
    env, rec = E.make_env(body, scramble=seed)
    real_ep = env.episode

    def ep(control, T=4.0):
        rec["first_success_s"] = None
        return real_ep(control, T)
    env.episode = ep
    ns = {"__name__": "learner"}
    exec(compile(sm_src, "sm_turn.py", "exec"), ns)
    np.random.seed(seed)
    out = ns["learn"](env, seed)
    if out is None:
        return {"body": body, "seed": seed, "walk": False, "hits": 0, "goals": []}
    p, policy0 = out

    def pol(mode, k):
        if mode == "inner":                      # stride L(1 - |k|) and knob k/(1 - |k|): outer L, inner L(1 - 2|k|)
            q = np.array(p, dtype=float).copy()
            q[1] = q[1]*(1.0 - abs(k))
            return policy0(q, k/(1.0 - abs(k)))
        return policy0(p, k)
    walk_s = rec["used_s"]
    E.T_MAX = 12.0
    tries = {}

    def tryk(mode, k):
        r = env.episode(pol(mode, k), 4.0)
        n = len(r["gyro"])
        ok = (not r["fell"]) and r["nonfoot_steps"] == 0 and r["error"] is None
        tries[(mode, k)] = (ok, float(np.mean(r["gyro"][n//4:, 2])) if n else 0.0)
    for k in (0.3, -0.3, 0.6, -0.6):
        tryk("free", k)
    for k in (0.3, -0.3, 0.6, -0.6):
        tryk("inner", k)
    both = [(m, k) for (m, k) in tries if k > 0 and tries[(m, k)][0] and tries[(m, -k)][0]]
    if both:
        mode, kmax = max(both, key=lambda c: (c[1], c[0] == "free"))
        use = [(k, w) for (m, k), (ok, w) in tries.items() if m == mode and ok and abs(k) <= kmax]
        ks, ws = np.array([u[0] for u in use]), np.array([u[1] for u in use])
        rate = float(ks @ ws / (ks @ ks))
    else:
        mode, kmax, rate = "free", 0.0, 0.0
    policy = lambda pp, k: pol(mode, k)
    cal_s = rec["used_s"] - walk_s
    rows = []
    for bdeg in BEARINGS:
        b = np.radians(bdeg)
        goal = 3.0*np.array([np.cos(b), np.sin(b)])
        st = {"k": 0.0}

        def nav(t, s):
            yaw = yaw_of(s["quat"])
            d = goal - s["pos"][:2]
            brg = (np.arctan2(d[1], d[0]) - yaw + np.pi) % (2*np.pi) - np.pi
            st["k"] = float(np.clip(brg/(rate*TAU), -kmax, kmax)) if abs(rate) > 1e-3 else 0.0
            st["near"] = min(st.get("near", 9.0), float(np.hypot(*d)))
            if np.hypot(*d) < R_GOAL:
                st["t_hit"] = t
                raise RuntimeError("goal reached")
            return policy(p, st["k"])(t, s)
        rr = env.episode(nav, T_NAV)
        hit = "t_hit" in st and not rr["fell"] and rr["nonfoot_steps"] == 0
        rows.append({"bearing": bdeg, "hit": bool(hit), "t_hit": round(st.get("t_hit", -1), 2), "near_m": round(st["near"], 2),
                     "fell": bool(rr["fell"]), "nonfoot": int(rr["nonfoot_steps"])})
    E.T_MAX = 4.0
    return {"body": body, "seed": seed, "walk": True, "walk_s": round(walk_s, 1), "cal_s": round(cal_s, 1),
            "rate_deg_s_per_k": round(float(np.degrees(rate)), 1), "kmax": kmax, "turn_mode": mode, "goals": rows,
            "hits": sum(x["hit"] for x in rows)}
