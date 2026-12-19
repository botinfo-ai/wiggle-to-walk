# Goals behind walls. After the wiggle learner (sm_turn.py) learns to walk and measures its turn (nav_core.py's
# calibration, unchanged, plus its speed at each turn setting), it also tests whether a reversed stride walks it backward (one 4 s try). Then, in a new world
# with walls it is never told about, it walks to a goal (a beacon bearing and distance from the simulator's trunk pose,
# a stand-in for a camera plus odometry) with a map it builds itself: when it stalls (in the last 0.6 s it moved less than
# 30% of the distance, and turned less than 30% of the turn, it measured for its turn setting), it marks a strip ahead of it as blocked, backs up 1.2 s (if its reversed stride walked) and plans a
# new path on its own grid (Dijkstra, 0.2 m cells, cost near blocked cells). Baseline "nomem": the same, but it forgets
# every mark after backing up. Success: trunk within 0.35 m of the goal within T_RUN s, no fall, only feet on the floor.
import heapq
import numpy as np
import mujoco

TAU, R_GOAL, T_RUN = 1.0, 0.35, 90.0
import os
DEBUG = os.environ.get('MAZE_DEBUG') == '1'
CELL, X0, Y0, NX, NY = 0.2, -4.0, -7.0, 75, 70
LAYOUTS = {   # walls: (x0, y0, x1, y1) segments, 0.1 m thick, 0.6 m high; start at the origin facing +x
    "open": {"goal": (4.0, 0.0), "walls": []},
    "wall": {"goal": (4.0, 0.0), "walls": [(2.0, -1.2, 2.0, 1.2)]},
    "cup":  {"goal": (4.0, 0.0), "walls": [(2.0, -1.2, 2.0, 1.2), (0.8, 1.2, 2.0, 1.2), (0.8, -1.2, 2.0, -1.2)]},
}


def gap_layout(k):
    g = float(np.random.default_rng([7171, k]).uniform(-2.0, 2.0))
    return {"goal": (4.0, 0.0), "walls": [(2.0, -4.0, 2.0, g - 0.65), (2.0, g + 0.65, 2.0, 4.0)], "gap_y": round(g, 2)}


def yaw_of(q):
    w, x, y, z = q
    return np.arctan2(2*(w*z + x*y), 1 - 2*(y*y + z*z))


def maze_load(E, walls):
    real = E.load

    def load(body):
        if not walls:
            return real(body)
        import os
        sp = mujoco.MjSpec.from_file(os.path.join(E.MEN, E.BODIES[body], "scene.xml"))
        if body in E.KEYS:
            sp.add_key(name="standing", qpos=E.KEYS[body])
        for (x0, y0, x1, y1) in walls:
            L = float(np.hypot(x1 - x0, y1 - y0))
            a = float(np.arctan2(y1 - y0, x1 - x0))
            sp.worldbody.add_geom(type=mujoco.mjtGeom.mjGEOM_BOX, size=[L/2 + 0.05, 0.05, 0.3],
                                  pos=[(x0 + x1)/2, (y0 + y1)/2, 0.3], quat=[np.cos(a/2), 0, 0, np.sin(a/2)],
                                  rgba=[0.8, 0.5, 0.2, 1])
        m = sp.compile()
        # the same conversions as env_turn.load
        jid = m.actuator_trnid[:, 0]
        assert list(m.jnt_qposadr[jid]) == list(range(7, 19))
        if np.any(m.actuator_biastype != 0):
            fr = m.actuator_forcerange.copy()
            m.actuator_gaintype[:] = 0; m.actuator_gainprm[:] = 0; m.actuator_gainprm[:, 0] = 1.0
            m.actuator_biastype[:] = 0; m.actuator_biasprm[:] = 0
            m.actuator_ctrlrange[:] = fr; m.actuator_ctrllimited[:] = 1
        if abs(m.opt.timestep - 0.002) > 1e-12:
            m.opt.timestep = 0.002
        return m
    return load


def cell_of(p):
    return int(np.clip((p[0] - X0)/CELL, 0, NX - 1)), int(np.clip((p[1] - Y0)/CELL, 0, NY - 1))


def center(c):
    return np.array([X0 + (c[0] + .5)*CELL, Y0 + (c[1] + .5)*CELL])


def plan(blocked, start, goal, infl=2):
    cost = np.ones((NX, NY))
    for (i, j) in blocked:
        cost[max(0, i - infl):i + infl + 1, max(0, j - infl):j + infl + 1] = np.maximum(
            cost[max(0, i - infl):i + infl + 1, max(0, j - infl):j + infl + 1], 8.0)
    for c in blocked:
        cost[c] = np.inf
    s, g = cell_of(start), cell_of(goal)
    dist = {s: 0.0}
    prev = {}
    pq = [(0.0, s)]
    while pq:
        dcur, c = heapq.heappop(pq)
        if c == g:
            break
        if dcur > dist.get(c, np.inf):
            continue
        for di in (-1, 0, 1):
            for dj in (-1, 0, 1):
                if di == 0 and dj == 0:
                    continue
                n = (c[0] + di, c[1] + dj)
                if not (0 <= n[0] < NX and 0 <= n[1] < NY) or not np.isfinite(cost[n]):
                    continue
                nd = dcur + cost[n]*(1.414 if di and dj else 1.0)
                if nd < dist.get(n, np.inf):
                    dist[n], prev[n] = nd, c
                    heapq.heappush(pq, (nd, n))
    if g not in dist:
        return [np.asarray(goal, float)]
    path, c = [], g
    while c != s:
        path.append(center(c))
        c = prev[c]
    return path[::-1] + [np.asarray(goal, float)]


def learn_and_calibrate(E, sm_src, body, seed):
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
        return None
    p, policy0 = out

    def pol(mode, k, rev=False):
        q = np.array(p, dtype=float).copy()
        if rev:
            q[1] = -q[1]
        if mode == "inner":
            q[1] = q[1]*(1.0 - abs(k))
            return policy0(q, k/(1.0 - abs(k)))
        return policy0(q, k)
    walk_s = rec["used_s"]
    tries, speed = {}, {}
    for mode in ("free", "inner"):
        for k in (0.3, -0.3, 0.6, -0.6):
            r = env.episode(pol(mode, k), 4.0)
            n = len(r["gyro"])
            ok = (not r["fell"]) and r["nonfoot_steps"] == 0 and r["error"] is None
            tries[(mode, k)] = (ok, float(np.mean(r["gyro"][n//4:, 2])) if n else 0.0)
            pp = r["pos"]
            speed[(mode, k)] = float(np.hypot(*(pp[-1][:2] - pp[n//4][:2]))/max((n - n//4)*0.002, 1e-6)) if n > 8 else 0.0
    both = [(m, k) for (m, k) in tries if k > 0 and tries[(m, k)][0] and tries[(m, -k)][0]]
    if both:
        mode, kmax = max(both, key=lambda c: (c[1], c[0] == "free"))
        use = [(k, w) for (m, k), (ok, w) in tries.items() if m == mode and ok and abs(k) <= kmax]
        ks, ws = np.array([u[0] for u in use]), np.array([u[1] for u in use])
        rate = float(ks @ ws / (ks @ ks))
    else:
        mode, kmax, rate = "free", 0.0, 0.0
    r = env.episode(pol(mode, 0.0), 4.0)                     # its straight speed
    n = len(r["pos"])
    v0 = float(np.hypot(*(r["pos"][-1][:2] - r["pos"][n//4][:2]))/max((n - n//4)*0.002, 1e-6)) if n > 8 else 0.0
    vk = {0.0: v0}
    for kk in (0.3, 0.6):
        vv = [speed[(mode, s_*kk)] for s_ in (1, -1) if tries[(mode, s_*kk)][0]]
        if vv:
            vk[kk] = float(np.mean(vv))
    r = env.episode(pol(mode, 0.0, rev=True), 4.0)           # does a reversed stride walk it backward?
    back_ok = bool((not r["fell"]) and r["nonfoot_steps"] == 0 and r["error"] is None and r["x"] < -0.3)
    cal = {"v_by_k": {str(k): round(v, 3) for k, v in vk.items()}, "walk_s": round(walk_s, 1), "cal_s": round(rec["used_s"] - walk_s, 1), "mode": mode, "kmax": kmax,
           "rate_deg_s_per_k": round(float(np.degrees(rate)), 1), "back_ok": back_ok, "back_x": round(float(r["x"]), 2)}
    cal["_vk"] = vk
    return pol, mode, kmax, rate, back_ok, cal


def run_maze(E, body, seed, lay, learned, memory=True):
    pol, mode, kmax, rate, back_ok, cal = learned
    vk = cal["_vk"]
    kk_ = np.array(sorted(vk)); vv_ = np.array([vk[x] for x in kk_])
    E.T_MAX = T_RUN
    real_load = E.load
    E.load = maze_load(E, lay["walls"])
    try:
        env, rec = E.make_env(body, scramble=seed)
    finally:
        E.load = real_load
    goal = np.array(lay["goal"], float)
    st = {"mode": "go", "t0": 0.0, "blocked": set(), "path": None, "t_plan": -9.0, "hist": [], "bumps": 0,
          "near": 99.0, "k": 0.0}

    def ctl(t, s):
        pos, yaw = s["pos"][:2], yaw_of(s["quat"])
        dg = float(np.hypot(*(goal - pos)))
        st["near"] = min(st["near"], dg)
        if dg < R_GOAL:
            st["t_hit"] = t
            raise RuntimeError("goal reached")
        if not st["hist"] or t - st["hist"][-1][0] >= 0.01:
            st["hist"].append((t, pos.copy(), yaw))
            st["hist"] = st["hist"][-80:]
        hd = np.array([np.cos(yaw), np.sin(yaw)])
        if st["mode"] == "back":
            if t - st["t0"] > 1.2:
                st["mode"], st["t0"], st["path"] = "go", t, None
                if not memory:
                    st["blocked"] = set()
            else:
                return pol(mode, 0.0, rev=True)(t - st["t0"], s)
        if st["mode"] == "go" and t - st["t0"] > 1.0:
            old = [h for h in st["hist"] if h[0] <= t - 0.6]
            stalled = False
            if old:
                ak = abs(st["k"])
                v_exp = float(np.interp(ak, kk_, vv_))*0.6
                w_exp = abs(rate)*ak*0.6
                dpos = float(np.hypot(*(pos - old[-1][1])))
                dyaw = abs((yaw - old[-1][2] + np.pi) % (2*np.pi) - np.pi)
                stalled = (dpos < 0.3*v_exp) and (dyaw < 0.3*w_exp or w_exp < 0.05) and v_exp > 0.03
            if stalled:
                st["bumps"] += 1
                st.setdefault("blog", []).append((round(t, 1), round(float(pos[0]), 2), round(float(pos[1]), 2), round(float(np.degrees(yaw))), round(st["k"], 2)))
                side = np.array([-hd[1], hd[0]])
                for a in (0.35, 0.5, 0.65):
                    for w in np.arange(-0.4, 0.41, 0.1):
                        st["blocked"].add(cell_of(pos + a*hd + w*side))
                st["hist"] = []
                if back_ok:
                    st["mode"], st["t0"] = "back", t
                    return pol(mode, 0.0, rev=True)(0.0, s)
                st["t0"], st["path"] = t, None
        if st["path"] is None or t - st["t_plan"] > 1.0:
            st["path"], st["t_plan"] = plan(st["blocked"], pos, goal), t
        tgt = goal
        for wpt in st["path"]:
            if np.hypot(*(wpt - pos)) >= 0.8:
                tgt = wpt
                break
        d = tgt - pos
        brg = (np.arctan2(d[1], d[0]) - yaw + np.pi) % (2*np.pi) - np.pi
        st["k"] = float(np.clip(brg/(rate*TAU), -kmax, kmax)) if abs(rate) > 1e-3 else 0.0
        return pol(mode, st["k"])(t - st["t0"], s)
    rec["first_success_s"] = None
    rr = env.episode(ctl, T_RUN)
    hit = "t_hit" in st and not rr["fell"] and rr["nonfoot_steps"] == 0
    return {"hit": bool(hit), "t_hit": round(st.get("t_hit", -1), 2), "near_m": round(st["near"], 2), "fell": bool(rr["fell"]),
            "nonfoot": int(rr["nonfoot_steps"]), "bumps": st["bumps"], "blog": st.get("blog", [])[:12] if DEBUG else None, "err": None if rr["error"] in (None,) or "goal reached" in str(rr["error"]) else rr["error"][:80]}
