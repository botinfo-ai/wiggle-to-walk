# BASELINE (sequential single-motor excitation + correlation clustering): drive one motor at a time, stiff, the other 11
# compliant with their standing torque;
# group the 12 motors into 4 legs by how much each other joint moves with the driven one. Scored against hidden wiring.
import sys, json
import os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, env_any as E
SOFT, AMP, T = float(sys.argv[4]) if len(sys.argv) > 4 else 0.2, 0.06, 1.0

def groups_from(Cm):
    memo = {0: (0.0, [])}
    def part(mask):
        if mask in memo:
            return memo[mask]
        f = (mask & -mask).bit_length() - 1
        rest = [j for j in range(f + 1, 12) if mask & (1 << j)]
        best = (-1e18, [])
        for a in range(len(rest)):
            for b in range(a + 1, len(rest)):
                i, j = rest[a], rest[b]
                w = Cm[f, i] + Cm[f, j] + Cm[i, j]
                m = (1 << f) | (1 << i) | (1 << j)
                tc, tl = part(mask ^ m)
                if w + tc > best[0]:
                    best = (w + tc, [(f, i, j)] + tl)
        memo[mask] = best
        return best
    return part((1 << 12) - 1)[1]

body = sys.argv[1]
for seed in range(int(sys.argv[2]), int(sys.argv[3])):
    env, rec = E.make_env(body, scramble=seed)
    P, S, C = E.wiring(seed)
    home, lim = env.home_q, env.tau_max
    kp = np.clip(2.0 * lim, 20, 450); kd = 0.25 * np.sqrt(kp)
    r = env.episode(lambda t, s: {'q_des': home, 'kp': kp, 'kd': kd}, 1.0)
    ff = np.clip(r['tau'][-50:].mean(0), -0.8 * lim, 0.8 * lim)
    resp = np.zeros((12, 12)); fell = 0
    for j in range(12):
        kpc, kdc = kp * SOFT, kd * np.sqrt(SOFT); kpc[j], kdc[j] = kp[j], kd[j]
        def ctrl(t, s, j=j):
            qd = home.copy(); qd[j] += AMP * min(1, t / .2) * np.sin(2 * np.pi * 1.5 * t)
            return {'q_des': qd, 'kp': kpc, 'kd': kdc, 'tau_ff': ff}
        r = env.episode(ctrl, T)
        fell += bool(r['fell'])
        q = r['q'][len(r['q']) // 5:]
        q = q - q.mean(0)
        resp[j] = np.sqrt((q ** 2).mean(0)) / max(np.sqrt((q[:, j] ** 2).mean()), 1e-9)
    Cm = resp + resp.T
    np.fill_diagonal(Cm, 0)
    g = groups_from(Cm)
    right = sum(1 for tr in g if len({int(P[j] // 3) for j in tr}) == 1)
    grp = {j: k for k, tr in enumerate(g) for j in tr}
    inv = {int(P[j]): j for j in range(12)}
    hk = sum(1 for L in range(4) if grp[inv[3 * L + 1]] == grp[inv[3 * L + 2]])
    print(json.dumps({'baseline': 'co-movement', 'body': body, 'seed': seed, 'legs_right': right, 'hip_knee_together': hk, 'fell': fell, 'probe_s': round(rec['used_s'], 1)}), flush=True)
