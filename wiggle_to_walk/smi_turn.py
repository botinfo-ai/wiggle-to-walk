# selfmodel_imu.py plus the turn knob of sm_turn.py; learn() returns (parameters, policy) at its first walk.
# BotInfo self-model-first learner, IMU-only variant. = selfmodel_walk.py with ONE change of
# input: the trunk's motion during the wiggles is reconstructed from the robot's own IMU (gyro integrated for rotation;
# accelerometer rotated to the start-heading frame, gravity removed, integrated twice; [1, t, t^2] trends projected out
# of both trunk motion and joints, which removes bias drift), instead of being read from the simulator; the standing
# height used to scale the trot is taken from the identified foot points instead of the simulator. Everything else,
# every constant included, is as in selfmodel_walk.py.
import itertools
WIG, WT = ((.04, .4), (.04, 1.), (.04, 1.)), 3.0
P_L, P_H, P_G = .60, .30, 2.0
import numpy as np


def learn(env, seed):
    rng = np.random.default_rng(seed)
    home = np.asarray(env.home_q, float).copy()
    lim = np.asarray(env.tau_max, float).copy()
    kp0 = np.clip(2.0*lim, 20., 450.)
    kd0 = .25*np.sqrt(kp0)

    def rotvec(q, q0):
        q = q/np.linalg.norm(q)
        w = np.dot(q, q0)
        v = q0[0]*q[1:] - q[0]*q0[1:] - np.cross(q[1:], q0[1:])
        if w < 0:
            w, v = -w, -v
        n = np.linalg.norm(v)
        return v*(2*np.arctan2(n, max(w, 0))/n if n > 1e-9 else 2)

    def skew(v):
        x, y, z = v
        return np.array([[0., -z, y], [z, 0., -x], [-y, x, 0.]])

    r = env.episode(lambda t, s: {'q_des': home, 'kp': kp0, 'kd': kd0}, 1.0)
    ff = np.clip(r['tau'][-25:].mean(0), -.8*lim, .8*lim)

    def imu_motion(r, t_still=.3):
        # start-heading frame from gravity while still (tilt only, yaw 0), then gyro-integrated rotation
        n0 = r['t'] < t_still
        z = r['acc'][n0].mean(0)
        z = z/np.linalg.norm(z)
        x = np.array([1., 0., 0.]) - z[0]*z
        x = x/np.linalg.norm(x)
        R = np.vstack([x, np.cross(z, x), z])
        dt = float(r['t'][1] - r['t'][0])
        Rs, aw = [], []
        for w, f in zip(r['gyro'], r['acc']):
            Rs.append(R)
            aw.append(R@f + np.array([0., 0., -9.81]))
            th = np.linalg.norm(w)*dt
            if th > 1e-12:
                K = skew(w*dt/th)
                R = R@(np.eye(3) + np.sin(th)*K + (1-np.cos(th))*K@K)
        aw = np.array(aw)
        v = np.cumsum(aw, 0)*dt
        p = np.cumsum(v, 0)*dt
        return p, Rs

    def rotlog(Rm):
        c = np.clip((np.trace(Rm)-1)/2, -1., 1.)
        th = np.arccos(c)
        w = np.array([Rm[2, 1]-Rm[1, 2], Rm[0, 2]-Rm[2, 0], Rm[1, 0]-Rm[0, 1]])
        return w*(.5 if th < 1e-9 else th/(2*np.sin(th)))

    # ---- 2) planted-foot wiggle -> B
    XY, RES = [], []
    for amp, soft in WIG:
        freqs = np.linspace(0.9, 3.1, 12)[rng.permutation(12)]
        ph = rng.uniform(0, 2*np.pi, 12)

        def wig(t, s, amp=amp, soft=soft, freqs=freqs, ph=ph):
            a = amp*min(1., max(0., (t-.4)/.2))
            g = 1.0 if t < .4 else soft
            return {'q_des': home + a*np.sin(2*np.pi*freqs*t + ph), 'kp': kp0*g, 'kd': kd0*np.sqrt(g), 'tau_ff': ff}
        r = env.episode(wig, WT)
        if r['fell'] or r['nonfoot_steps'] or r['steps'] < int(WT/.002)*.9:
            continue
        keep = r['t'] > .7
        p, Rs = imu_motion(r)
        k0 = int(np.argmax(keep))
        X = np.c_[p[keep], np.array([rotlog(Rs[i]@Rs[k0].T) for i in np.nonzero(keep)[0]])]
        Y = r['q'][keep]
        tt = r['t'][keep] - r['t'][keep].mean()
        T3 = np.c_[np.ones_like(tt), tt, tt*tt]
        Pm = np.eye(len(tt)) - T3 @ np.linalg.pinv(T3)
        X, Y = Pm@X, Pm@Y
        cf = np.linalg.lstsq(X, Y, rcond=None)[0]
        XY.append((X, Y))
        RES.append(float(np.linalg.norm(Y - X@cf)/max(np.linalg.norm(Y), 1e-12)))
    if not XY:
        return None
    # pool every wiggle whose fit is within 2x the best one
    use = [k for k in range(len(XY)) if RES[k] <= 2.0*min(RES)]
    X = np.vstack([XY[k][0] for k in use])
    Y = np.vstack([XY[k][1] for k in use])
    Bs = [np.linalg.lstsq(X, Y, rcond=None)[0].T.copy()]

    # ---- 3) legs, roles, feet: keep the wiggle whose best leg partition fits best
    def identify(B):
        def foot_fit(rows):
            A, D = B[rows, :3], B[rows, 3:]
            w = 1.0/np.maximum(np.sum(A*A, 1), 1e-12)
            M = np.vstack([np.sqrt(w[i])*skew(A[i]) for i in range(len(rows))])
            rhs = -np.concatenate([np.sqrt(w[i])*D[i] for i in range(len(rows))])
            f = np.linalg.lstsq(M, rhs, rcond=None)[0]
            return f, float(np.sum((M@f - rhs)**2))/len(rows)

        cost = {}
        for tri in itertools.combinations(range(12), 3):
            A = B[list(tri), :3]
            V = abs(np.linalg.det(A))/max(np.prod(np.linalg.norm(A, axis=1)), 1e-12)
            cost[sum(1 << i for i in tri)] = foot_fit(list(tri))[1] + .01*max(0., .05-V)/.05
        memo = {0: (0., [])}

        def part(mask):
            if mask in memo:
                return memo[mask]
            first = (mask & -mask).bit_length()-1
            rest = [j for j in range(first+1, 12) if mask & (1 << j)]
            best = (np.inf, [])
            for a, b in itertools.combinations(rest, 2):
                m = (1 << first) | (1 << a) | (1 << b)
                tc, tl = part(mask ^ m)
                if cost[m] + tc < best[0]:
                    best = (cost[m] + tc, [m] + tl)
            memo[mask] = best
            return best
        legs = []
        pc, pm = part((1 << 12)-1)
        for m in pm:
            ids = [j for j in range(12) if m >> j & 1]
            A = B[ids, :3]
            side = np.abs(A[:, 1])/np.maximum(np.linalg.norm(A, axis=1), 1e-12)
            ab = ids[int(np.argmax(side))]
            hk = [j for j in ids if j != ab]
            f, _ = foot_fit(hk)
            legs.append({'ab': ab, 'hk': hk, 'f': f})
        return pc, legs
    CAND = [identify(B)[0] for B in Bs]
    picked = min((identify(B) + (k,) for k, B in enumerate(Bs)), key=lambda c: c[0])
    legs, B = picked[1], Bs[picked[2]]
    H = float(-np.mean([l['f'][2] for l in legs]))
    order = sorted(range(4), key=lambda i: -legs[i]['f'][0])
    front = sorted(order[:2], key=lambda i: -legs[i]['f'][1])
    rear = sorted(order[2:], key=lambda i: -legs[i]['f'][1])
    FL, FR, RL, RR = front + rear
    phase = {FL: 0., RR: 0., FR: .5, RL: .5}
    J = np.zeros((12, 2))                 # joint change per foot move (x, z) relative to the trunk
    for l in legs:
        J[l['hk'], 0] = -B[l['hk'], 0]
        J[l['hk'], 2-1] = -B[l['hk'], 2]
    leg_of = {}
    for i, l in enumerate(legs):
        for j in l['hk']:
            leg_of[j] = i
    hk_idx = np.array(sorted(leg_of))
    ph_m = np.array([phase[leg_of[j]] for j in hk_idx])

    # ---- 4) foot-space trot + small search
    side = np.zeros(len(hk_idx))
    for n_, j in enumerate(hk_idx):
        side[n_] = 1.0 if leg_of[j] in (FR, RR) else -1.0

    def policy(p, k=0.0):
        freq, L, h, duty, g = p
        kp, kd = kp0*g, kd0*np.sqrt(g)

        def ctl(t, s):
            ramp = min(1., t/.5)
            u = (freq*t + ph_m) % 1.0
            st = u < duty
            us = np.where(st, u/duty, (u-duty)/(1-duty))
            Lk = L*(1.0 + k*side)
            x = np.where(st, Lk/2 - Lk*us, -Lk/2 + Lk*(us - np.sin(2*np.pi*us)/(2*np.pi)))
            z = np.where(st, 0., h*np.sin(np.pi*us))
            q = home.copy()
            q[hk_idx] += ramp*(J[hk_idx, 0]*x + J[hk_idx, 1]*z)
            return {'q_des': q, 'kp': kp, 'kd': kd, 'tau_ff': ff}
        return ctl

    p = np.array([np.clip(2.0*np.sqrt(.27/H), 1.0, 2.6), P_L*H, P_H*H, .5, P_G])
    scale = np.array([.25, .12*H, .06*H, .06, .25])
    lo = np.array([.8, .1*H, .08*H, .35, .4])
    hi = np.array([3.2, .9*H, .45*H, .7, 3.0])
    step0 = scale.copy()
    best, bs = p.copy(), -np.inf
    for it in range(400):
        cand = best if it == 0 else np.clip(best + scale*rng.normal(size=5), lo, hi)
        r = env.episode(policy(cand), 4.0)
        dur = r['steps']*.002
        sc = min(r['x'], 1.5) - .5*abs(r['y']) - (1.5 + (4-dur))*r['fell'] - 1.0*(r['nonfoot_steps'] > 0) - 3.0*r['nonfoot_steps']/max(r['steps'], 1)
        if r['success']:
            return cand, policy
        if sc > bs:
            best, bs = cand, sc
            scale = scale*1.3
        elif it:
            scale = np.maximum(scale*.9, step0*.3)
    return None
