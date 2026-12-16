# python wiggle_to_walk/run.py [--fresh] [--tau] [--jobs N]
# Fetches the five MuJoCo Menagerie quadruped models at commit 98a70c5 (scene + robot xml + meshes, each checked against
# menagerie_files.sha256) into wiggle_to_walk/menagerie_98a70c5/, then runs these jobs in separate processes (one
# process per wiring and body for the walk lanes; one per body, wirings 0-9 together, for id and comove):
#   id:   the learner's identification only (idfoot.py), with simulator trunk pose and IMU-only, wirings 0-9 x 5 bodies:
#         hip+knee pairs right, foot points, and the 2 cm foot-command test against the simulator's own kinematics;
#   pose: the whole learner (selfmodel_walk.py), simulator trunk pose, wirings 0-9 x 5 bodies;
#   imu:  the whole learner (selfmodel_imu.py), joint encoders + IMU only, wirings 0-9 x 5 bodies;
#   comove: a baseline, one motor driven at a time (others soft), legs grouped by how much joints move together, 0-9;
#   --fresh adds pose on wirings 1000-1049 and imu on wirings 2000-2049 (500 more runs);
#   --tau adds pose with one torque limit on all channels, Go2 and Go1, wirings 0-9.
# Every row is compared with results.json; the last line is one BOTINFO-RESULT line (MATCH or DIFF).
import hashlib, json, os, platform, statistics, subprocess, sys, time, urllib.request
from concurrent.futures import ThreadPoolExecutor

HERE = os.path.dirname(os.path.abspath(__file__))
COMMIT = "98a70c569c4c1b6da467a20012f766ee1f8dc521"
RAW = "https://raw.githubusercontent.com/google-deepmind/mujoco_menagerie/%s/" % COMMIT
MEN = os.path.join(HERE, "menagerie_98a70c5")
BODIES = ("go2", "go1", "a1", "spot", "barkour")


def _sha(p):
    return hashlib.sha256(open(p, "rb").read()).hexdigest()


def fetch():
    for line in open(os.path.join(HERE, "menagerie_files.sha256")):
        want, f = line.split()
        p = os.path.join(MEN, f)
        if os.path.exists(p) and _sha(p) == want:
            continue
        os.makedirs(os.path.dirname(p), exist_ok=True)
        data, total = b"", None
        for k in range(30):                      # a short or cut-off download resumes where it stopped (HTTP Range)
            try:
                req = urllib.request.Request(RAW + f, headers={"Range": "bytes=%d-" % len(data)} if data else {})
                with urllib.request.urlopen(req, timeout=60) as r:
                    if data and r.status != 206:
                        data = b""
                    if not data:
                        total = int(r.headers.get("Content-Length") or 0) or None
                    while True:
                        chunk = r.read(65536)
                        if not chunk:
                            break
                        data += chunk
            except Exception as e:
                print("resume", f, len(data), type(e).__name__, file=sys.stderr)
                time.sleep(min(2 + k, 10))
                continue
            if hashlib.sha256(data).hexdigest() == want:
                open(p, "wb").write(data)
                break
            if total is None or len(data) >= total:
                data, total = b"", None
            time.sleep(0.5)
        else:
            sys.exit("could not fetch %s with the expected sha256" % f)


def job(args):
    env = dict(os.environ, MENAGERIE=MEN)
    out = subprocess.run([sys.executable] + args, cwd=HERE, env=env, capture_output=True, text=True)
    rows = [json.loads(l) for l in out.stdout.splitlines() if l.startswith("{")]
    if not rows:
        sys.stderr.write(out.stderr[-2000:])
    return args, rows


def main():
    a = sys.argv[1:]
    jobs = int(a[a.index("--jobs") + 1]) if "--jobs" in a else max(1, min(4, (os.cpu_count() or 2) - 1))
    fetch()
    work = []
    for v in ("walk", "imu"):
        for b in BODIES:
            work.append(("id_" + v, b, None, ["idfoot.py", v, b, "0", "10"]))
    for b in BODIES:
        work.append(("comove", b, None, ["comove_baseline.py", b, "0", "10"]))
    lanes = [("pose", s, b) for b in BODIES for s in range(10)] + [("imu", s, b) for b in BODIES for s in range(10)]
    if "--fresh" in a:
        lanes += [("pose_fresh", s, b) for b in BODIES for s in range(1000, 1050)]
        lanes += [("imu_fresh", s, b) for b in BODIES for s in range(2000, 2050)]
    if "--tau" in a:
        lanes += [("pose_taumax", s, b) for b in ("go2", "go1") for s in range(10)]
    for lane, s, b in lanes:
        imu = lane.startswith("imu")
        cmd = ["run_learner.py", "selfmodel_imu.py" if imu else "selfmodel_walk.py", str(s), "--body", b]
        cmd += ["--sensors", "imu"] if imu else (["--tau", "max"] if lane == "pose_taumax" else [])
        work.append((lane, b, s, cmd))
    want = json.load(open(os.path.join(HERE, "results.json")))
    print("python %s, %s, numpy %s, mujoco %s; %d jobs, %d at a time" % (platform.python_version(), platform.machine(),
          __import__("numpy").__version__, __import__("mujoco").__version__, len(work), jobs), flush=True)
    got, short = {}, []
    with ThreadPoolExecutor(jobs) as ex:
        for (lane, b, s, cmd), (args, rows) in zip(work, ex.map(job, [w[3] for w in work])):
            expect = 1 if s is not None else int(cmd[-1]) - int(cmd[-2])   # a walk job: 1 row; id and comove: one per wiring
            if len(rows) != expect:
                short.append((lane, b, s, len(rows), expect))
            for r in rows:
                got.setdefault(lane, {}).setdefault(b, {})[str(r["seed"])] = r
    bad = []
    for lane in got:
        for b in BODIES:
            rs = got[lane].get(b, {})
            if not rs:
                continue
            for s, r in rs.items():
                w = want.get(lane, {}).get(b, {}).get(s)
                keys = (("hip_knee_pairs_right", "foot_err_cm", "foot_ctrl", "oracle_ctrl") if lane.startswith("id_") else
                        ("legs_right", "hip_knee_together", "fell") if lane == "comove" else ("score_s", "stop"))
                if w is None or any(json.dumps(r.get(k)) != json.dumps(w.get(k)) for k in keys):
                    bad.append((lane, b, s))
            if lane.startswith("id_"):
                fc = [x for r in rs.values() for x in r.get("foot_ctrl", [])]
                print("%-12s %-8s hip+knee pairs right on all 4 legs: %d/%d; 2 cm foot commands: direction off median %.1f deg, "
                      "size x%.2f median" % (lane, b, sum(r.get("hip_knee_pairs_right") == 4 for r in rs.values()), len(rs),
                                             statistics.median(x[1] for x in fc), statistics.median(x[2] for x in fc)))
            elif lane == "comove":
                print("%-12s %-8s hip and knee of all 4 legs grouped together: %d/%d; probes that fell: %d" % (
                    lane, b, sum(r["hip_knee_together"] == 4 for r in rs.values()), len(rs), sum(r["fell"] for r in rs.values())))
            else:
                sc = [r["score_s"] for r in rs.values()]
                print("%-12s %-8s walked 1 m on %d of %d wirings; median %.1f s of simulated experience" % (
                    lane, b, sum(r["stop"] == "success" for r in rs.values()), len(rs), statistics.median(sc)))
    for lane in ("id_walk", "id_imu"):                  # pooled over the five bodies, as the README states them
        fc = [x for rs in got.get(lane, {}).values() for r in rs.values() for x in r.get("foot_ctrl", [])]
        oc = [x for rs in got.get(lane, {}).values() for r in rs.values() for x in r.get("oracle_ctrl", [])]
        if fc:
            print("%-12s all      2 cm foot commands: %d, direction off median %.1f deg, %d within 15 deg, size x%.2f median; "
                  "true-geometry map median %.1f deg" % (lane, len(fc), statistics.median(x[1] for x in fc), sum(x[1] <= 15 for x in fc),
                                                         statistics.median(x[2] for x in fc), statistics.median(x[1] for x in oc)))
    n = sum(len(v) for x in got.values() for v in x.values())
    print("BOTINFO-RESULT %s: %d rows from %d jobs compared with results.json%s%s" % (
        "MATCH" if not bad and not short and n else "DIFF", n, len(work), "" if not bad else "; differ: %s" % bad[:10],
        "" if not short else "; jobs with missing rows (lane, body, wiring, got, expected): %s" % short[:10]))


if __name__ == "__main__":
    main()
