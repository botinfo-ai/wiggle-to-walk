# python wiggle_to_walk/run_nav.py [--goals | --walls | --odo] [--jobs N]
# Fetches the five models like run.py, then runs, one process per body and wiring (nav_one.py):
#   goals: wirings 5010-5019 x 5 bodies (50 runs): learn to walk from the wiggle, measure the turn, then 4 goals 3 m away;
#   walls: wirings 0 and 6000-6004 x 5 bodies (30 runs): the same learner, then a goal 4 m ahead behind walls it is never
#          told about (3 layouts), each with and without its memory of where it stalled;
#   odo:   wirings 7000-7009 x 5 bodies (50 runs): goals 3 m away with no position, heading or orientation from the
#          simulator (joint encoders and a noisy IMU only); it counts its own position and is scored by where it stopped.
# Default: all three. The last line is one
# BOTINFO-RESULT line (MATCH only when every job returned its row and every row is equal, else DIFF). Rows are
# compared whole with results_goals.json / results_walls.json / results_odo.json.
import json, os, platform, subprocess, sys
from concurrent.futures import ThreadPoolExecutor

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from run import BODIES, MEN, fetch

GOALS, WALLS, ODO = tuple(range(5010, 5020)), (0,) + tuple(range(6000, 6005)), tuple(range(7000, 7010))


def job(args):
    env = dict(os.environ, MENAGERIE=MEN)
    out = subprocess.run([sys.executable, "nav_one.py"] + args, cwd=HERE, env=env, capture_output=True, text=True)
    rows = [json.loads(l) for l in out.stdout.splitlines() if l.startswith("{")]
    if not rows:
        sys.stderr.write(out.stderr[-2000:])
    return rows[-1] if rows else None


def main():
    a = sys.argv[1:]
    jobs = int(a[a.index("--jobs") + 1]) if "--jobs" in a else max(1, min(4, (os.cpu_count() or 2) - 1))
    lanes = [l for l in ("goals", "walls", "odo") if "--" + l in a] or ["goals", "walls", "odo"]
    fetch()
    work = [("walls", b, s) for b in BODIES for s in WALLS if "walls" in lanes]     # the long ones first
    work += [("goals", b, s) for b in BODIES for s in GOALS if "goals" in lanes]
    work += [("odo", b, s) for b in BODIES for s in ODO if "odo" in lanes]
    want = {lane: {"%s|%d" % (r["body"], r["seed"]): r for r in json.load(open(os.path.join(HERE, "results_%s.json" % lane)))}
            for lane in lanes}
    print("python %s, %s, numpy %s, mujoco %s; %d jobs, %d at a time" % (platform.python_version(), platform.machine(),
          np.__version__, __import__("mujoco").__version__, len(work), jobs), flush=True)
    got, bad, short = {}, [], []
    with ThreadPoolExecutor(jobs) as ex:
        for (lane, b, s), row in zip(work, ex.map(job, [[w[0], w[1], str(w[2])] for w in work])):
            key = "%s|%d" % (b, s)
            if row is None:
                short.append((lane, key))
                continue
            got.setdefault(lane, {})[key] = row
            if json.dumps(row, sort_keys=True) != json.dumps(want[lane].get(key), sort_keys=True):
                bad.append((lane, key))
    for b in BODIES:
        rs = [r for k, r in got.get("goals", {}).items() if r["body"] == b]
        if rs:
            print("goals  %-8s reached %d of %d goals 3 m away (wirings %d, walked %d; turn modes %s)" % (
                b, sum(r["hits"] for r in rs), 4*len(rs), len(rs), sum(r["walk"] for r in rs),
                sorted({"%s %.1f" % (r["turn_mode"], r["kmax"]) for r in rs if r["walk"]})))
    for b in BODIES:
        rs = [r for k, r in got.get("walls", {}).items() if r["body"] == b and r["seed"] >= 6000]
        if rs:
            hm = sum(v["hit"] for r in rs for k, v in r["runs"].items() if not k.endswith("_nomem"))
            hn = sum(v["hit"] for r in rs for k, v in r["runs"].items() if k.endswith("_nomem"))
            print("walls  %-8s wirings 6000-6004: with memory %d of %d goals; without memory %d of %d (walked %d of %d)" % (
                b, hm, 3*len(rs), hn, 3*len(rs), sum(r["walk"] for r in rs), len(rs)))
    for b in BODIES:
        rs = [r for k, r in got.get("odo", {}).items() if r["body"] == b]
        if rs:
            err = [g["err_m"] for r in rs for g in r["goals"]]
            print("odo    %-8s no position from the simulator: stopped within 0.5 m of %d of %d goals 3 m away "
                  "(wirings %d, walked %d); median stop error %.3f m" % (b, sum(r["hits"] for r in rs), 4*len(rs), len(rs),
                  sum(r["walk"] for r in rs), float(np.median(err)) if err else float("nan")))
    n = sum(len(v) for v in got.values())
    print("BOTINFO-RESULT %s: %d rows from %d jobs compared with results_%s.json%s%s" % (
        "MATCH" if not bad and not short and n == len(work) else "DIFF", n, len(work), "/results_".join(lanes),
        "" if not bad else "; differ: %s" % bad[:10], "" if not short else "; jobs with no row: %s" % short[:10]))


if __name__ == "__main__":
    main()
