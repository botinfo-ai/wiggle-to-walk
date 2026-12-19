# python nav_one.py goals|walls|odo BODY WIRING: one run in this process, printed as one JSON row.
#   goals: nav_core.nav_run, the learner walks, measures its turn, then 4 goals 3 m away (results_goals.json rows);
#   walls: maze_core, the learner walks and measures its turn, speed and reverse, then 3 layouts with walls it is never
#          told about (a wall, a cup, a wall with a gap at a place set by the wiring), each with and without its memory
#          of where it stalled (results_walls.json rows);
#   odo:   nav_odo.odo_run, the same goals with NO position, heading or orientation from the simulator: the encoders-and-
#          noisy-IMU learner (env_imu_turn.py, smi_turn.py) counts its own position and is scored by where it stopped
#          (results_odo.json rows).
import json, os, sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import env_turn as E
import maze_core as M
import nav_core


def main():
    lane, body, seed = sys.argv[1], sys.argv[2], int(sys.argv[3])
    src = open(os.path.join(HERE, "sm_turn.py")).read()
    if lane == "goals":
        row = nav_core.nav_run(E, src, body, seed)
    elif lane == "walls":
        L = M.learn_and_calibrate(E, src, body, seed)
        if L is None:
            row = {"body": body, "seed": seed, "walk": False, "runs": {}}
        else:
            row = {"body": body, "seed": seed, "walk": True, "cal": {k: v for k, v in L[5].items() if not k.startswith("_")},
                   "runs": {}}
            for nm, lay in (("wall", M.LAYOUTS["wall"]), ("cup", M.LAYOUTS["cup"]), ("gap", M.gap_layout(seed))):
                for memo in (True, False):
                    r = M.run_maze(E, body, seed, lay, L, memory=memo)
                    if nm == "gap":
                        r["gap_y"] = lay["gap_y"]
                    row["runs"][nm + ("" if memo else "_nomem")] = r
    elif lane == "odo":
        import env_imu_turn
        import nav_odo
        row = nav_odo.odo_run(env_imu_turn, open(os.path.join(HERE, "smi_turn.py")).read(), body, seed)
    else:
        sys.exit("lane must be goals, walls or odo")
    print(json.dumps(row), flush=True)


if __name__ == "__main__":
    main()
