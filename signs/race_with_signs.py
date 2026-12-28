"""The race program, and it obeys traffic signs. Start: "Race Car with Signs.bat". Keys, window and recording are the ones of the race program.

Not one line of the race program is changed for this. This file only tells it to use the driver that knows signs (sign_driver.py). Whoever starts the race program itself gets the race program and nothing else."""
import multiprocessing as mp
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
PROGRAM = next((q for q in (HERE.parent / "race_car", HERE.parent / "prog") if (q / "race_driver.py").exists()), None)       # the folder of the race program, beside this one
if PROGRAM is None:
    sys.exit("The folder race_car with the race program must lie beside the folder signs.")
sys.path[:0] = [str(PROGRAM), str(HERE)]

import race_car  # noqa: E402
import sign_driver  # noqa: E402

# Windows starts every process of the program anew and reads this file again there, so this happens in all of them
race_car.RaceDriver = sign_driver.SignDriver
race_car.TITLE += " with signs"
race_car.RACE_S, race_car.WARM_S = 180.0, 240.0            # it stands at signs: more time than in a real race

if __name__ == "__main__":
    mp.freeze_support()
    try:
        race_car.main()
    except Exception:                                      # as in race_car.py: a mistake in the window must not leave the car driving
        for p in mp.active_children():
            p.terminate()
        race_car.stop_car()
        raise
