"""The race program with the extras that are switched on in the settings (settings.py). They come in RACE_EXTRAS, for example "cars,signs,names"; nothing in it = the usual race.

    cars     looks for another car on the road, stays behind it or passes it (part of the race program)
    small    drives past cones and other small things, and stops for a person (part of the race program from Race Car 26 on). Needs cars
    signs    obeys traffic signs and the traffic light (signs/). It brings the eyes for cars and people with it: somebody may stand beside PEOPLE CROSS HERE
    night    makes a dark camera picture readable (dark/night.py). By day nothing changes
    names    outlines and names in the window (names/); needs the new look
    look     the racing-game look of the window (part of the race program) with the new overlay of the simulator (overlay/), and under its round map which way round the car goes (direction.py)

Not one line of the race program is changed. The driver is put together from small classes, each one adds its own thing:
the picture goes first to the signs, which need its colours, then to the night eyes, then to the race driver."""
import multiprocessing as mp
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ALL = "cars", "small", "signs", "night", "names", "look"
ON = [q for q in ALL if q in os.environ.get("RACE_EXTRAS", "").split(",")]
for extra, needs in (("names", "look"), ("small", "cars")):
    if extra in ON and needs not in ON:
        ON.append(needs)
for key, extras in (("RACE_OTHERS", {"cars", "signs"}), ("RACE_SMALL", {"small", "signs"}), ("RACE_LOOK", {"look"})):      # the race program reads these when it is loaded
    os.environ.pop(key, None)
    if extras & set(ON):
        os.environ[key] = "1"
sys.path[:0] = [str(HERE.parent / q) for q in ("race_car", "signs", "names", "dark", "overlay")]

import race_car  # noqa: E402
from race_driver import RaceDriver  # noqa: E402

if "look" in ON:
    try:
        import look  # noqa: E402
        import race_overlay  # noqa: E402
        race_overlay.put_in(look, "night" in ON)                     # before the names: their window is made from this one
    except Exception as e:
        print("Without the new overlay (%s). The race goes on." % e, flush=True)
parts = []
if "names" in ON:
    import race_with_names  # noqa: E402  (it puts its driver and its window into the race program; the driver is put together anew below)
    parts.append(race_with_names.Tells)
if "signs" in ON:
    from sign_driver import SignDriver  # noqa: E402
    parts.append(SignDriver)
if "night" in ON:
    from night import Night  # noqa: E402

    class NightEyes(RaceDriver):
        """The same driver; a dark picture is made readable before it looks"""

        def __init__(self, *args, **more):
            self.night = Night()
            super().__init__(*args, **more)

        def see(self, img, t, n=None):
            super().see(self.night.lift(img), t, n)

        def wait(self, img, t, n=None):
            return super().wait(self.night.lift(img), t, n)

        @property
        def info(self):
            out = super().info
            return dict(out or {}, night=1) if self.night.on else out

    parts.append(NightEyes)
if parts:
    race_car.RaceDriver = type("ExtrasDriver", (*parts, ), {}) if len(parts) > 1 else parts[0]
race_car.TITLE = race_car.TITLE.replace(" with names", "") + ("" if not ON else " with " + ", ".join(ON).replace("small", "cones and people"))
try:
    race_car.RACE_S = min(max(float(os.environ.get("RACE_SECONDS", race_car.RACE_S)), 10.0), 600.0)
except ValueError:
    pass
if "signs" in ON:
    race_car.WARM_S = max(race_car.WARM_S, 240.0)                    # it stands at signs in the warm-up lap, too
if "look" in ON:
    import look  # noqa: E402
    look.RACE_S = race_car.RACE_S
    try:
        sys.path.append(str(HERE))                                   # last: the race program has a ui.py of its own
        from direction import WayHud  # noqa: E402
        look.Hud = WayHud                                            # CLOCKWISE or ANTICLOCKWISE under the round map
    except Exception as e:
        print("No direction at the map (%s). The race goes on." % e, flush=True)

if __name__ == "__main__":
    mp.freeze_support()
    if "look" in ON:
        try:
            import freeze
            freeze.start()                                           # only in the window's own process: it says when the camera picture stands still
        except Exception as e:
            print("No message for a frozen picture (%s). The race goes on." % e, flush=True)
    print("Extras: " + (", ".join(ON) or "none, the usual race"), flush=True)
    try:
        race_car.main()
    except Exception:                                                # as in race_car.py: a mistake in the window must not leave the car driving
        for p in mp.active_children():
            p.terminate()
        race_car.stop_car()
        raise