"""Car Test: does the car obey simple commands? No video, no line following, nothing from the Race App.
Packet and addresses come from the course starter (github.com/naomital/my-car-control)."""
import socket
import sys
import time
from pathlib import Path

CAR = sys.argv[1] if len(sys.argv) > 1 else "172.16.11.1"      # the argument is only for testing without a car
PORT, VIDEO_PORT = 23458, 554
BASE = bytes.fromhex("ca47d500000000006680808000008099")
STOP = STRAIGHT = 0x80
HERE = Path(__file__).resolve().parent
sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
log, errors = [], []


def say(text=""):
    print(text, flush=True)
    log.append(text)


def send(steer, throttle, seconds):
    """The same command 20 times a second, like the starter does."""
    end = time.time() + seconds
    while time.time() < end:
        p = bytearray(BASE)
        p[9], p[10] = steer, throttle
        p[14] = p[9] ^ p[10] ^ p[11]
        try:
            sock.sendto(bytes(p), (CAR, PORT))
        except OSError as e:
            errors.append(str(e))
        time.sleep(0.05)


def yes(question):
    while True:
        a = input("   " + question + "  Type Y or N, then Enter: ").strip().lower()[:1]
        if a in ("y", "n", "\u05d8", "\u05de"):                  # Y / N, also when the keyboard is on Hebrew
            log.append("   %s -> %s" % (question, "YES" if a in ("y", "\u05d8") else "NO"))
            return a in ("y", "\u05d8")


def connected():
    s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    try:
        s.connect((CAR, PORT))
        mine = s.getsockname()[0]
    except OSError:
        mine = "none"
    s.close()
    try:
        socket.create_connection((CAR, VIDEO_PORT), 4).close()
        video = True
    except OSError:
        video = False
    log.append("laptop address: %s   car camera answers: %s" % (mine, video))
    return video


STEPS = [
    ("FORWARD", STRAIGHT, 0xC0, STRAIGHT, 0xFF, "Did the BACK wheels spin?"),
    ("BACKWARD", STRAIGHT, 0x40, STRAIGHT, 0x01, "Did the BACK wheels spin the other way?"),
    ("LEFT", 0x40, STOP, 0x01, STOP, "Did the FRONT wheels turn left and stay there?"),
    ("RIGHT", 0xC0, STOP, 0xFF, STOP, "Did the FRONT wheels turn right and stay there?"),
]


def main():
    say("CAR TEST   " + time.strftime("%d.%m.%Y %H:%M"))
    say()
    say("Checking the connection to the car...")
    while not connected():
        say("   NOT CONNECTED. Connect this laptop to the car's WiFi and switch the car on.")
        if input("   Press Enter to check again (or type Q and Enter to stop): ").strip().lower() in ("q", "/"):
            return
    say("   Connected: the car's camera answers.")
    say()
    say("Close the Race App and any phone app that uses the car.")
    input("HOLD THE CAR IN THE AIR, wheels free. Then press Enter. ")
    ok = {}
    for name, s1, t1, s2, t2, question in STEPS:
        for strength, s, t in (("normal", s1, t1), ("FULL power", s2, t2)):
            say()
            say("=== %s (%s) ===" % (name, strength))
            for n in (3, 2, 1):
                print("   %d..." % n, flush=True)
                send(STRAIGHT, STOP, 1)
            print("   NOW - look at the wheels", flush=True)
            send(s, t, 3)
            send(STRAIGHT, STOP, 0.5)
            print("   stop", flush=True)
            ok[name] = yes(question)
            if ok[name]:
                break
    say()
    say("================ RESULT ================")
    for name in ok:
        say("   %-9s %s" % (name, "works" if ok[name] else "DOES NOT WORK"))
    if errors:
        say("   Commands that could not leave the laptop: %d (%s)" % (len(errors), errors[-1]))
    if all(ok.values()):
        say("   The car obeys. The problem was in the Race App.")
    elif not any(ok.values()):
        say("   The car did nothing. Charge it fully and run this once more. Same again: take another car.")
    else:
        say("   The car obeys only partly. Charge it fully and run this once more. Same again: take another car.")
    say("Send Claude a photo of this window, or the file car_test_result.txt.")


try:
    main()
except (KeyboardInterrupt, EOFError):
    say("stopped")
finally:
    send(STRAIGHT, STOP, 0.3)
    try:
        (HERE / "car_test_result.txt").write_text("\n".join(log), encoding="utf-8")
    except OSError as e:
        print("could not write the result file:", e)
