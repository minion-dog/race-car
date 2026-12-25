"""Car Poke: why doesn't the car move? Checks the connection step by step and pokes the car."""
import socket, subprocess, time, sys

CAR_IP, PORT = "172.16.11.1", 23458
BASE = bytearray.fromhex("ca 47 d5 00 00 00 00 00 66 80 80 80 00 00 80 99")
log = []

def say(s=""):
    print(s); log.append(s)

def packet(steer, thr):
    p = BASE[:]; p[9], p[10] = steer & 0xFF, thr & 0xFF; p[14] = p[9] ^ p[10] ^ p[11]; return bytes(p)

say("=== 1. Which network is this laptop on? ===")
try:
    out = subprocess.run(["netsh", "wlan", "show", "interfaces"], capture_output=True, text=True, timeout=10).stdout
    for line in out.splitlines():
        l = line.strip()
        if l.split(":")[0].strip() in ("Name", "State", "SSID", "Signal", "Radio type"):
            say("   " + l)
except Exception as e:
    say(f"   could not read WiFi info: {e}")

say("\n=== 2. Which address does the laptop use to reach the car? ===")
s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
try:
    s.connect((CAR_IP, PORT))
    me = s.getsockname()[0]
    say(f"   laptop address toward the car: {me}")
    say("   GOOD (same network as the car)" if me.startswith("172.16.11.") else "   PROBLEM: not on the car's network (expected 172.16.11.x). Ethernet cable, VPN or the wrong WiFi?")
except OSError as e:
    me = None
    say(f"   PROBLEM: no route to the car: {e}")

say("\n=== 3. Does the car answer a ping? ===")
r = subprocess.run(["ping", "-n", "3", "-w", "800", CAR_IP], capture_output=True, text=True)
ok = "TTL=" in r.stdout.upper()
say("   yes, the car answers" if ok else "   no answer to ping (some cars don't answer ping; the video test below decides)")

say("\n=== 4. Does the video open? (5 s) ===")
try:
    import cv2
    cap = cv2.VideoCapture("rtsp://172.16.11.1/live/ch00_1")
    n, t0 = 0, time.time()
    while time.time() - t0 < 5:
        okf, fr = cap.read()
        if okf:
            n += 1
    cap.release()
    say(f"   frames received: {n}" + ("  GOOD" if n > 10 else "  PROBLEM: no video"))
except Exception as e:
    say(f"   video check failed: {e}")

say("\n=== 5. Poke the car. Lift it or hold it; WATCH THE FRONT WHEELS, then the back wheels. ===")
sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
steps = [("wheels FULL ONE WAY (no throttle)", 0x40, 0x80), ("wheels FULL OTHER WAY (no throttle)", 0xC0, 0x80),
         ("back wheels FORWARD 50%", 0x80, 0xC0), ("back wheels FORWARD 100%", 0x80, 0xFF),
         ("back wheels REVERSE 50%", 0x80, 0x40), ("back wheels REVERSE 100%", 0x80, 0x00)]
for name, st, th in steps:
    input(f"\n   Press Enter to send 2 s of: {name} ...")
    t0 = time.time(); sent = 0; err = None
    while time.time() - t0 < 2.0:
        try:
            sock.sendto(packet(st, th), (CAR_IP, PORT)); sent += 1
        except OSError as e:
            err = e
        time.sleep(0.05)
    for _ in range(5):
        try: sock.sendto(packet(0x80, 0x80), (CAR_IP, PORT))
        except OSError: pass
        time.sleep(0.02)
    a = input(f"   sent {sent} packets{'  ERROR ' + str(err) if err else ''}. Did anything move? (y/n): ").strip().lower()
    say(f"   {name}: sent {sent}, moved = {a}")

open("car_poke_result.txt", "w").write("\n".join(log))
say("\nSaved car_poke_result.txt in this folder. Copy the text above (or that file) to Claude.")
input("Press Enter to close.")
