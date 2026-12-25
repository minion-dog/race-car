"""Finds the dashed middle line in one 640x360 camera picture. Written from zero, 24 Dec 2026.

Idea: 1. everything clearly darker than the board around it is ink  2. a dash is a short piece of ink, an edge line is a long one
3. the middle line = dashes that stand one behind the other. Sizes are only compared loosely, because every board is hand drawn."""
import cv2
import numpy as np

HORIZON = 187          # picture row where the floor ends (this car: 185-191 in three films of 24 Dec)
CAM_H, FOCAL = 3.2, 352.0     # lens height in cm, focal length in pixels
SMALL = (320, 180)                     # the brightness of the board is read from a small picture
AREA = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (75, 75))[::2, ::2].copy()
STEPS = np.linspace(0.05, 0.95, 60)
COS40 = float(np.cos(np.radians(40)))
CLOCKWISE = True                       # a line that crosses in front of the car: go right. False = the other way round the track, go left


def ink(img, top):
    """Share of the board's brightness from row top down, 1 = board, 0 = black. Red channel too: lamps make ink look grey on pink."""
    out = None
    for ch in (cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), img[:, :, 2]):
        small = cv2.resize(ch, SMALL, interpolation=cv2.INTER_AREA)
        board = cv2.resize(cv2.morphologyEx(small, cv2.MORPH_CLOSE, AREA), (640, 360))[top:]
        r = ch[top:].astype(np.float32) / np.maximum(board, 1)
        r[board < 55] = 1.0
        out = r if out is None else np.minimum(out, r)
    return out

def solid(piece, a):
    """How much of its own outline a piece of ink fills. A dash is one stroke: about 0.9. The "#1" written on the board: about 0.6."""
    edge = max(cv2.findContours(piece.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)[0], key=len)
    hull = cv2.convexHull(edge)
    return a / (cv2.contourArea(hull) + cv2.arcLength(hull, True) / 2 + 1)


def on_board(img, x, y, w, h, horizon):
    """Is the same board on both sides of this piece of ink? At the edge of a board there is floor on one side."""
    v = y + h / 2 - horizon
    a, b = int(max(2, 0.5 * v * v / (CAM_H * FOCAL))), int(max(3, 0.5 * v / CAM_H))      # half a centimetre in rows, in columns
    for ch in (img[:, :, 1], img[:, :, 2]):
        up, down = ch[max(y - a - 2, 0):y - a + 1, x:x + w], ch[y + h + a - 1:y + h + a + 2, x:x + w]
        left, right = ch[y:y + h, max(x - b - 2, 0):max(x - b + 1, 1)], ch[y:y + h, x + w + b - 1:x + w + b + 2]
        for p, q in ((up, down), (left, right)):
            if p.size and q.size:
                p, q = float(np.median(p)), float(np.median(q))
                if min(p, q) < 0.72 * max(p, q):
                    return False
    return True


def dashes(img, horizon=HORIZON):
    """[(u, v, scale, length cm, ink)] nearest first. scale = pixels per cm at that row."""
    top = horizon + 14                                     # above this row there is no floor
    r = ink(img, top)
    found = {}
    walls = np.zeros((360, 640), np.uint8)                 # long ink = the edge lines of the lanes
    for limit in (0.58, 0.72, 0.82):                       # black ink first, then pale ink; the darker find wins
        n, lab, st, mid = cv2.connectedComponentsWithStats((r < limit).astype(np.uint8), connectivity=8)
        for i in (np.nonzero(st[1:, 4] >= 12)[0] + 1).tolist():
            x, y, w, h, a = st[i].tolist()
            u, v = float(mid[i][0]), float(mid[i][1]) + top
            s = (v - horizon) / CAM_H                      # pixels per cm sideways at this row
            ahead = CAM_H * FOCAL / (max(y + top, horizon + 8) - horizon) - CAM_H * FOCAL / (y + top + h - horizon)
            length = float(np.hypot(ahead, w / s))         # in cm, because the dashes of the long white board are big
            side = x <= 1 or x + w >= 639
            if limit < 0.8 and ((side and a > 150) or (length > 9.0 and (w > 110 or a > 150))):
                walls[y + top:y + top + h, x:x + w][lab[y:y + h, x:x + w] == i] = 1
                continue
            if side or not 0.5 <= length <= 9.0 or a / s ** 2 > 14:
                continue
            if any(x - 2 <= q[0] <= x + w + 2 and y + top - 2 <= q[1] <= y + top + h + 2 for q in found.values()):
                continue                                   # the same dash, already found darker
            piece = (lab[y:y + h, x:x + w] == i)
            if a >= 60 and solid(piece, a) < 0.68:
                continue
            per_row = piece.sum(1)
            if not 0.15 <= np.median(per_row[per_row > 0]) / s <= 6.0:             # width in cm
                continue
            if not on_board(img, x, y + top, w, h, horizon):
                continue
            found[(limit, i)] = (u, v, s, length, float(r[y:y + h, x:x + w][piece].mean()))
    return sorted(found.values(), key=lambda q: -q[1]), walls

def floor(u, v, horizon=HORIZON):
    x = CAM_H * FOCAL / max(v - horizon, 1.0)
    return x, -(u - 320.0) * x / FOCAL                     # cm ahead, cm to the left


def middle_line(img, horizon=HORIZON, left_ok=False):
    """The dashed line as [(cm ahead, cm left, u, v)], nearest first. Empty list = not seen.
    left_ok = the car is following a left bend right now, so a line that leads far to the left is fine."""
    D, walls = dashes(img, horizon)
    D = [q for q in D if q[1] > horizon + 16]
    N = len(D)
    if N < 3:
        return []
    P = [floor(q[0], q[1], horizon) for q in D]
    G = [[float(np.hypot(p[0] - q[0], p[1] - q[1])) for q in P] for p in P]        # all distances, cm
    far = [float(np.hypot(*p)) for p in P]
    near = [sorted((k for k in range(N) if k != i and 1.4 <= G[i][k] <= 11.0), key=lambda k: G[i][k]) for i in range(N)]
    best, best_score, known = [], 0.0, {}

    def crosses(i, k):
        """A solid edge line between two dashes: they are not in the same lane."""
        if (i, k) not in known:
            u = (D[i][0] + STEPS * (D[k][0] - D[i][0])).astype(int)
            v = (D[i][1] + STEPS * (D[k][1] - D[i][1])).astype(int)
            known[(i, k)] = bool(walls[v, u].any())
        return known[(i, k)]

    def grow(path):
        nonlocal best, best_score
        i = path[-1]
        if len(path) >= 3:
            steps = [G[a][b] for a, b in zip(path, path[1:])]
            m = sum(steps) / len(steps)
            even = (sum((q - m) ** 2 for q in steps) / len(steps)) ** 0.5 / m
            dark = sum(1 - D[k][4] for k in path[:3]) / 3
            score = (min(len(path), 5) + 3 * dark - 2.5 * even) - 0.18 * far[path[0]] - 0.12 * abs(P[path[0]][1])
            a, b = P[path[0]], P[path[2]]
            way = float(np.degrees(np.arctan2(b[1] - a[1], b[0] - a[0])))          # where the line leads: 0 = ahead, 90 = left, -90 = right
            way = -way if CLOCKWISE else way                                       # now + = the way round the track
            score -= (0.1 * max(0.0, -way - 90.0) if left_ok else 0.2 * max(0.0, -way - 45.0)) + 0.1 * max(0.0, way - 105.0)
            if sorted(D[k][3] for k in path[:3])[1] < 1.0:                         # specks shorter than 1 cm are no dashes
                score = 0.0
            if sum(D[k][4] < 0.70 for k in path) < 2 or D[path[0]][4] > 0.68:      # a joint in the floor is only a little darker
                score = 0.0
            if score > best_score:
                best, best_score = list(path), score
        if len(path) >= 6:
            return
        for k in [k for k in near[i] if k not in path][:4]:
            if crosses(i, k):
                continue
            if len(path) >= 2:
                j = path[-2]
                turn = (P[i][0] - P[j][0]) * (P[k][0] - P[i][0]) + (P[i][1] - P[j][1]) * (P[k][1] - P[i][1])
                if turn < COS40 * G[j][i] * G[i][k]:
                    continue
                if not 0.4 < G[i][k] / G[j][i] < 2.5:
                    continue
            grow(path + [k])

    for i in sorted(range(N), key=lambda k: far[k])[:5]:
        if far[i] <= 18 and D[i][4] < 0.72:
            grow([i])
    if best:                                               # begin at the dash that is nearest to the car
        best = best[min(int(np.argmin([far[k] for k in best])), len(best) - 2):]
    return [(P[k][0], P[k][1], D[k][0], D[k][1]) for k in best]