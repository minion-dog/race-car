"""Finds the dashed middle line in one 640x360 camera picture. Written from zero, 24 Dec 2026.

Idea: 1. everything clearly darker than the board around it is ink  2. a dash is a short piece of ink, an edge line is a long one
3. the middle line = dashes that stand one behind the other. Sizes are only compared loosely, because every board is hand drawn."""
import cv2
import numpy as np

HORIZON = 197          # picture row where the floor ends
CAM_H, FOCAL = 3.1, 270.0     # lens height in cm, focal length in pixels
AREA = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (75, 75))


def ink(img):
    """Share of the board's brightness, 1 = board, 0 = black. Red channel too: lamps make ink look grey on pink."""
    out = None
    for ch in (cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), img[:, :, 2]):
        small = cv2.resize(ch, (320, 180), interpolation=cv2.INTER_AREA)
        board = cv2.resize(cv2.morphologyEx(small, cv2.MORPH_CLOSE, AREA[::2, ::2].copy()), (640, 360))
        r = ch.astype(np.float32) / np.maximum(board, 1)
        r[board < 55] = 1.0
        out = r if out is None else np.minimum(out, r)
    return out


def dashes(img, horizon=HORIZON):
    """[(u, v, scale, length cm, ink)] nearest first. scale = pixels per cm at that row."""
    r = ink(img)
    found = {}
    walls = np.zeros((360, 640), np.uint8)                 # long ink = the edge lines of the lanes
    for limit in (0.58, 0.72, 0.82):                       # black ink first, then pale ink; the darker find wins
        dark = (r < limit).astype(np.uint8)
        dark[:horizon + 14] = 0
        n, lab, st, mid = cv2.connectedComponentsWithStats(dark, connectivity=8)
        for i in range(1, n):
            x, y, w, h, a = st[i]
            if a < 12:
                continue
            if limit < 0.8 and (w > 110 or a > 1500 or ((x <= 1 or x + w >= 639) and a > 150)):
                walls[y:y + h, x:x + w][lab[y:y + h, x:x + w] == i] = 1
                continue
            if x <= 1 or x + w >= 639:
                continue
            u, v = mid[i]
            s = (v - horizon) / CAM_H                      # pixels per cm sideways at this row
            piece = (lab[y:y + h, x:x + w] == i)
            per_row = piece.sum(1)
            wide = np.median(per_row[per_row > 0]) / s     # cm
            ahead = CAM_H * FOCAL / (max(y, horizon + 8) - horizon) - CAM_H * FOCAL / (y + h - horizon)
            length = float(np.hypot(ahead, w / s))
            if not (0.15 <= wide <= 6.0 and 0.5 <= length <= 9.0) or a / s ** 2 > 14:
                continue
            if any(abs(u - q[0]) < 0.8 * s and abs(v - q[1]) < max(h, 6) for q in found.values()):
                continue
            found[(limit, i)] = (float(u), float(v), float(s), length, float(r[y:y + h, x:x + w][piece].mean()))
    return sorted(found.values(), key=lambda q: -q[1]), walls


def floor(u, v, horizon=HORIZON):
    x = CAM_H * FOCAL / max(v - horizon, 1.0)
    return x, -(u - 320.0) * x / FOCAL                     # cm ahead, cm to the left


def middle_line(img, horizon=HORIZON):
    """The dashed line as [(cm ahead, cm left, u, v)], nearest first. Empty list = not seen."""
    D, walls = dashes(img, horizon)
    D = [q for q in D if q[1] > horizon + 16]
    P = [np.array(floor(q[0], q[1], horizon)) for q in D]
    best, best_score = [], 0.0

    def crosses(i, k):
        """A solid edge line between two dashes: they are not in the same lane."""
        t = np.linspace(0.05, 0.95, 60)
        u = (D[i][0] + t * (D[k][0] - D[i][0])).astype(int)
        v = (D[i][1] + t * (D[k][1] - D[i][1])).astype(int)
        return bool(walls[v, u].any())

    def grow(path):
        nonlocal best, best_score
        i = path[-1]
        if len(path) >= 3:
            steps = [np.linalg.norm(P[b] - P[a]) for a, b in zip(path, path[1:])]
            even = np.std(steps) / np.mean(steps)
            dark = np.mean([1 - D[k][4] for k in path[:3]])
            near = np.linalg.norm(P[path[0]])
            score = (min(len(path), 5) + 3 * dark - 2.5 * even) - 0.18 * near - 0.12 * abs(P[path[0]][1])
            if sum(D[k][4] < 0.70 for k in path) < 2 or D[path[0]][4] > 0.68:      # a joint in the floor is only a little darker
                score = 0.0
            if score > best_score:
                best, best_score = list(path), score
        if len(path) >= 6:
            return
        nxt = sorted((k for k in range(len(D)) if k not in path and 1.4 <= np.linalg.norm(P[k] - P[i]) <= 11.0),
                     key=lambda k: np.linalg.norm(P[k] - P[i]))[:4]
        for k in nxt:
            if crosses(i, k):
                continue
            if len(path) >= 2:
                a, b = P[i] - P[path[-2]], P[k] - P[i]
                if a @ b < np.cos(np.radians(40)) * np.linalg.norm(a) * np.linalg.norm(b):
                    continue
                if not 0.4 < np.linalg.norm(b) / np.linalg.norm(a) < 2.5:
                    continue
            grow(path + [k])

    for i in sorted(range(len(D)), key=lambda k: np.linalg.norm(P[k]))[:5]:
        if np.linalg.norm(P[i]) <= 18 and D[i][4] < 0.72:
            grow([i])
    return [(float(P[k][0]), float(P[k][1]), D[k][0], D[k][1]) for k in best]
