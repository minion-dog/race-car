"""The Race App's driver (v6, 20 Dec 2026).

What it does every camera frame:
  1. SEE    finds the board (by its colour), then thin dark lines on it; turns them into a small map
            seen from above (cm): solid lines = road edges, short blobs = the dashed centre line.
  2. FEEL   measures how fast the car really turns (the far background slides sideways) and how fast it
            really moves (points on the floor slide towards the car).
  3. THINK  the picture is LATE (about 0.25 s) and the steering is slow, so it first works out where the
            car is NOW from the commands it already sent, then tries many short futures ("roll-outs")
            from there and keeps the one that stays best between the lines.
  4. ACT    steering + throttle. Throttle holds a real speed in cm/s (more push in turns, a kick if stuck).

Numbers marked REAL were measured on real recordings (our car on the pink board, 20 Dec; the same car
model in the public repo of the classmate team Gashaw-ambaw: delay, speed per throttle byte, turning).
No code was taken from other teams."""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass

import cv2
import numpy as np


@dataclass
class Cam:
    """Flat-floor camera model at 640x360. REAL (our car, pink board, 20 Dec): horizon row 195,
    height 3.1 cm (from the 11.7 cm road), f about 270 px (from the dash spacing)."""
    w: int = 640
    h: int = 360
    f: float = 270.0
    cx: float = 320.0
    horizon: float = 195.0
    height_cm: float = 3.1

    def to_floor(self, u, v):
        dv = np.maximum(v - self.horizon, 1e-3)
        x = self.height_cm * self.f / dv
        y = -(u - self.cx) * x / self.f
        return x, y

    def to_image(self, x, y):
        x = np.maximum(x, 1e-3)
        return self.cx - y * self.f / x, self.horizon + self.height_cm * self.f / x


# ----------------------------------------------------------------------------------------------
#  1. SEE
# ----------------------------------------------------------------------------------------------
class Map:
    """What one frame showed, seen from above. Grid cells of RES cm; x ahead of the camera, y left."""
    RES = 0.5
    X0, X1 = 4.0, 50.0
    Y1 = 34.0                      # y from -Y1 .. +Y1

    def __init__(self):
        self.nx = int(round((self.X1 - self.X0) / self.RES))
        self.ny = int(round(2 * self.Y1 / self.RES))
        self.solid = np.zeros((self.nx, self.ny), bool)       # road edge lines
        self.dash = np.zeros((self.nx, self.ny), bool)        # dashed centre line
        self.off = np.zeros((self.nx, self.ny), bool)         # seen, and NOT board (floor, bags)
        self.seen = np.zeros((self.nx, self.ny), bool)        # inside the picture
        self.unk = np.zeros((self.nx, self.ny), bool)         # line pieces that are neither (cut off by the picture edge, odd shapes)
        self.d_edge = None                                     # cm to the nearest solid line / off-board
        self.d_dash = None
        self.dashes = np.zeros((0, 2))                         # dash centres (cm)
        self.n_solid = 0
        self.n_row = 0                                         # dashes that stand in a row
        self.blob = np.zeros((self.nx, self.ny), bool)         # thick clutter (not a line)

    def cell(self, x, y):
        i = np.clip(((np.asarray(x) - self.X0) / self.RES).astype(int), 0, self.nx - 1)
        j = np.clip(((self.Y1 - np.asarray(y)) / self.RES).astype(int), 0, self.ny - 1)
        return i, j

    def inside(self, x, y):
        return (x >= self.X0) & (x < self.X1) & (np.abs(y) < self.Y1)


class Eyes:
    def __init__(self, cam: Cam):
        self.cam = cam
        self.board_ref = None          # board colour of this frame (Lab)
        self.good_ref = None           # colour of the last frame that showed a road
        self._grid_for = None
        self.line_px = None            # picture mask of the lines (for drawing)
        self.board_px = None
        self.kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (27, 27))
        self.kernel_near = cv2.getStructuringElement(cv2.MORPH_RECT, (71, 71))
        self.near_cm = 18.0          # up to here lines are sampled 4x per cell
        self.far_cm = 28.0           # lines are only believed up to here
        self.use_near_kernel = True
        self.coloured = True

    def _grid(self):
        cam = self.cam
        key = (cam.f, cam.cx, cam.horizon, cam.height_cm)
        if self._grid_for == key:
            return
        m = Map()
        xs = m.X0 + (np.arange(m.nx) + 0.5) * m.RES
        ys = m.Y1 - (np.arange(m.ny) + 0.5) * m.RES
        X, Y = np.meshgrid(xs, ys, indexing="ij")
        u, v = cam.to_image(X, Y)
        self.mu, self.mv = u.astype(np.float32), v.astype(np.float32)
        self.valid = (u >= 0) & (u <= cam.w - 1) & (v <= cam.h - 1) & (v >= cam.horizon + 2)
        # four sample points per cell for the LINES: a 5 mm line must not slip between two cell centres
        xs4 = m.X0 + (np.arange(2 * m.nx) + 0.5) * m.RES / 2
        ys4 = m.Y1 - (np.arange(2 * m.ny) + 0.5) * m.RES / 2
        X4, Y4 = np.meshgrid(xs4, ys4, indexing="ij")
        u4, v4 = cam.to_image(X4, Y4)
        self.mu4, self.mv4 = u4.astype(np.float32), v4.astype(np.float32)
        self.near_rows = max(0, int(round((self.near_cm - m.X0) / m.RES)))
        inner = cv2.erode(self.valid.astype(np.uint8), np.ones((5, 5), np.uint8), borderValue=0) > 0
        self.vborder = self.valid & ~inner                      # the rim of what the camera can see
        self._grid_for = key

    def board_mask(self, small, ref=None):
        """The board = the big area that has the colour of the floor right in front of the car."""
        cam = self.cam
        q = cv2.resize(small, (cam.w // 2, cam.h // 2), interpolation=cv2.INTER_AREA)
        lab = cv2.cvtColor(q, cv2.COLOR_BGR2LAB).astype(np.float32)
        H, W = lab.shape[:2]
        patch = lab[int(H * 0.80):int(H * 0.97), int(W * 0.36):int(W * 0.64)].reshape(-1, 3)
        bright = patch[patch[:, 0] >= np.percentile(patch[:, 0], 35)]
        seed = np.median(bright, axis=0)
        self.board_ref = seed if ref is None else ref
        L0, a0, b0 = self.board_ref
        chroma0 = float(np.hypot(a0 - 128, b0 - 128))
        dC = np.hypot(lab[..., 1] - a0, lab[..., 2] - b0)
        self.coloured = chroma0 > 12
        if chroma0 > 12:        # a coloured board (pink): the colour decides, light and shade don't matter much
            m = (dC < max(9.0, 0.6 * chroma0)) & (lab[..., 0] > 0.40 * L0)
        else:                   # a white / grey board: brightness decides
            m = (dC < 16.0) & (lab[..., 0] > 0.66 * L0)       # REAL white board 20 Dec: paper 0.79-1.0 of the seed, floor 0.55
        m = m.astype(np.uint8)
        m[: int(self.cam.horizon / 2) + 1] = 0
        m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15)))
        n, lab_c, st, _ = cv2.connectedComponentsWithStats(m, 8)
        if n <= 1:
            return np.zeros((cam.h, cam.w), np.uint8)
        band = lab_c[int(H * 0.80):, int(W * 0.25):int(W * 0.75)]
        ids, cnt = np.unique(band[band > 0], return_counts=True)
        if len(ids) == 0:
            return np.zeros((cam.h, cam.w), np.uint8)
        keep = (lab_c == ids[np.argmax(cnt)]).astype(np.uint8)
        # holes (dashes, glare) belong to the board
        inv = 1 - keep
        n2, l2, st2, _ = cv2.connectedComponentsWithStats(inv, 4)
        for i in range(1, n2):
            x, y, w, h, a = st2[i]
            if x > 0 and y > 0 and x + w < W and y + h < H and a < 0.02 * H * W:
                keep[l2 == i] = 1
        return cv2.resize(keep, (cam.w, cam.h), interpolation=cv2.INTER_NEAREST)

    def look(self, small) -> Map:
        """small: BGR picture 640x360."""
        cam = self.cam
        self._grid()
        gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
        top = int(cam.horizon)
        bh = np.zeros_like(gray)
        bh[top:] = cv2.morphologyEx(gray[top:], cv2.MORPH_BLACKHAT, self.kernel)
        board = self.board_mask(small)
        if self.good_ref is not None and (bh[board > 0] > 25).sum() < 40:
            # nothing line-like on "the board" (car half off it, or lifted): try the colour that worked before
            alt = self.board_mask(small, self.good_ref)
            if (bh[alt > 0] > 25).sum() >= 40:
                board = alt
        # how bright the board is around each pixel decides how dark a "line" must be
        wsum = cv2.blur(board.astype(np.float32), (41, 41))
        ref = cv2.blur(np.where(board > 0, gray, 0).astype(np.float32), (41, 41)) / np.maximum(wsum, 1e-3)
        # A line right next to the board's rim has dark FLOOR behind it, and then it is no longer a thin dark thing.
        # So paint everything beyond the rim in the board's own brightness first; the rim itself stays as a thin
        # dark band, which is right: the end of the board is a wall too.
        wide = cv2.dilate(board, np.ones((7, 7), np.uint8))
        g2 = np.where(wide > 0, gray, np.where(wsum > 0.02, ref, gray)).astype(np.uint8)
        far_fill = cv2.blur(np.where(board > 0, gray, 0).astype(np.float32), (161, 61)) / np.maximum(cv2.blur(board.astype(np.float32), (161, 61)), 1e-3)
        g2 = np.where((wide == 0) & (wsum <= 0.02), far_fill, g2).astype(np.uint8)
        bh[top:] = cv2.morphologyEx(g2[top:], cv2.MORPH_BLACKHAT, self.kernel)
        near_row = int(cam.horizon + cam.height_cm * cam.f / 13.0)          # floor nearer than ~13 cm
        if self.use_near_kernel and near_row < cam.h - 8:
            lo = max(top, near_row - 40)
            big = cv2.morphologyEx(g2[lo:], cv2.MORPH_BLACKHAT, self.kernel_near)
            bh[near_row:] = np.maximum(bh[near_row:], big[near_row - lo:])
        lines = ((bh.astype(np.float32) > np.maximum(11.0, 0.17 * ref)) & (wide > 0)).astype(np.uint8)
        self.line_px, self.board_px = lines, board
        # the clear, separate marks in the picture are the centre-line dashes; everything else is "line"
        dash_px, D = self._dashes_img(lines)
        self.dash_px = dash_px
        rest = lines & (1 - dash_px)
        m = Map()
        lmask = cv2.morphologyEx(self._to_map(rest, m), cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
        lmask[int((self.far_cm - m.X0) / m.RES):] = 0           # farther away all lines run together: not used
        # A LINE is thin. A patch that is 2.5 cm or more in every direction is clutter (things beyond the board,
        # many far lines melted together): it must not become a wall across the road.
        bm0 = cv2.remap(board * 255, self.mu, self.mv, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
        off0 = cv2.dilate(((bm0 < 128) & self.valid).astype(np.uint8), np.ones((7, 7), np.uint8))
        thick = cv2.morphologyEx(lmask, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
        if thick.any():
            thick = cv2.dilate(thick, np.ones((3, 3), np.uint8))
            nb, lb = cv2.connectedComponents(thick, connectivity=8)
            at_rim = np.zeros(nb, bool)
            at_rim[np.unique(lb[off0 > 0])] = True              # a thick band along the END of the board is a real wall: keep it
            at_rim[0] = True
            junk = ~at_rim[lb]
            if not self.coloured:                               # white board: its far end cannot be told from the bright floor.
                far_rows = int((12.0 - m.X0) / m.RES)           # REAL 20 Dec 19:01: far clutter stood as a 'wall' 15 cm ahead
                nearest = np.full(nb, 10 ** 6)
                ri, _ = np.nonzero(lb)
                np.minimum.at(nearest, lb[lb > 0], ri)
                junk |= (nearest > far_rows)[lb] & (lb > 0)
            m.blob = junk
            lmask[junk] = 0
        dmask = self._to_map(dash_px, m)
        bm = cv2.remap(board * 255, self.mu, self.mv, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
        m.seen = self.valid
        off = ((bm < 128) & self.valid).astype(np.uint8)
        off = cv2.morphologyEx(off, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
        m.off = off > 0
        self._classify(m, lmask, dmask, D)
        if m.n_solid >= 1 and len(m.dashes) >= 2:
            self.good_ref = self.board_ref if self.good_ref is None else 0.8 * self.good_ref + 0.2 * self.board_ref
        return m

    def _to_map(self, mask_img, m: Map):
        """Picture mask -> floor grid. Near the car 4 samples per cell (a 5 mm line must not slip between two cells)."""
        lm = cv2.remap(mask_img * 255, self.mu, self.mv, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
        nn = self.near_rows
        if nn > 0:
            lm4 = cv2.remap(mask_img * 255, self.mu4[: 2 * nn], self.mv4[: 2 * nn], cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
            lm[:nn] = lm4.reshape(nn, 2, m.ny, 2).max(axis=(1, 3))
        return ((lm > 90) & self.valid).astype(np.uint8)

    def _dashes_img(self, lines):
        """Dashes, found IN THE PICTURE (where they are still clearly apart): a small mark with free ends.
        Returns the mask and a list (x, y, angle, length, width) on the floor in cm."""
        cam = self.cam
        far_row = int(cam.horizon + cam.height_cm * cam.f / 26.0)     # beyond ~26 cm the gaps close up: cannot tell there
        n, lab, st, _ = cv2.connectedComponentsWithStats(lines, 8)
        dash_px = np.zeros_like(lines)
        D = []
        self.n_specks = int(((st[1:, cv2.CC_STAT_AREA] < 25) & (st[1:, cv2.CC_STAT_TOP] >= far_row)).sum())     # a speckled floor has dozens
        for i in range(1, n):
            x0, y0, w, h, area = st[i]
            if area < 25 or area > 7000 or y0 < far_row or min(w, h) < 4:      # a 1-2 px sliver far away can be anything
                continue
            if x0 <= 1 or x0 + w >= cam.w - 1:                          # runs out of the picture sideways: an edge line
                continue
            ys, xs = np.nonzero(lab[y0:y0 + h, x0:x0 + w] == i)
            X, Y = cam.to_floor(xs + x0, ys + y0)
            cx_, cy_ = float(X.mean()), float(Y.mean())
            ax, ay = X - cx_, Y - cy_
            ang = 0.5 * np.arctan2(2 * float((ax * ay).mean()), float((ax * ax).mean() - (ay * ay).mean()))
            dx, dy = np.cos(ang), np.sin(ang)
            pl = ax * dx + ay * dy
            pw = -ax * dy + ay * dx
            length, width = float(pl.max() - pl.min()), float(pw.max() - pw.min())
            if length > 7.5 or length < 0.8 or width > 2.8:
                continue
            dash_px[ys + y0, xs + x0] = 1
            D.append((cx_ + dx * (pl.max() + pl.min()) / 2, cy_ + dy * (pl.max() + pl.min()) / 2, ang, length, width))
        return dash_px, D

    def _classify(self, m: Map, lmask, dmask, D):
        """What is a wall? Long thin lines = edges. The dashes were already taken out in the picture.
        Then the centre line is followed outwards from the dashes: far away they melt into a thin streak that looks
        like an edge, but it lies straight ahead of a dash and runs the same way (a wall never does: dashes run
        alongside the edges, 6 cm away, and meet the outer wall of a bend only after 12 cm, at 50 degrees)."""
        R = m.RES
        m.dash = dmask > 0
        keepd = [d for d in D if m.X0 <= d[0] < m.X1 and abs(d[1]) < m.Y1]
        m.dashes = np.array([(d[0], d[1]) for d in keepd]) if keepd else np.zeros((0, 2))
        n, lab, st, cen = cv2.connectedComponentsWithStats(lmask, 8)
        if n <= 1:
            self.dbg = None
            self._distances(m)
            return
        ii, jj = np.nonzero(lab)
        L = lab[ii, jj]
        x = m.X0 + (ii + 0.5) * R
        y = m.Y1 - (jj + 0.5) * R
        cnt = np.bincount(L, minlength=n).astype(float)
        c = np.maximum(cnt, 1)
        mx, my = np.bincount(L, x, n) / c, np.bincount(L, y, n) / c
        vxx = np.bincount(L, x * x, n) / c - mx * mx
        vyy = np.bincount(L, y * y, n) / c - my * my
        vxy = np.bincount(L, x * y, n) / c - mx * my
        tr, det = vxx + vyy, vxx * vyy - vxy * vxy
        disc = np.sqrt(np.maximum(tr * tr / 4 - det, 0))
        length = 4 * np.sqrt(np.maximum(tr / 2 + disc, 0)) + R
        width = 4 * np.sqrt(np.maximum(tr / 2 - disc, 0)) + R
        ang = 0.5 * np.arctan2(2 * vxy, vxx - vyy)
        near = np.full(n, np.inf)
        np.minimum.at(near, L, x)
        cut = np.zeros(n, bool)
        cut[lab[self.vborder & (lab > 0)]] = True
        # an edge line is long and THIN; far away, crowded lines of other lanes melt into wide blobs: not used
        is_solid = (cnt >= 12) & (length > 9.0) & ((width <= 4.5) | (near < 22.0))
        is_solid[0] = False
        chain = np.zeros(n, bool)

        def march(ex, ey, ldx, ldy, me):
            sd = np.arange(0.5, 7.1, 0.5)
            for off in (0.0, 0.5, -0.5, 1.0, -1.0):
                qx = ex + ldx * sd - ldy * off
                qy = ey + ldy * sd + ldx * off
                ok = m.inside(qx, qy)
                qi, qj = m.cell(qx, qy)
                labs = lab[qi, qj][ok]
                labs = labs[(labs > 0) & (labs != me)]
                if len(labs):
                    return int(labs[0])
            return 0

        def same_way(f, ex, ey, ldx, ldy):
            s2 = np.flatnonzero(L == f)
            # a line that also runs ALONGSIDE the piece we come from (beside or behind its tip) is an edge of the
            # lane, not the centre line carrying on
            al = (x[s2] - ex) * ldx + (y[s2] - ey) * ldy
            la = -(x[s2] - ex) * ldy + (y[s2] - ey) * ldx
            if np.any((al < -2.0) & (np.abs(la) < 9.0)):
                return False
            dd = np.hypot(x[s2] - ex, y[s2] - ey)
            nearp = s2[dd <= dd.min() + 3.0]
            if len(nearp) < 3:
                return True
            tx, ty = x[nearp] - x[nearp].mean(), y[nearp] - y[nearp].mean()
            a2 = 0.5 * np.arctan2(2 * (tx * ty).mean(), (tx * tx).mean() - (ty * ty).mean())
            return abs((a2 - np.arctan2(ldy, ldx) + np.pi / 2) % np.pi - np.pi / 2) < np.radians(30)

        queue = []
        self.chain_log = {}
        # seeds: clear dashes that stand IN A ROW with another dash (a lone short mark may be a broken bit of an edge)
        in_row = np.zeros(len(D), bool)
        for a_i in range(len(D)):
            xa, ya, aa, la, wa = D[a_i]
            ca, sa = np.cos(aa), np.sin(aa)
            for b_i in range(len(D)):
                if b_i == a_i:
                    continue
                xb, yb, ab, lb, wb = D[b_i]
                al_ = abs((xb - xa) * ca + (yb - ya) * sa)
                la_ = abs(-(xb - xa) * sa + (yb - ya) * ca)
                gap = al_ - (la + lb) / 2
                if 0.2 < gap < 6.0 and la_ < 1.5 + 0.15 * al_ and abs((ab - aa + np.pi / 2) % np.pi - np.pi / 2) < np.radians(40):
                    in_row[a_i] = True
                    break
        m.n_row = int(in_row.sum())
        for k_, (dx_, dy_, a_, len_, wid_) in enumerate(D):
            if not in_row[k_] or len_ < 2.0 or len_ < 1.8 * wid_:
                continue
            ca, sa = np.cos(a_), np.sin(a_)
            for sg in (1.0, -1.0):
                ex, ey = dx_ + sg * ca * len_ / 2, dy_ + sg * sa * len_ / 2
                f = march(ex, ey, sg * ca, sg * sa, -1)
                if f and width[f] <= 3.0 and not chain[f] and same_way(f, ex, ey, sg * ca, sg * sa):
                    chain[f] = True
                    queue.append(f)
                    self.chain_log[f] = ('seed dash', round(dx_, 1), round(dy_, 1), round(len_, 1), round(wid_, 1), round(float(np.degrees(a_))), round(ex, 1), round(ey, 1))
        done = set()
        while queue:                                          # a centre piece points on to the next one
            d = queue.pop()
            if d in done:
                continue
            done.add(d)
            if length[d] < 3.0 or length[d] < 2.5 * width[d]:
                continue                                      # too small to say which way it points
            sel = np.flatnonzero(L == d)
            ca, sa = np.cos(ang[d]), np.sin(ang[d])
            for sg in (1.0, -1.0):
                pr_ = (x[sel] - mx[d]) * ca * sg + (y[sel] - my[d]) * sa * sg
                tipm = pr_ >= pr_.max() - 3.0
                tip = sel[tipm]
                k = int(np.argmax(pr_[tipm]))
                ex, ey = x[tip][k], y[tip][k]
                if len(tip) >= 4:
                    tx, ty = x[tip] - x[tip].mean(), y[tip] - y[tip].mean()
                    a_loc = 0.5 * np.arctan2(2 * (tx * ty).mean(), (tx * tx).mean() - (ty * ty).mean())
                    ldx, ldy = np.cos(a_loc), np.sin(a_loc)
                    if ldx * ca * sg + ldy * sa * sg < 0:
                        ldx, ldy = -ldx, -ldy
                else:
                    ldx, ldy = ca * sg, sa * sg
                f = march(ex, ey, ldx, ldy, d)
                if f and width[f] <= 3.0 and not chain[f] and same_way(f, ex, ey, ldx, ldy):
                    chain[f] = True
                    queue.append(f)
                    self.chain_log[f] = ('from piece', d, round(float(length[d]), 1), round(float(width[d]), 1), round(float(ex), 1), round(float(ey), 1), round(float(np.degrees(np.arctan2(ldy, ldx)))))
        is_solid &= ~chain
        # a hand-drawn centre line has long strokes too (in the corners). An edge line never just ENDS in the middle of
        # the picture: a thin piece with both ends in view, up to 16 cm long, lying in the MIDDLE of a lane (real edge
        # lines along both its sides, about 6 cm away) is a centre stroke, not a wall.
        cand = is_solid & ~cut & (length <= 16.0) & (width <= 3.0)
        if cand.any():
            sure = (is_solid & ~cand)[lab]
            for s_ in np.flatnonzero(cand):
                sel = np.flatnonzero(L == s_)
                sel = sel[:: max(1, len(sel) // 12)]
                nx_, ny_ = -np.sin(ang[s_]), np.cos(ang[s_])
                offs = np.arange(3.5, 8.6, 0.5)
                both = 0
                for q in sel:
                    side = []
                    for sg in (1.0, -1.0):
                        qx, qy = x[q] + sg * nx_ * offs, y[q] + sg * ny_ * offs
                        ok = m.inside(qx, qy)
                        qi, qj = m.cell(qx, qy)
                        side.append(bool((sure[qi, qj] & ok).any()))
                    both += side[0] and side[1]
                if both >= 0.6 * len(sel):
                    is_solid[s_] = False
                    chain[s_] = True
                    self.chain_log[int(s_)] = ('sandwich',)
        far_only = is_solid & (near > 24.0)                     # only seen far away, at a grazing angle: not trusted as a wall
        is_solid &= ~far_only
        self.dbg = (lab, length, width, near, cut, is_solid.copy(), chain.copy(), cnt)
        m.solid = is_solid[lab]
        m.dash = m.dash | chain[lab]
        is_unk = ~is_solid & ~chain
        is_unk[0] = False
        m.unk = is_unk[lab]
        m.n_solid = int(is_solid.sum())
        self._distances(m)

    def _distances(self, m: Map):
        R = m.RES
        block = m.solid | m.off
        if block.any():
            m.d_edge = cv2.distanceTransform((~block).astype(np.uint8), cv2.DIST_L2, 3) * R
        else:
            m.d_edge = np.full(block.shape, 99.0, np.float32)
        if m.dash.any():
            m.d_dash = cv2.distanceTransform((~m.dash).astype(np.uint8), cv2.DIST_L2, 3) * R
        else:
            m.d_dash = np.full(block.shape, 99.0, np.float32)


def draw_map(m: Map, scale=4, plan=None, pose=None):
    """Top view for the screen / for checking: grey = not seen, white = board, red = edge lines,
    yellow = dashes, dark = floor. Car at the bottom, looking up."""
    img = np.full((m.nx, m.ny, 3), 60, np.uint8)
    img[m.seen] = (235, 235, 235)
    img[m.off] = (110, 110, 110)
    img[m.dash] = (0, 200, 255)
    img[m.solid] = (40, 40, 230)
    img = img[::-1]                                   # far at the top
    img = cv2.resize(img, (m.ny * scale, m.nx * scale), interpolation=cv2.INTER_NEAREST)

    def px(x, y):
        return int((m.Y1 - y) / m.RES * scale), int((m.X1 - x) / m.RES * scale)
    if plan is not None and len(plan) >= 2:
        pts = np.array([px(p[0], p[1]) for p in plan], np.int32)
        cv2.polylines(img, [pts], False, (0, 170, 0), 2, cv2.LINE_AA)
    if pose is not None:
        cv2.circle(img, px(pose[0], pose[1]), 4, (255, 0, 0), -1, cv2.LINE_AA)
    return img


# ----------------------------------------------------------------------------------------------
#  2. FEEL  (how the car really moves, measured from the picture)
# ----------------------------------------------------------------------------------------------
class Feel:
    """How the car really moves, from the picture alone.
    Turning: the far room slides sideways (measured on a cylinder view, so every column means the same angle).
    Moving:  the ends of the dashes on the floor slide towards the car. Each point is first PREDICTED from the
             last motion, then tracked, then checked backwards; one fit over all points gives the step."""

    def __init__(self, cam: Cam):
        self.cam = cam
        self.prev_gray = None
        self.prev_strip = None
        self.prev_line = None
        self.prev_t = None
        self.win = None
        self.period = 1 / 26.0    # s between camera frames (learned)
        self.yaw = 0.0            # rad/s, + = turning left
        self.v = 0.0              # cm/s
        self.v_ok_t = -9.0        # when the speed was last really measured
        self.yaw_ok = False
        self.n_pts = 0
        self.yaw_floor = 0.0
        self.dt_last = 0.0        # s between the last two pictures (beat-counted)
        self.raw3 = []
        # cylinder view of the room above the horizon: 256 columns over +-40 degrees
        self.CW, self.CH, self.PHI = 256, 60, np.radians(40.0)
        phi = (np.arange(self.CW) + 0.5) / self.CW * 2 * self.PHI - self.PHI
        hr = 10.0 + (np.arange(self.CH)[::-1] + 0.5) / self.CH * 120.0          # px above the horizon at the centre column
        self.cmap_x = np.tile((cam.cx + cam.f * np.tan(phi)).astype(np.float32), (self.CH, 1))
        self.cmap_y = (cam.horizon - hr[:, None] / np.cos(phi)[None, :]).astype(np.float32)
        self.dphi = 2 * self.PHI / self.CW

    def update(self, small, gray, t, line_px):
        cam = self.cam
        strip = cv2.remap(gray, self.cmap_x, self.cmap_y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE).astype(np.float32)
        if self.win is None:
            self.win = cv2.createHanningWindow((self.CW, self.CH), cv2.CV_32F)
        if self.prev_gray is not None and t > self.prev_t:
            raw = t - self.prev_t
            # frames come at a steady beat; the arrival time jitters. Count beats instead of trusting the clock.
            if 0.5 * self.period < raw < 1.6 * self.period:
                self.period += (raw - self.period) * 0.03
            dt = max(1, round(raw / self.period)) * self.period
            self.dt_last = dt if raw < 0.25 else 0.0
            (dx, dy), resp = cv2.phaseCorrelate(self.prev_strip, strip, self.win)
            yaw = dx * self.dphi / dt
            self.yaw_ok = resp > 0.06 and abs(yaw) < 5.0 and raw < 0.25
            fy = self._speed(gray, dt, t, yaw if self.yaw_ok else self.yaw) if raw < 0.25 else None
            if self.yaw_ok:
                self.yaw += (yaw - self.yaw) * 0.6
            elif fy is not None:
                self.yaw += (fy - self.yaw) * 0.5                               # the room is blank: use the floor's answer
        self.prev_gray, self.prev_strip, self.prev_t, self.prev_line = gray, strip, t, line_px
        return self.v, self.yaw

    def _speed(self, gray, dt, t, yaw_now):
        cam = self.cam
        self.n_pts = 0
        if self.prev_line is None:
            return None
        A = 3.5                                                               # camera is this far ahead of the rear axle
        # dash-like shapes only (on a long line a point can slide along it unnoticed), as seen in the PREVIOUS picture
        n, lab, st, _ = cv2.connectedComponentsWithStats(self.prev_line, 8)
        ok_id = np.zeros(n, bool)
        ok_id[1:] = (st[1:, cv2.CC_STAT_AREA] >= 6) & (st[1:, cv2.CC_STAT_AREA] <= 1400) & (st[1:, cv2.CC_STAT_WIDTH] < 110) & (st[1:, cv2.CC_STAT_HEIGHT] < 110)
        if not ok_id.any():
            return None
        mask = ok_id[lab].astype(np.uint8) * 255
        mask = cv2.dilate(mask, np.ones((7, 7), np.uint8))
        mask[: int(cam.horizon) + 22] = 0                                     # only the near floor (up to about 38 cm)
        p0 = cv2.goodFeaturesToTrack(self.prev_gray, 60, 0.03, 5, mask=mask, blockSize=5)
        if p0 is None or len(p0) < 4:
            return None
        p0 = p0.reshape(-1, 2)
        X0, Y0 = cam.to_floor(p0[:, 0], p0[:, 1])
        # where each point should be now, if the car kept moving as it did
        dth0, ds0 = yaw_now * dt, max(self.v, 0.0) * dt
        Xp = np.maximum(X0 - ds0 + dth0 * Y0, 1.0)
        Yp = Y0 - dth0 * (X0 + A)
        up, vp = cam.to_image(Xp, Yp)
        guess = np.c_[up, vp].astype(np.float32)
        lk = dict(winSize=(15, 15), maxLevel=1, criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 20, 0.02))
        p1, s1, _ = cv2.calcOpticalFlowPyrLK(self.prev_gray, gray, p0.reshape(-1, 1, 2), guess.reshape(-1, 1, 2).copy(), flags=cv2.OPTFLOW_USE_INITIAL_FLOW, **lk)
        pb, s2, _ = cv2.calcOpticalFlowPyrLK(gray, self.prev_gray, p1, p0.reshape(-1, 1, 2).copy(), flags=cv2.OPTFLOW_USE_INITIAL_FLOW, **lk)
        p1 = p1.reshape(-1, 2); pb = pb.reshape(-1, 2)
        good = (s1[:, 0] == 1) & (s2[:, 0] == 1) & (np.hypot(*(pb - p0).T) < 0.8) & (p1[:, 1] > cam.horizon + 12) \
            & (p1[:, 0] > 2) & (p1[:, 0] < cam.w - 3) & (p1[:, 1] < cam.h - 2)
        if good.sum() < 4:
            return None
        X0, Y0 = X0[good], Y0[good]
        X1, Y1 = cam.to_floor(p1[good, 0], p1[good, 1])
        keep = (X0 > 3.5) & (X0 < 30) & (X1 < 34)
        if keep.sum() < 4:
            return None
        X0, Y0, X1, Y1 = X0[keep], Y0[keep], X1[keep], Y1[keep]
        # one rigid step (forward ds, turn dth) for all points:  X1-X0 = -ds + dth*Y0 ;  Y1-Y0 = -dth*(X0+A)
        w = 1.0 / (1.0 + (X0 / 14.0) ** 2)
        ds, dth = ds0, dth0
        for _ in range(4):
            rx = (X1 - X0) - (-ds + dth * Y0)
            ry = (Y1 - Y0) - (-dth * (X0 + A))
            sc = 0.10 + 0.012 * X0                                            # cm: how exact a point at this distance can be
            wi = w / (1.0 + (rx / sc) ** 2 + (ry / (1.5 * sc)) ** 2)
            a11 = wi.sum(); a12 = -(wi * Y0).sum()
            a22 = (wi * (Y0 ** 2 + (X0 + A) ** 2)).sum()
            b1 = -(wi * (X1 - X0)).sum()
            b2 = (wi * (Y0 * (X1 - X0) - (X0 + A) * (Y1 - Y0))).sum()
            det = a11 * a22 - a12 * a12
            if det < 1e-9:
                return None
            ds = (b1 * a22 - a12 * b2) / det
            dth = (a11 * b2 - a12 * b1) / det
        rx = (X1 - X0) - (-ds + dth * Y0)
        inl = np.abs(rx) < 2.5 * (0.10 + 0.012 * X0)
        if inl.sum() < 4:
            return None
        v = ds / dt
        if -25 < v < 120:
            self.raw3 = (self.raw3 + [v])[-3:]
            vm = float(np.median(self.raw3))
            step = float(np.clip((vm - self.v) * 0.5, -3.0, 3.0))       # a 30 g car cannot jump in speed
            self.v += step
            self.v_ok_t = t
            self.n_pts = int(inl.sum())
            self.yaw_floor = dth / dt
            return dth / dt
        return None


# ----------------------------------------------------------------------------------------------
#  3 + 4. THINK and ACT
# ----------------------------------------------------------------------------------------------
DEFAULTS = {
    # REAL timing (Gashaw-ambaw team's recordings of this car model: a steering step shows in the picture
    # after ~0.25-0.3 s and is complete after ~0.45 s)
    "video_delay_s": 0.20,        # lens -> PC
    "cmd_delay_s": 0.07,          # PC -> wheels start to move
    "steer_tau_s": 0.18,          # the steering then turns in with this lag
    "cam_ahead_cm": 3.5,          # camera ahead of the rear axle (ruler, Gashaw team)
    "car_len_cm": 4.5,            # rear axle -> front of the car (for staying inside the lines)
    "r_lock_cm": 13.0,            # first guess of the full-lock turning radius; the pilot measures the real one in the first turn
    "dead_zone": 0.12,            # the steering does nothing for small commands (their car: ~10 of 50)
    "road_cm": 12.0,              # road width (measured by us on the pink board, 20 Dec)
    "cruise_cm_s": 14.0,          # wanted speed on the straight (+ / - keys)
    "turn_slow": 0.0,             # slower in turns? NO: this car turns WIDER when it crawls (Gashaw team: 17 cm at 0x93, 12 cm at 0x9A)
    # throttle bytes. REAL (Gashaw team, same model): rolls from 0x8E, 16 cm/s at 0x93, 33 cm/s at 0x9B.
    # OUR car, 20 Dec 18:10, fresh battery: 0xA0 and 0xFF both drive well (the crawl at 16:00 was the empty battery).
    # The pilot holds a measured SPEED, so the byte is found by itself; these are only the limits.
    "thr_lo": 0x88, "thr_hi": 0xC0, "thr_start": 0x91,
    "kick": 0xA0, "kick_more": 8, "kick_max": 0xC0, "kick_s": 1.6, "ramp_per_s": 12.0,   # start from rest: 0xA0 got OUR car going at 18:10 (v5), about 1 s after the command
    "turn_gas": 6.0,              # extra bytes at full lock (REAL: the car loses 20-45 % of its speed when it turns)
    "hold_s": 2.0,                # how long to keep the last plan when nothing is seen
    "wheelbase_cm": 4.0, "half_w_cm": 1.5,      # ruler (Gashaw team)
    "yaw_pred": 1,
    "plan_k": 0.85,               # plan as if the car turned 15 % wider than measured: it then turns in earlier, with room to spare
    "unk_cost": 1.2, "near_kernel": 0, "near_cm": 18.0,
    "robust": 0, "late_cm": 2.0, "wide": 0.82, "sharp": 1.2,   # plan for a car that turns a bit wider/later, and a bit sharper, than believed
    "horizon_cm": 48,             # how far ahead each try-out is driven (a U-turn must fit inside)
    "mem_s": 1.6,                 # remember a line this long after it left the picture (the inside of a turn is BESIDE the car)
}


class Pilot:
    def __init__(self, cam: Cam | None = None, cfg: dict | None = None):
        self.cfg = dict(DEFAULTS)
        if cfg:
            self.cfg.update({k: v for k, v in cfg.items() if k in DEFAULTS})
        self.cam = cam or Cam()
        self.eyes = Eyes(self.cam)
        self.eyes.use_near_kernel = bool(self.cfg["near_kernel"]); self.eyes.near_cm = float(self.cfg["near_cm"])
        self.feel = Feel(self.cam)
        self.hist = deque(maxlen=200)          # (time sent, u) ; u: +1 = full left
        self.u_prev = 0.0
        self.k_left = self.k_right = 1.0 / self.cfg["r_lock_cm"]
        self.SL = [3.0 * self.k_left, 3.0]     # running sums for the turning-circle fit (a weak first guess)
        self.SR = [3.0 * self.k_right, 3.0]
        self.thr = float(self.cfg["thr_start"])
        self.t_prev = None
        self.t_start = None
        self.still_t = 0.0
        self.v_slow = 0.0
        self.rolling = False; self.kicks = 0; self.kick_t = None; self.rest_until = -1.0; self.fast_n = 0; self.slow_t = 0.0
        self.roll_t = None
        self.power = None                      # 0..1: measured speed / the speed a healthy car has at the same throttle
        self.thr_lp = None
        self.chg = 0.0
        self.prev_q = None
        self.blind_since = None
        self.last_plan = None                  # (time, u1, u2, t_switch)
        self.map = None
        self.info = {}
        self.state = "GO"
        self.mem = np.zeros((0, 3))            # remembered line points: x, y (cm, camera frame), age (s)
        self.XE0 = -12.0                       # the planning grid also covers the floor beside and just behind the car
        self.d_ext = None
        self.d_unk = None
        U1 = np.array([-1, -.8, -.6, -.45, -.3, -.2, -.1, 0, .1, .2, .3, .45, .6, .8, 1.0])
        U2 = np.array([-1, -.6, -.3, 0, .3, .6, 1.0])
        self.U1, self.U2 = [a.ravel() for a in np.meshgrid(U1, U2, indexing="ij")]

    # ---- helpers ----
    def reset(self):
        """Call when a race starts (G) or the car was put back by hand."""
        self.hist.clear(); self.u_prev = 0.0
        self.thr = float(self.cfg["thr_start"])
        self.t_start = None; self.blind_since = None; self.last_plan = None; self.still_t = 0.0; self.v_slow = 0.0
        self.rolling = False; self.kicks = 0; self.kick_t = None; self.rest_until = -1.0; self.fast_n = 0; self.slow_t = 0.0
        self.roll_t = None; self.thr_lp = None
        self.feel.prev_gray = None; self.feel.v = 0.0; self.feel.yaw = 0.0
        self.state = "GO"
        self.mem = np.zeros((0, 3))

    def _u_at(self, t):
        u = 0.0
        for ts, uu in self.hist:
            if ts <= t:
                u = uu
            else:
                break
        return u

    def _k(self, u):
        return u * np.where(u > 0, self.k_left, self.k_right)

    def _predict(self, t_cap, t_eff, v, yaw=None):
        """Where is the rear axle when a command sent NOW starts to act, seen from where the picture was taken.
        The steering model says how the turning CHANGES; the picture says how much the car really turned."""
        c = self.cfg
        dt = 0.02
        kap = 0.0
        s = t_cap - 0.8
        while s < t_cap:
            u = self._u_at(s - c["cmd_delay_s"])
            kap += (u * (self.k_left if u > 0 else self.k_right) - kap) * min(1.0, dt / c["steer_tau_s"])
            s += dt
        off = 0.0
        if yaw is not None and v > 5.0 and c.get("yaw_pred", 1):
            off = float(np.clip(yaw / v - kap, -0.07, 0.07))
        x, y, th = -c["cam_ahead_cm"], 0.0, 0.0
        while s < t_eff:
            u = self._u_at(s - c["cmd_delay_s"])
            kap += (u * (self.k_left if u > 0 else self.k_right) - kap) * min(1.0, dt / c["steer_tau_s"])
            th += v * (kap + off) * dt
            x += v * np.cos(th) * dt
            y += v * np.sin(th) * dt
            s += dt
        return x, y, th, kap + off

    def _remember(self, m: Map, v, yaw, dt):
        """Carry the lines seen a moment ago along with the car, and build the planning grid (seen now + remembered)."""
        c = self.cfg
        A = c["cam_ahead_cm"]
        P = self.mem
        if dt <= 0 or dt > 0.25:
            P = np.zeros((0, 3))
        elif len(P):
            ds, dth = v * dt, yaw * dt
            xr = P[:, 0] + A - ds
            cs, sn = np.cos(dth), np.sin(dth)
            x = xr * cs + P[:, 1] * sn - A
            y = -xr * sn + P[:, 1] * cs
            age = P[:, 2] + dt
            ok = (age < c["mem_s"]) & (x > self.XE0) & (x < m.X1) & (np.abs(y) < m.Y1)
            x, y, age = x[ok], y[ok], age[ok]
            # where the camera looks NOW the picture is the truth: forget what was remembered there
            ins = m.inside(x, y)
            i, j = m.cell(x, y)
            drop = ins & m.seen[i, j]                      # (every age: old copies only thicken the lines)
            P = np.c_[x, y, age][~drop]
        # a piece the camera now sees only partly, lying where an edge line was a moment ago, is that edge line
        solid = m.solid
        if len(self.mem) and m.unk.any():
            Q = self.mem
            if 0 < dt <= 0.25:
                dsq, dthq = v * dt, yaw * dt
                xrq = Q[:, 0] + A - dsq
                qx = xrq * np.cos(dthq) + Q[:, 1] * np.sin(dthq) - A
                qy = -xrq * np.sin(dthq) + Q[:, 1] * np.cos(dthq)
                okq = m.inside(qx, qy) & (Q[:, 2] + dt < c["mem_s"])
                if okq.any():
                    mr = np.zeros((m.nx, m.ny), np.uint8)
                    qi, qj = m.cell(qx[okq], qy[okq])
                    mr[qi, qj] = 1
                    mr = cv2.dilate(mr, np.ones((5, 5), np.uint8)) > 0
                    up = m.unk & mr
                    if up.any():
                        solid = m.solid | up
        self.solid_now = solid
        # add what this picture shows (near part only: far lines are too rough to keep)
        ii, jj = np.nonzero(solid[: int((34.0 - m.X0) / m.RES)])
        if len(ii):
            new = np.c_[m.X0 + (ii + 0.5) * m.RES, m.Y1 - (jj + 0.5) * m.RES, np.zeros(len(ii))]
            P = np.vstack([P[P[:, 2] > 0.0], new]) if len(P) else new
        if len(P) > 6000:
            P = P[np.argsort(P[:, 2])[:6000]]
        self.mem = P
        # planning grid
        off_rows = int(round((m.X0 - self.XE0) / m.RES))
        block = np.zeros((off_rows + m.nx, m.ny), bool)
        block[off_rows:] = solid | m.off
        if len(P):
            i = ((P[:, 0] - self.XE0) / m.RES).astype(int)
            j = ((m.Y1 - P[:, 1]) / m.RES).astype(int)
            ok = (i >= 0) & (i < block.shape[0]) & (j >= 0) & (j < m.ny)
            block[i[ok], j[ok]] = True
        self.block_ext = block
        unk = m.unk & ~solid
        self.d_unk = cv2.distanceTransform((~unk).astype(np.uint8), cv2.DIST_L2, 3) * m.RES if unk.any() else None
        if block.any():
            self.d_ext = cv2.distanceTransform((~block).astype(np.uint8), cv2.DIST_L2, 3) * m.RES
        else:
            self.d_ext = np.full(block.shape, 99.0, np.float32)

    def _d(self, m: Map, x, y):
        """cm from (x, y) to the nearest line (seen or remembered). Unknown floor counts as free."""
        i = ((x - self.XE0) / m.RES).astype(int)
        j = ((m.Y1 - y) / m.RES).astype(int)
        ok = (i >= 0) & (i < self.d_ext.shape[0]) & (j >= 0) & (j < m.ny)
        return np.where(ok, self.d_ext[np.clip(i, 0, self.d_ext.shape[0] - 1), np.clip(j, 0, m.ny - 1)], 9.0)

    def _steer_m(self, t):
        """What the front wheels were doing at time t (-1 .. +1), from the commands sent and the steering lag."""
        c = self.cfg
        dt = 0.02
        mm = 0.0
        q = t - 0.8
        while q < t:
            mm += (self._u_at(q - c["cmd_delay_s"]) - mm) * min(1.0, dt / c["steer_tau_s"])
            q += dt
        return mm

    def _learn_turning(self, t_cap, v, yaw, trusted=True):
        """The car's real turning circle: compare how fast the picture turned with what the wheels were doing then.
        Every frame with clear steering counts (not only full lock), left and right kept apart."""
        if not trusted or v < 6.0 or not self.feel.yaw_ok:
            return
        mm = self._steer_m(t_cap)
        if abs(mm) < 0.35:
            return
        kap = yaw / v
        if np.sign(kap) != np.sign(mm):
            return
        S = self.SL if mm > 0 else self.SR
        S[0] = 0.985 * S[0] + abs(kap) * abs(mm)
        S[1] = 0.985 * S[1] + mm * mm
        k = float(np.clip(S[0] / S[1], 1 / 30.0, 1 / 5.0))
        if mm > 0:
            self.k_left = k
        else:
            self.k_right = k

    # ---- one frame ----
    def step(self, frame, t):
        """frame: BGR picture from the car (any size). t: time it ARRIVED (s).
        Returns (wheel 0..100 where 0 = full left, throttle byte 0x80.., info)."""
        c = self.cfg
        cam = self.cam
        small = frame if frame.shape[1] == cam.w else cv2.resize(frame, (cam.w, cam.h), interpolation=cv2.INTER_AREA)
        gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
        if self.t_start is None:
            self.t_start = t
        dt = 0.04 if self.t_prev is None else float(np.clip(t - self.t_prev, 0.005, 0.3))
        self.t_prev = t
        m = self.eyes.look(small)
        self.map = m
        v_meas, yaw = self.feel.update(small, gray, t, self.eyes.line_px)
        # is anything moving in the picture at all? (works even when no dash is in view)
        q = cv2.resize(gray[int(cam.horizon) + 4:], (160, 40), interpolation=cv2.INTER_AREA).astype(np.float32)
        if self.prev_q is not None:
            self.chg += (float(np.mean(np.abs(q - self.prev_q))) - self.chg) * 0.5
        self.prev_q = q
        v_fresh = (t - self.feel.v_ok_t) < 0.6
        moving = (v_fresh and v_meas > 3.0) or self.chg > 1.0
        v = float(np.clip(v_meas, 0.0, 60.0)) if v_fresh else (10.0 if moving else 0.0)
        t_cap = t - c["video_delay_s"]
        self._learn_turning(t_cap, v, yaw, v_fresh)
        self._remember(m, v, yaw, self.feel.dt_last)

        # a real road: an edge line, or dashes in a row - and not a speckled floor (REAL lab floor, 20 Dec: 450 specks
        # in the picture when the car stood beside the board; on both boards 50-200)
        have = (m.solid.any() or m.n_row >= 2) and self.eyes.n_specks < 280
        if have:
            self.blind_since = None
            x0, y0, th0, k0 = self._predict(t_cap, t + c["cmd_delay_s"], v, yaw if (v_fresh and v > 5.0) else None)
            u1, u2, plan, score, s_free = self._rollouts(m, x0, y0, th0, k0, max(v, 8.0))
            self.last_plan = (t, u1, u2, max(6.0, 0.45 * max(v, 8.0)) / max(v, 8.0))
            self.state = "GO"
        else:
            # nothing seen: keep doing what the last plan said (do NOT straighten the wheels)
            self.blind_since = self.blind_since or t
            plan, score, s_free = None, 9.0, 0.0
            x0, y0, th0 = -c["cam_ahead_cm"], 0.0, 0.0
            if self.last_plan is not None and t - self.blind_since < c["hold_s"]:
                tp, a1, a2, tsw = self.last_plan
                u1 = a1 if t - tp < tsw else a2
                u2 = a2
                self.state = "HOLD"
            else:
                u1 = u2 = 0.0
                self.state = "LOST"
        u = float(np.clip(u1, -1, 1))
        self.hist.append((t, u))
        self.u_prev = u

        # ---- throttle ----
        # REAL (20 Dec, the car's own camera): at 18:10 full manual throttle moved the car after 1 s; at 19:28 the SAME
        # command left it standing for 5 s and then it crawled at 5 cm/s. So how strongly the car answers a throttle byte
        # changes a lot with its battery (100 mAh, about 15 min). The start must therefore fit both a fresh car (a fixed
        # kick of 0xA0 throws a fresh car to 36 cm/s before the picture shows it - twin, 20 Dec) and a tired one:
        # from rest the throttle RISES from the remembered cruise level until the car rolls, then goes back to that level.
        # It started but could not keep rolling -> the cruise level was too low, remember a higher one.
        # At the top for kick_s and still standing -> the car has no power (say so), let go, try again.
        bright = float(np.mean(q)) + 1e-3
        pic_moves = 100.0 * self.chg / bright > 1.3            # REAL: standing 0.2-0.45 %, creeping 0.9 %, driving 1.8 %
        self.v_slow += ((v_meas if v_fresh else (10.0 if pic_moves else 0.0)) - self.v_slow) * min(1.0, dt / 0.6)
        self.fast_n = self.fast_n + 1 if (v_fresh and v_meas > 5.0) else 0
        if not self.rolling and (self.fast_n >= 2 or self.v_slow > 4.5):
            self.rolling = True
            self.roll_t = t
            self.kicks = 0
        elif self.rolling and self.v_slow < 2.0:
            self.slow_t += dt
            if self.slow_t > 1.0:
                self.rolling = False
                self.kick_t = None
                if self.roll_t is not None and t - self.roll_t < 4.0:
                    self.thr = float(min(self.thr + 4.0, c["thr_hi"]))
        else:
            self.slow_t = 0.0
        if self.state == "LOST":
            thr_byte = 0x80
            self.kick_t = None
        elif not self.rolling:
            if t < self.rest_until:
                thr_byte = 0x80                                   # let go completely before the next try
            else:
                if self.kick_t is None:
                    self.kick_t = t
                ramp = self.thr + c["ramp_per_s"] * (t - self.kick_t)
                thr_byte = int(min(ramp, c["kick_max"]))
                if ramp > c["kick_max"] + c["ramp_per_s"] * c["kick_s"]:      # at the top for kick_s: it did not start
                    self.kicks += 1
                    self.kick_t = None
                    self.rest_until = t + (0.5 if self.kicks < 3 else 2.0)
        else:
            v_t = c["cruise_cm_s"] * (1 - c["turn_slow"] * max(abs(u), abs(u2)) ** 2)
            if self.state == "HOLD":
                v_t = min(v_t, 10.0)
            err = v_t - v_meas
            if v_fresh:
                self.thr += 0.35 * err * dt                       # trim the throttle slowly towards the wanted speed
            self.thr = float(np.clip(self.thr, c["thr_lo"], c["thr_hi"]))
            boost = c["turn_gas"] * abs(u) + (float(np.clip(0.2 * err, -3.0, 3.0)) if v_fresh else 0.0)
            thr_byte = int(round(np.clip(self.thr + boost, c["thr_lo"], c["thr_hi"])))
        no_power = (not self.rolling) and self.kicks >= 1
        # ---- the car's POWER, measured from the drive itself (a battery gauge: this car does not report its battery) ----
        # REAL (classmates, same model, healthy car): rolls from 0x8E, 16.3 cm/s at 0x93, 32.8 cm/s at 0x9B.
        # power = measured speed / the speed a healthy car has at the throttle it was given (throttle of ~0.4 s ago).
        self.thr_lp = float(thr_byte) if self.thr_lp is None else self.thr_lp + (thr_byte - self.thr_lp) * min(1.0, dt / 0.4)
        if no_power:
            self.power = 0.0
        elif self.rolling and v_fresh and self.thr_lp > 0x90 and abs(u) < 0.5 and self.roll_t is not None and t - self.roll_t > 1.0:
            pw = float(np.clip(v_meas / (6.0 + 2.06 * (self.thr_lp - 0x8E)), 0.0, 1.3))
            self.power = pw if self.power is None else self.power + (pw - self.power) * min(1.0, dt / 2.5)
        # ---- steering byte: jump over the dead zone ----
        dz = c["dead_zone"]
        uo = 0.0 if abs(u) < 0.03 else float(np.sign(u) * (dz + (1 - dz) * abs(u)))
        wheel = float(np.clip(50.0 - 50.0 * uo, 0, 100))
        self.info = dict(state=self.state, v=v, v_fresh=v_fresh, yaw=yaw, u=u, u2=u2, thr=thr_byte, plan=plan, score=score,
                         free=s_free, pose=(x0, y0, th0), r_left=1 / self.k_left, r_right=1 / self.k_right,
                         n_solid=m.n_solid, n_dash=len(m.dashes), n_row=m.n_row, specks=self.eyes.n_specks, moving=moving, chg=self.chg,
                         no_power=no_power, kicks=self.kicks, rolling=self.rolling, power=self.power)
        return wheel, thr_byte, self.info

    def _outside(self, m: Map, x0, y0):
        """Is the car on the wrong side of an edge line? (the dashes are then behind a solid line)"""
        if len(m.dashes) < 2:
            return False
        d = m.dashes[np.argmin(np.hypot(m.dashes[:, 0] - x0, m.dashes[:, 1] - y0))]
        n = max(2, int(np.hypot(d[0] - x0, d[1] - y0) / 0.5))
        xs, ys = np.linspace(max(x0, m.X0), d[0], n), np.linspace(y0, d[1], n)
        i, j = m.cell(xs, ys)
        return bool(m.solid[i, j].any())

    def _sim(self, m: Map, x0, y0, th0, k0, v, kscale, allowed, S):
        """Drive all try-outs through the planning grid with one version of the car (kscale: how sharply it turns)."""
        c = self.cfg
        N = len(self.U1)
        ds = 1.0
        s1 = max(6.0, 0.45 * v)
        tau_d = max(c["steer_tau_s"] * v, 0.5)             # steering lag as a distance
        x = np.full(N, x0); y = np.full(N, y0); th = np.full(N, th0); kap = np.full(N, k0)
        K1, K2 = self._k(self.U1) * kscale, self._k(self.U2) * kscale
        half = c["road_cm"] / 2
        L, hw = c["wheelbase_cm"], c["half_w_cm"]
        d0 = self._d(m, np.array([x0, x0 + L * np.cos(th0)]), np.array([y0, y0 + L * np.sin(th0)]))
        rear_was = np.full(N, bool(d0[0] < 0.8))
        front_was = np.full(N, bool(d0[1] < 0.8))
        owed = front_was.copy()            # the nose already ON a line: driving on over it shows when the rear axle gets there
        alive = np.ones(N, bool)
        ncross = np.zeros(N, int)
        free = np.zeros(N)
        cost = np.zeros(N)
        wsum = np.zeros(N)
        P = np.zeros((S, N, 2))
        has_dash = len(m.dashes) >= 2
        for k in range(S):
            kc = K1 if k * ds < s1 else K2
            kap = kap + (kc - kap) * min(1.0, ds / tau_d)
            th = th + kap * ds
            cs, sn = np.cos(th), np.sin(th)
            x = x + cs * ds
            y = y + sn * ds
            P[k, :, 0], P[k, :, 1] = x, y
            fx, fy = x + L * cs, y + L * sn
            d_f = self._d(m, fx, fy)
            rear_in = self._d(m, x, y) < 0.8
            front_in = d_f < 0.8
            rear_ev = rear_in & ~rear_was & owed
            ncross += (front_in & ~front_was) | rear_ev
            owed &= ~rear_ev
            rear_was, front_was = rear_in, front_in
            alive &= ncross <= allowed
            free += alive * ds
            ox, oy = -hw * sn, hw * cs
            dw = np.minimum(np.minimum(self._d(m, x + ox, y + oy), self._d(m, x - ox, y - oy)),
                            np.minimum(self._d(m, fx + ox, fy + oy), self._d(m, fx - ox, fy - oy)))
            cc = np.where(d_f < 2 * half + 1.0, np.abs(np.minimum(d_f, half + 1.5) - half) / half, 0.35)
            if has_dash:
                inf_ = m.inside(fx, fy)
                i_f, j_f = m.cell(fx, fy)
                dd = np.where(inf_, m.d_dash[i_f, j_f], 8.0)
                cc = 0.6 * cc + 0.6 * np.minimum(dd, 8.0) / 8.0
            cc = cc + 2.5 * np.clip((1.2 - dw) / 1.2, 0, 1) + 0.6 * np.clip((2.4 - dw) / 2.4, 0, 1)
            if self.d_unk is not None:                                   # a line piece of unknown kind: stay off it if possible
                inu = m.inside(fx, fy)
                iu, ju = m.cell(fx, fy)
                du = np.where(inu, self.d_unk[iu, ju], 9.0)
                cc = cc + c["unk_cost"] * np.clip((2.0 - du) / 2.0, 0, 1)
            w = alive * (1.0 if k < 16 else 0.5)
            cost += w * cc; wsum += w
        return free, cost / np.maximum(wsum, 1e-6), P

    def _rollouts(self, m: Map, x0, y0, th0, k0, v):
        """Try many short futures (two steering values each) from where the car will be; keep the best.
        A future ends when the middle of the car crosses a line; a WHEEL near a line costs.
        The same futures are driven with a car that turns a bit WIDER and reacts a bit LATER than believed, and with
        one that turns a bit SHARPER: a future only counts as good if it is good for all three."""
        c = self.cfg
        S = int(c.get("horizon_cm", 48))
        allowed = 1 if self._outside(m, x0, y0) else 0     # outside the road: one crossing back in is fine
        free, cost, P = self._sim(m, x0, y0, th0, k0, v, c["plan_k"], allowed, S)
        if c.get("robust", 1):
            late = c.get("late_cm", 2.0)
            thl = th0 + k0 * late
            xl, yl = x0 + np.cos(th0 + k0 * late / 2) * late, y0 + np.sin(th0 + k0 * late / 2) * late
            f2, c2, _ = self._sim(m, xl, yl, thl, k0, v, c.get("wide", 0.82), allowed, S)
            f3, c3, _ = self._sim(m, x0, y0, th0, k0, v, c.get("sharp", 1.2), allowed, S)
            free_min = np.minimum(free, np.minimum(f2, f3))
            cost = 0.5 * cost + 0.25 * c2 + 0.25 * c3
        else:
            free_min = free
        J = cost + 9.0 * (1 - free_min / S) + 8.0 * np.exp(-free_min / 7.0)      # leaving the road is the worst, SOON even more
        J += 0.22 * np.abs(self.U1 - self.u_prev) + 0.04 * np.abs(self.U2 - self.U1) + 0.02 * np.abs(self.U1)
        b = int(np.argmin(J))
        return float(self.U1[b]), float(self.U2[b]), P[:, b, :], float(J[b]), float(free_min[b])
