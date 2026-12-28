/* The car, the board and the referee of the web version. SIMULATION: nothing here talks to a real car.

   The car is the same small program as sim/car_model.py, number for number (test TC-WEB-1 drives both with the same commands).
   Without random numbers: the player's car does the same every time.

   Units: cm, seconds, radians (+ = left). The place of a car is the middle of its REAR axle, as everywhere in this project.
   No library, no network. The file also runs in node: that is how it is tested. */

"use strict";

(function (all) {

  // ===================================================================
  // THE CAR (the numbers were measured on the real one, see sim/car_model.py)
  // ===================================================================

  const DEAD_STEER = 0.135, WHEELS = 0.02;                          // s: the wheels begin to move, and then how long they need
  const DEAD_GAS = 0.15, UP = 0.37, DOWN = 0.23, FREE = 0.13;       // s: speeding up is slow, slowing down is quicker
  const BRAKE = 300, KEEP_LEAST = 0.12, STALL = 0x8A, GRIP = 400, UNDER = 95, AT_V = 20;
  const WHEEL = [-50, -10, 12, 25, 34, 41, 46, 50, 54, 59, 66, 74, 82, 90, 100, 112, 126, 149];
  const BEND = [0.0640, 0.0595, 0.0400, 0.0287, 0.0167, 0.0056, -0.0018, -0.0023, -0.0028, -0.0125, -0.0287, -0.0395, -0.0491, -0.0641, -0.0771, -0.0840, -0.0895, -0.0900];
  const CROOKED = [0.0580, 0.0500, 0.0317, 0.0183, 0.0033, -0.0048, -0.0050, -0.0047, -0.0062, -0.0294, -0.0470, -0.0600, -0.0716, -0.0843, -0.0959, -0.1080, -0.1150, -0.1100];
  const GAS = [0x88, 0x89, 0x8D, 0x8F, 0x91, 0x93, 0x95, 0x97, 0x99, 0x9B, 0x9D, 0x9F, 0xA2, 0xA6, 0xAC, 0xB4];
  const SPEED = [0.0, 2.0, 11.0, 16.7, 22.6, 28.9, 34.2, 40.2, 44.9, 48.6, 52.2, 59.1, 68.0, 76.0, 84.9, 96.3];
  const KEEP_BEND = [-0.0868, -0.0744, -0.0485, -0.0227, 0.0, 0.0137, 0.0480, 0.0545, 0.0600];
  const KEEP = [0.47, 0.62, 0.71, 0.82, 0.94, 0.85, 0.75, 0.70, 0.54];

  const LATE = 0.0122;              // s: the dead times contain the delay of the video. The player sees the car itself, not a video
  const LONG = 7.0, WIDE = 3.3;     // cm: the car's hull
  const AHEAD = 1.9;                // cm from the rear axle to the middle of the car

  /** Reads a value between two entries of a table. Outside of it the first or the last value counts. */
  function interp(q, X, Y) {
    if (q <= X[0]) return Y[0];
    for (let i = 1; i < X.length; i++) {
      if (q <= X[i]) return Y[i - 1] + (Y[i] - Y[i - 1]) * (q - X[i - 1]) / (X[i] - X[i - 1]);
    }
    return Y[Y.length - 1];
  }

  /** The state of a car that was just put down. The options have the names and the values of new() in sim/car_model.py. */
  function fresh(options) {
    return Object.assign({
      x: 0, y: 0, th: 0, v: 0, k: 0, t: 0, power: 1, bend: 1, dead: DEAD_STEER, wheels: WHEELS, grip: GRIP, dead_gas: DEAD_GAS,
      down: DOWN, free: FREE, rub: 1, pull: 0, holds: [0, 0], line: [[-9, 0x80, 0x80]],
    }, options || {});
  }

  /** The byte (which = 1 steering, 2 throttle) that works now: that of the last command sent before the moment `sent`. */
  function arrived(line, sent, which) {
    for (let i = line.length - 1; i >= 0; i--) if (line[i][0] <= sent + 1e-9) return line[i][which];
    return 0x80;
  }

  /** The speed that the car reaches in the end with this throttle (cm/s, less than 0 = backwards). */
  function topSpeed(gas, bend, rub, held) {
    const strength = Math.max(gas, 0x100 - gas);
    if (strength <= GAS[0]) return 0;
    const share = Math.max(1 - (1 - interp(bend, KEEP_BEND, KEEP)) * rub, KEEP_LEAST);
    const speed = Math.max(interp(strength, GAS, SPEED) * share - held, 0);
    return gas > 0x80 ? speed : -speed;
  }

  /** The speed h seconds later, when the throttle would bring the car to the speed `top` in the end. */
  function nextSpeed(s, gas, top, h) {
    const v = s.v;
    if (Math.abs(v) < 1 && Math.max(gas, 0x100 - gas) < STALL) top = 0;
    if (v * top < 0) return v - Math.sign(v) * Math.min(Math.abs(v), BRAKE * h);
    const slow = Math.abs(top) > Math.abs(v) ? UP : Math.abs(gas - 0x80) > 8 ? s.down : s.free;
    return v + (top - v) * h / slow;
  }

  /** Drives the car dt seconds on with this command. Changes the state itself. */
  function step(s, steerByte, gasByte, dt) {
    s.line = s.line.filter((q, i) => i + 1 >= s.line.length || s.line[i + 1][0] > s.t - 0.4);
    s.line.push([s.t, steerByte, gasByte]);
    const n = Math.max(1, Math.round(dt / 0.01)), h = dt / n;
    for (let i = 0; i < n; i++) {
      const steer = arrived(s.line, s.t - s.dead, 1), gas = arrived(s.line, s.t - s.dead_gas, 2);
      const turned = (steer - 64) / 1.28;
      const wheel = (1 - s.pull) * interp(turned, WHEEL, BEND) + s.pull * interp(turned, WHEEL, CROOKED);
      const asked = wheel * s.bend * (1 + (AT_V / UNDER) ** 2) / (1 + (s.v / UNDER) ** 2);
      s.k += (asked - s.k) * Math.min(h / s.wheels, 1);
      const most = s.grip / Math.max(Math.abs(s.v), 5) ** 2;
      const bend = Math.max(-most, Math.min(most, s.k));
      const held = s.holds[0] * Math.min(Math.max(-turned / 50, 0), 1) + s.holds[1] * Math.min(Math.max((turned - 100) / 49, 0), 1);
      s.v = nextSpeed(s, gas, topSpeed(gas, wheel, s.rub, held) * s.power, h);
      s.th += bend * s.v * h;
      s.x += Math.cos(s.th) * s.v * h;
      s.y += Math.sin(s.th) * s.v * h;
      s.t += h;
    }
    return s;
  }

  // ===================================================================
  // THE PLAYER'S HANDS
  // ===================================================================

  const GEARS = [
    { name: "20", v: 20 }, { name: "30", v: 30 }, { name: "40", v: 40 }, { name: "55", v: 55 }, { name: "70", v: 70 }, { name: "full", v: 999 },
  ];
  const MIDDLE = 0x7A;              // the steering byte with which this car drives straight on

  /** The steering byte for a wheel between -1 (full right) and 1 (full left): the bend grows evenly with the wheel. */
  function steerByte(wheel) {
    const q = Math.max(-1, Math.min(1, wheel));
    if (Math.abs(q) < 0.01) return MIDDLE;
    const straight = interp((MIDDLE - 64) / 1.28, WHEEL, BEND);
    const want = q > 0 ? straight + q * (BEND[0] - straight) : straight - q * (BEND[BEND.length - 1] - straight);
    let low = 0, high = 255;                                        // BEND only ever falls from left to right
    while (low < high) {
      const at = (low + high) >> 1;
      if (interp((at - 64) / 1.28, WHEEL, BEND) > want) low = at + 1; else high = at;
    }
    return low;
  }

  /** The throttle byte that holds this speed on a straight (cm/s). way: 1 = forwards, -1 = backwards, 0 = let go. */
  function gasByte(speed, way, power) {
    if (!way) return 0x80;
    const top = SPEED[SPEED.length - 1];
    const strength = Math.round(interp(Math.min(speed / (0.94 * (power || 1)), top), SPEED, GAS));
    return way > 0 ? strength : 0x100 - Math.min(strength, 0xA4);
  }

  // ===================================================================
  // THE BOARD AND THE REFEREE
  // ===================================================================

  /** Unpacks a board of boards.js: whole numbers of 0.1 mm. Returns cm, with the direction and the length of the lane at every point. */
  function unpack(raw) {
    const n = raw.mid.length / 2, board = { name: raw.name, n: n, size: raw.size.map(q => q / 100), mid: [], left: [], right: [], way: [], halfLeft: [], halfRight: [], dash: [] };
    for (let i = 0; i < n; i++) {
      board.mid.push([raw.mid[2 * i] / 100, raw.mid[2 * i + 1] / 100]);
      board.left.push([raw.left[2 * i] / 100, raw.left[2 * i + 1] / 100]);
      board.right.push([raw.right[2 * i] / 100, raw.right[2 * i + 1] / 100]);
    }
    for (let i = 0; i < raw.dash.length; i += 4) board.dash.push([raw.dash[i] / 100, raw.dash[i + 1] / 100, raw.dash[i + 2] / 1000, raw.dash[i + 3] / 100]);
    let lap = 0;
    for (let i = 0; i < n; i++) {
      const a = board.mid[(i + n - 2) % n], b = board.mid[(i + 2) % n], q = board.mid[i], next = board.mid[(i + 1) % n];
      board.way.push(Math.atan2(b[1] - a[1], b[0] - a[0]));
      board.halfLeft.push(Math.hypot(board.left[i][0] - q[0], board.left[i][1] - q[1]));
      board.halfRight.push(Math.hypot(board.right[i][0] - q[0], board.right[i][1] - q[1]));
      lap += Math.hypot(next[0] - q[0], next[1] - q[1]);
    }
    board.lap = lap;
    board.step = lap / n;
    return board;
  }

  /** The middle of a car whose rear axle is at x, y. */
  function middle(car) { return [car.x + AHEAD * Math.cos(car.th), car.y + AHEAD * Math.sin(car.th)]; }

  /** Puts a car down on the middle line at place i (rear axle there), standing, looking along the lane. */
  function putDown(board, i, options) {
    const q = board.mid[(i % board.n + board.n) % board.n];
    return fresh(Object.assign({ x: q[0], y: q[1], th: board.way[(i % board.n + board.n) % board.n] }, options || {}));
  }

  const BACK = 7, ON = 13;          // so many places back and ahead the referee looks for the car (a place = 1 cm): it cannot jump over to a neighbouring lane

  /** The referee of one car: laps along the middle line, and whether the middle of the car is outside the solid lines ("half of the car is out"). */
  class Referee {
    constructor(board, x, y) {
      this.board = board;
      this.at = 0;                  // the nearest place of the lane
      this.first = 0;
      this.way = 0;                 // so many cm it has driven along the lane since the start, back = less
      this.best = 0;                // the farthest it has been
      this.out = false;
      this.outs = 0;
      this.good = 0;                // the last place where it was well inside
      this.side = 0;                // cm left of the middle line
      this.times = [];              // when each lap was complete
      let near = 1e9;
      board.mid.forEach((q, i) => { const d = Math.hypot(q[0] - x, q[1] - y); if (d < near) { near = d; this.at = i; } });
      this.first = this.at + this.exact(x, y);
      this.good = this.at;
    }

    /** How far (in places) the point is beyond the nearest place, and at the same time how far beside the line. */
    exact(x, y) {
      const b = this.board, q = b.mid[this.at], a = b.way[this.at], dx = x - q[0], dy = y - q[1];
      this.side = dy * Math.cos(a) - dx * Math.sin(a);
      return Math.max(-1, Math.min(1, (dx * Math.cos(a) + dy * Math.sin(a)) / b.step));
    }

    /** One look: the middle of the car is at x, y at the moment t (s since the start). Returns "out", "in", "lap" or "". */
    look(x, y, t) {
      const b = this.board, n = b.n;
      let near = 1e9, to = 0;
      for (let k = -BACK; k <= ON; k++) {
        const q = b.mid[((this.at + k) % n + n) % n], d = Math.hypot(q[0] - x, q[1] - y);
        if (d < near) { near = d; to = k; }
      }
      const before = this.at + (this.part || 0);
      this.at = ((this.at + to) % n + n) % n;
      const part = this.exact(x, y);
      let moved = this.at + part - before;
      if (this.part === undefined) moved = this.at + part - this.first;
      if (moved > n / 2) moved -= n;
      if (moved < -n / 2) moved += n;
      this.part = part;
      this.way += moved * b.step;
      const room = this.side > 0 ? b.halfLeft[this.at] : b.halfRight[this.at], over = Math.abs(this.side) - room;
      let word = "";
      if (!this.out && over > 0) { this.out = true; this.outs++; word = "out"; }
      else if (this.out && over < -0.5) { this.out = false; word = "in"; }
      if (!this.out && over < -WIDE / 2) this.good = this.at;
      if (this.way > this.best) {
        const laps = Math.floor(this.way / b.lap);
        if (laps > Math.floor(this.best / b.lap) && t !== undefined) { this.times.push(t); word = word || "lap"; }
        this.best = this.way;
      }
      return word;
    }

    /** After the car was put back on the road at place i. */
    carried(i) {
      const n = this.board.n;
      let back = (this.at + (this.part || 0) - i) % n;
      if (back > n / 2) back -= n;
      if (back < -n / 2) back += n;
      this.way -= back * this.board.step;
      this.at = (i % n + n) % n;
      this.part = 0;
      this.out = false;
    }

    /** The laps so far, with the part of the lap that it is in now. */
    get laps() { return this.best / this.board.lap; }

    /** The seconds of the quickest whole lap, or null. */
    get quickest() {
      let best = null;
      this.times.forEach((t, i) => { const q = t - (i ? this.times[i - 1] : 0); if (best === null || q < best) best = q; });
      return best;
    }
  }

  // ===================================================================
  // THE RACE OF THE PLAYER
  // ===================================================================

  const RACE_S = 60;                // a race is one minute, as in the lab
  const TICK = 0.02;                // s between two commands
  const STUDENT = { power: 0.93, grip: 225, dead: DEAD_STEER - LATE, dead_gas: DEAD_GAS - LATE, pull: 0 };      // the car of the player: today's battery and tyres, wheels straight

  /** One race of one minute. The clock starts with the first move of the car. */
  class Race {
    constructor(board) {
      this.board = board;
      this.car = putDown(board, 0, STUDENT);
      const q = middle(this.car);
      this.referee = new Referee(board, q[0], q[1]);
      this.t = 0;                   // seconds of the race
      this.over = false;
      this.left = 0;                // time that is not simulated yet
      this.waits = 0;               // s: after it was put back the car stands for a moment
      this.was = { x: this.car.x, y: this.car.y, th: this.car.th };       // where it was one tick ago
      this.path = [];               // x, y, direction ten times a second
    }

    /** Drives on by `seconds` of real time. wheel: -1 = right ... 1 = left, way: 1 = throttle, -1 = back, 0 = let go, gear: 0-5. Returns what happened: a list of "out", "in", "lap", "end". */
    run(seconds, wheel, way, gear) {
      const happened = [];
      this.left = Math.min(this.left + seconds, 0.25);              // a page that slept does not drive blindly
      while (this.left >= TICK && !this.over) {
        this.left -= TICK;
        const moves = this.t > 0 || Math.abs(this.car.v) > 0.5;
        const hold = this.waits > 0;
        this.waits = Math.max(this.waits - TICK, 0);
        this.was = { x: this.car.x, y: this.car.y, th: this.car.th };
        step(this.car, steerByte(wheel), hold ? 0x80 : gasByte(GEARS[gear].v, way, this.car.power), TICK);
        if (!moves) continue;
        if (Math.floor(this.t * 10 + 1e-6) >= this.path.length) this.path.push([this.car.x, this.car.y, this.car.th]);
        this.t = Math.min(this.t + TICK, RACE_S);
        const q = middle(this.car), word = this.referee.look(q[0], q[1], this.t);
        if (word) happened.push(word);
        if (this.t >= RACE_S - 1e-9) { this.over = true; happened.push("end"); }
      }
      return happened;
    }

    /** Where the car is in this picture: between the last two ticks, so that it moves evenly on every screen. */
    pose() {
      const f = this.over ? 1 : this.left / TICK, a = this.was, b = this.car;
      return { x: a.x + (b.x - a.x) * f, y: a.y + (b.y - a.y) * f, th: a.th + (b.th - a.th) * f };
    }

    /** The seconds that belong to pose(): the ghosts are shown at the same moment. */
    time() { return this.over || this.t <= 0 ? this.t : Math.max(this.t - TICK + this.left, 0); }

    /** Puts the car back on the road, standing, where it was well inside for the last time. The clock goes on. */
    back() {
      const i = this.referee.good, t = this.car.t;
      this.car = putDown(this.board, i, STUDENT);
      this.car.t = t;
      this.car.line = [[t - 9, 0x80, 0x80]];
      this.referee.carried(i);
      this.was = { x: this.car.x, y: this.car.y, th: this.car.th };
      this.waits = 0.5;
    }
  }

  /** Where a ghost is at the moment t (s since its start): x, y, direction. Between two notes it is moved evenly. */
  function ghostAt(ghost, t) {
    const p = ghost.path, last = p.length / 3 - 1, at = Math.max(0, Math.min(t * ghost.rate, last)), i = Math.min(Math.floor(at), Math.max(last - 1, 0)), f = at - i;
    const a = [p[3 * i], p[3 * i + 1], p[3 * i + 2]], b = last > 0 ? [p[3 * i + 3], p[3 * i + 4], p[3 * i + 5]] : a;
    let turn = (b[2] - a[2]) / 1000;
    turn -= Math.round(turn / (2 * Math.PI)) * 2 * Math.PI;
    return { x: (a[0] + (b[0] - a[0]) * f) / 100, y: (a[1] + (b[1] - a[1]) * f) / 100, th: a[2] / 1000 + turn * f };
  }

  /** How far a ghost has come at the moment t (cm along the lane). ghost.way holds that number once a second. */
  function ghostWay(ghost, t) {
    const w = ghost.way, at = Math.max(0, Math.min(t, w.length - 1)), i = Math.min(Math.floor(at), Math.max(w.length - 2, 0));
    return (w.length < 2 ? w[0] : w[i] + (w[i + 1] - w[i]) * (at - i)) / 100;
  }

  all.Car = {
    fresh, step, interp, steerByte, gasByte, topSpeed, unpack, middle, putDown, Referee, Race, ghostAt, ghostWay,
    GEARS, RACE_S, TICK, LONG, WIDE, AHEAD, STUDENT, MIDDLE,
  };
  if (typeof module !== "undefined" && module.exports) module.exports = all.Car;
})(typeof window !== "undefined" ? window : globalThis);
