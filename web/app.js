/* The page: start, race, result. It asks car.js what happens and scene.js for the picture. SIMULATION: it never talks to a car.

   What the page keeps: only the best result for every board, in this browser (localStorage). It sends nothing. */

"use strict";

(function () {
  const $ = id => document.getElementById(id);
  const TEST = /[?&]test\b/.test(location.search), errors = [];
  addEventListener("error", e => errors.push(String(e.message)));
  addEventListener("unhandledrejection", e => errors.push(String(e.reason)));

  const boards = BOARDS.map(raw => Object.assign(Car.unpack(raw), { key: raw.key }));
  const PAINTS = ["red", "blue", "white"];
  const rivals = GHOSTS[boards[0].key].map((g, i) => ({ name: g.name, number: Number(g.name.split(" ").pop()), paint: PAINTS[i], on: true }));
  const VIEWS = ["behind", "camera", "above"], KMH = 0.036;
  const touch = matchMedia("(pointer: coarse)").matches, calm = matchMedia("(prefers-reduced-motion: reduce)").matches;
  const wrap = a => a - Math.round(a / (2 * Math.PI)) * 2 * Math.PI;
  const show = (id, yes) => { $(id).hidden = !yes; };
  const store = { get: k => { try { return JSON.parse(localStorage.getItem("racecar." + k)); } catch (e) { return null; } }, set: (k, v) => { try { localStorage.setItem("racecar." + k, JSON.stringify(v)); } catch (e) { /* a private window */ } } };

  let scene, board = boards[1] || boards[0], race = new Car.Race(board), mode = "start", view = "behind", watched = 0, clock = 0, moved = false;
  const hand = { wheel: 0, target: 0, way: 0, gear: 2, keys: new Set(), steering: null, driving: null };
  const looks = new Map();
  const eye = { th: 0, orbit: 0.62 };

  // ===================================================================
  // THE CARS IN THE PICTURE
  // ===================================================================

  /** How a car looks while it moves: its wheels roll and turn, its body leans a little. All of that follows from where it was and where it is. */
  class Look {
    constructor(x, y, th) { Object.assign(this, { x, y, th, v: 0, steer: 0, spin: 0, roll: 0, pitch: 0 }); }

    follow(x, y, th, dt, wheel) {
      const dx = x - this.x, dy = y - this.y, ahead = dx * Math.cos(th) + dy * Math.sin(th), turn = wrap(th - this.th);
      this.x = x; this.y = y; this.th = th;
      if (Math.hypot(dx, dy) > 12 || dt <= 0) return this;          // it was carried
      const v = ahead / dt, soft = 1 - Math.exp(-dt / 0.12), gain = (v - this.v) / dt;
      const steer = wheel !== undefined ? wheel * 0.36 : Math.abs(ahead) > 0.05 ? Math.max(-0.45, Math.min(0.45, Math.atan(4 * turn / ahead))) : this.steer;
      this.v += (v - this.v) * soft;
      this.steer += (steer - this.steer) * soft;
      this.spin += ahead / 0.55;
      this.roll += (Math.max(-0.07, Math.min(0.07, v * turn / dt * 0.00027)) - this.roll) * soft;
      this.pitch += (Math.max(-0.035, Math.min(0.035, -gain * 0.00011)) - this.pitch) * soft;
      return this;
    }
  }

  const ghosts = () => rivals.filter(r => r.on).map(r => Object.assign({ rival: r }, GHOSTS[board.key].find(g => g.name === r.name)));

  /** All cars of this moment. t = seconds of the race. */
  function cars(t, dt) {
    const out = [], follow = (key, p, wheel) => {
      if (!looks.has(key)) looks.set(key, new Look(p.x, p.y, p.th));
      return looks.get(key).follow(p.x, p.y, p.th, dt, wheel);
    };
    if (mode !== "watch") {
      const p = race.pose(), q = follow("you", p, hand.wheel);
      out.push({ x: p.x, y: p.y, th: p.th, steer: q.steer, spin: q.spin, roll: q.roll, pitch: q.pitch, v: q.v, paint: "yellow", number: 0, name: "YOU", hidden: view === "camera" && mode === "race" });
    }
    if (mode !== "start") for (const g of ghosts()) {
      const p = Car.ghostAt(g, t), q = follow(g.name, p);
      const own = mode === "watch" && g.rival === seen();
      out.push({ x: p.x, y: p.y, th: p.th, steer: q.steer, spin: q.spin, roll: q.roll, pitch: q.pitch, v: q.v, paint: g.rival.paint, number: g.rival.number, name: g.name, ghost: own ? 0 : 1, hidden: own && view === "camera" });
    }
    const solid = out.find(q => !q.ghost);                          // a ghost that drives through the car one looks at almost disappears: otherwise their colours and numbers mix
    if (solid) for (const q of out) if (q.ghost) q.ghost = Math.max(0.12, Math.min(1, (Math.hypot(q.x - solid.x, q.y - solid.y) - 2.5) / 6));
    return out;
  }

  const seen = () => { const on = rivals.filter(r => r.on); return on[watched % Math.max(on.length, 1)]; };

  // ===================================================================
  // THE CAMERA
  // ===================================================================

  function camera(car, dt) {
    const w = innerWidth, h = innerHeight, tall = h > w, mx = car.x + 1.9 * Math.cos(car.th), my = car.y + 1.9 * Math.sin(car.th);
    const wide = (least, across) => Math.max(least, 2 * Math.atan(Math.tan(across / 2) * h / w));
    if (mode === "start" || mode === "end") {
      const panel = $(mode).getBoundingClientRect();
      if (!calm) eye.orbit += dt * 0.13;
      const a = car.th + eye.orbit, r = tall ? 17 : 15.5;
      return { eye: [mx + r * Math.cos(a), my + r * Math.sin(a), 6.4], at: [mx, my, 1.75], up: [0, 0, 1], fov: wide(0.72, 0.80), shift: tall ? [0, Math.min(panel.height / h, 0.7)] : [Math.min(panel.width / w, 0.6), 0] };
    }
    if (view === "camera") {                                        // where the camera of the real car sits, and what its lens shows
      const c = Math.cos(car.th), s = Math.sin(car.th), high = 3.75 + (tall ? 0.4 : 0);
      return { eye: [car.x + 3 * c, car.y + 3 * s, high], at: [car.x + 53 * c, car.y + 53 * s, high - 50 * 0.045], up: [0, 0, 1], fov: Math.min(2 * Math.atan(320 / 290 * h / w), 1.5) };
    }
    if (view === "above") {
      const [a, b] = board.size, turned = (a > b) === tall, long = (turned ? a : b) / 2 + 7, across = (turned ? b : a) / 2 + 7;
      const top = tall ? 190 : 84, low = tall ? 180 : 12, free = (h - top - low) / h, fov = 0.7, ty = Math.tan(fov / 2);
      const z = Math.max(long / (ty * free), across / (ty * w / h * (tall ? 1 : 0.62)));
      return { eye: [a / 2, b / 2, z], at: [a / 2, b / 2, 0], up: turned ? [-1, 0, 0] : [0, 1, 0], fov, shift: [0, (low - top) / h] };
    }
    eye.th += wrap(car.th - eye.th) * (1 - Math.exp(-dt / 0.24));
    const c = Math.cos(eye.th), s = Math.sin(eye.th), fast = Math.min(Math.abs(car.v || 0) / 90, 1), r = 17.5 + 1.5 * fast;
    return { eye: [mx - r * c, my - r * s, 8.6], at: [mx + 10 * c, my + 10 * s, 0.6], up: [0, 0, 1], fov: wide(0.80 + 0.10 * fast, 0.86), shift: tall ? [0, 0.16] : [0, 0] };
  }

  // ===================================================================
  // THE OVERLAY
  // ===================================================================

  const ticks = [];
  function build() {
    for (let i = 0; i < 26; i++) {                                  // the light segments around the speed: green, yellow, red, and they grow
      const a = (150 + i * 240 / 25) * Math.PI / 180, b = a + 0.115, r0 = 78, r1 = 85 + i * 0.42, p = document.createElementNS("http://www.w3.org/2000/svg", "path"), q = (r, u) => (r * Math.cos(u)).toFixed(1) + " " + (r * Math.sin(u)).toFixed(1);
      p.setAttribute("d", "M" + q(r0, a) + "L" + q(r1, a) + "L" + q(r1, b) + "L" + q(r0, b) + "Z");
      p.dataset.colour = i < 13 ? "#9fe04a" : i < 20 ? "#ffcf33" : "#ff5a4d";
      $("ticks").append(p); ticks.push(p);
    }
    for (const name of ["6", "5", "4", "3", "2", "1", "BACK"]) { const i = document.createElement("i"); i.textContent = name === "BACK" ? "R" : name; $("lever").append(i); }
    for (const b of boards) {
      const e = document.createElement("button"), d = q => q.map((p, i) => (i % 3 ? "" : (i ? "L" : "M") + p[0].toFixed(0) + " " + (b.size[1] - p[1]).toFixed(0))).join("") + "Z", turned = b.size[1] > b.size[0] * 1.02;
      e.type = "button"; e.setAttribute("role", "radio"); e.dataset.key = b.key;
      const box = turned ? [b.size[1], b.size[0]] : b.size;         // all of them lie on their long side
      e.innerHTML = '<svg viewBox="-6 -6 ' + (box[0] + 12) + " " + (box[1] + 12) + '" aria-hidden="true"><g' + (turned ? ' transform="translate(0 ' + b.size[0] + ') rotate(-90)"' : "") + '><path stroke-width="4.5" d="' + d(b.left) + d(b.right) + '"/></g></svg>';
      e.append(b.name); e.onclick = () => choose(b); $("boards").append(e);
    }
    rivals.forEach(r => {
      const e = document.createElement("button"); e.type = "button";
      e.innerHTML = '<span class="number ' + r.paint + '">' + r.number + "</span><span>" + r.name + "</span><em></em><i></i>";
      e.onclick = () => { r.on = !r.on; refresh(); }; $("rivals").append(e); r.button = e;
      r.mark = document.createElement("span"); r.mark.className = "number " + r.paint; r.mark.textContent = r.number; $("marks").append(r.mark);
      r.tag = document.createElement("div"); r.tag.innerHTML = '<span class="number ' + r.paint + '">' + r.number + "</span>"; $("tags").append(r.tag);
    });
    const you = document.createElement("span"); you.className = "you"; you.id = "you"; you.textContent = "YOU"; $("marks").append(you);
    for (const e of $("light").children) e.onclick = () => { scene.night = Number(e.dataset.night); refresh(); };
    $("drive").onclick = $("once").onclick = () => begin(mode === "end" && last === "watch" ? "watch" : "race");
    $("watch").onclick = () => begin("watch");
    $("other").onclick = $("exit").onclick = home;
    $("view").onclick = nextView; $("back").onclick = putBack;
    $("next").onclick = () => { watched++; eye.th = NaN; };
  }

  function refresh() {
    for (const e of $("boards").children) e.setAttribute("aria-checked", e.dataset.key === board.key);
    for (const e of $("light").children) e.setAttribute("aria-checked", Number(e.dataset.night) === (scene ? scene.night : 0));
    for (const r of rivals) {
      r.button.setAttribute("aria-pressed", r.on);
      r.button.querySelector("em").textContent = GHOSTS[board.key].find(g => g.name === r.name).laps.toFixed(1) + " laps";
    }
    $("watch").disabled = !rivals.some(r => r.on);
    $("watch").style.opacity = $("watch").disabled ? 0.45 : 1;
  }

  let road = null;
  /** The round map: the whole board, and everyone on it. */
  function drawMap(list) {
    const c = $("map"), D = c.clientWidth, k = Math.min(devicePixelRatio || 1, 3);
    if (!D) return;
    if (c.width !== Math.round(D * k)) { c.width = c.height = Math.round(D * k); road = null; }
    const g = c.getContext("2d"), R = c.width / 2, [w, h] = board.size, far = Math.max(...board.left.map(p => Math.hypot(p[0] - w / 2, p[1] - h / 2))), s = (R - 13 * k) / far;
    const at = p => [R + (p[0] - w / 2) * s, R - (p[1] - h / 2) * s];
    if (!road || road.key !== board.key) {
      road = document.createElement("canvas"); road.width = road.height = c.width; road.key = board.key;
      const q = road.getContext("2d"), line = (points, close) => { q.beginPath(); points.forEach((p, i) => { const [x, y] = at(p); if (i) q.lineTo(x, y); else q.moveTo(x, y); }); if (close) q.closePath(); };
      q.beginPath(); q.arc(R, R, R - 2 * k, 0, 7); q.fillStyle = "rgba(16,28,41,.70)"; q.fill(); q.lineWidth = 2.5 * k; q.strokeStyle = "#4cc9f0"; q.stroke();
      q.lineJoin = "round"; q.strokeStyle = "rgba(233,240,246,.95)"; q.lineWidth = 1.6 * k;
      line(board.left, true); q.stroke(); line(board.right, true); q.stroke();
      const a = board.way[0], [x, y] = at(board.mid[0]); q.save(); q.translate(x, y); q.rotate(-a);
      for (let i = -3; i < 3; i++) for (let j = 0; j < 2; j++) { q.fillStyle = (i + j) % 2 ? "#fff" : "#101820"; q.fillRect(j * 2.4 * k, i * 2.4 * k, 2.4 * k, 2.4 * k); }
      q.restore();
    }
    g.clearRect(0, 0, c.width, c.height); g.drawImage(road, 0, 0);
    for (const q of [...list].reverse()) {
      const [x, y] = at([q.x + 1.9 * Math.cos(q.th), q.y + 1.9 * Math.sin(q.th)]), first = q.name === "YOU" || (mode === "watch" && !q.ghost);
      if (first) {
        g.save(); g.translate(x, y); g.rotate(-q.th); g.beginPath(); g.moveTo(9 * k, 0); g.lineTo(-6 * k, 6 * k); g.lineTo(-3 * k, 0); g.lineTo(-6 * k, -6 * k); g.closePath();
        g.fillStyle = "#ffcf33"; g.strokeStyle = "#101820"; g.lineWidth = 1.6 * k; g.fill(); g.stroke(); g.restore();
      } else {
        g.beginPath(); g.arc(x, y, 7 * k, 0, 7); g.fillStyle = { red: "#b32420", blue: "#1c57ad", white: "#eef2f5" }[q.paint]; g.fill(); g.strokeStyle = q.paint === "white" ? "#17212b" : "#fff"; g.lineWidth = 1.2 * k; g.stroke();
        g.fillStyle = q.paint === "white" ? "#17212b" : "#fff"; g.font = "700 " + 8.5 * k + "px sans-serif"; g.textAlign = "center"; g.textBaseline = "middle"; g.fillText(q.number, x, y + 0.5 * k);
      }
    }
  }

  const text = (id, what) => { const e = typeof id === "string" ? $(id) : id; if (e.textContent !== what) e.textContent = what; };

  function overlay(list, t) {
    const all = ghosts(), way = race.referee.best, own = mode === "watch" ? Car.ghostWay(all[watched % all.length], t) : way, first = list.find(q => q.name === "YOU") || list.find(q => !q.ghost) || list[0];
    const goal = Math.max(...all.map(g => Car.ghostWay(g, Car.RACE_S)), all.length ? 0 : Math.max((store.get("best." + board.key) || {}).laps || 0, 6) * board.lap, way);
    text("laps", (Math.floor(own / board.lap * 100) / 100).toFixed(2)); text("time", (Car.RACE_S - t).toFixed(1));
    const wide = $("marks").clientWidth || $("bar").clientWidth;
    $("done").style.width = "calc(" + (100 * own / goal).toFixed(2) + "% - 2px)";
    $("you").style.left = (wide * own / goal).toFixed(1) + "px"; text("you", mode === "watch" ? String(seen().number) : "YOU");
    let before = -99;                                               // the number plates do not lie on each other
    for (const g of all.filter(g => mode !== "watch" || g.rival !== seen()).sort((a, b) => Car.ghostWay(a, t) - Car.ghostWay(b, t))) {
      before = Math.max(wide * Car.ghostWay(g, t) / goal - 13, before + 29); g.rival.mark.style.left = before.toFixed(1) + "px";
    }
    for (const r of rivals) r.mark.hidden = !r.on || (mode === "watch" && r === seen());
    const v = Math.abs(first.v) * KMH, on = Math.round(v / 4 * 26);
    text("speed", v.toFixed(1));
    ticks.forEach((p, i) => { const c = i < on ? p.dataset.colour : "rgba(90,104,118,.75)"; if (p.getAttribute("fill") !== c) p.setAttribute("fill", c); });
    if (mode === "race") {
      $("turned").setAttribute("transform", "rotate(" + (-hand.wheel * 110).toFixed(1) + ")");
      text("gear", hand.way < 0 ? "BACK" : "GEAR " + (hand.gear + 1) + " of 6");
      [...$("lever").children].forEach((e, i) => { const g = 5 - i; e.classList.toggle("on", hand.way > 0 ? g >= 0 && g <= hand.gear : hand.way < 0 && g < 0); });
    } else text("gear", "DRIVES ITSELF");
    show("warn", mode === "race" && race.referee.out); show("hint", !moved && mode === "race");
    drawMap(list);
  }

  function tags(list) {
    for (const r of rivals) {
      const q = list.find(c => c.name === r.name), on = q && mode !== "start" && !(mode === "watch" && !q.ghost) && !q.hidden, at = on && scene.where([q.x + 1.9 * Math.cos(q.th), q.y + 1.9 * Math.sin(q.th), view === "above" ? 3 : 7.4]);
      r.tag.hidden = !at || at[0] < -80 || at[0] > innerWidth + 80 || at[1] < 0;
      if (!r.tag.hidden) r.tag.style.transform = "translate(" + at[0].toFixed(1) + "px," + at[1].toFixed(1) + "px) translate(-50%,-100%)";
    }
  }

  // ===================================================================
  // THE HANDS
  // ===================================================================

  const KEYS = { ArrowLeft: "left", KeyA: "left", ArrowRight: "right", KeyD: "right", ArrowUp: "go", KeyW: "go", ArrowDown: "back", KeyS: "back" };
  addEventListener("keydown", e => {
    if (e.ctrlKey || e.metaKey || e.altKey) return;
    const racing = mode === "race" || mode === "watch";
    if (racing && KEYS[e.code]) { hand.keys.add(KEYS[e.code]); e.preventDefault(); }
    else if (racing && /^(Digit|Numpad)[1-6]$/.test(e.code)) hand.gear = Number(e.code.slice(-1)) - 1;
    else if (racing && e.code === "KeyC") nextView();
    else if (mode === "race" && e.code === "KeyR") putBack();
    else if (racing && e.code === "Escape") home();
  });
  addEventListener("keyup", e => { if (KEYS[e.code]) hand.keys.delete(KEYS[e.code]); });
  addEventListener("blur", () => { hand.keys.clear(); hand.steering = hand.driving = null; });
  addEventListener("contextmenu", e => { if (mode === "race") e.preventDefault(); });

  function pads() {
    const steer = $("steer"), gas = $("gas"), range = () => Math.max(56, Math.min(110, Math.min(innerWidth, innerHeight) * 0.2));
    const hold = (e, name, value) => { e.preventDefault(); if (hand[name]) return; hand[name] = Object.assign({ id: e.pointerId, x: e.clientX, y: e.clientY }, value); try { e.currentTarget.setPointerCapture(e.pointerId); } catch (x) { /* a pointer of the test */ } };
    steer.addEventListener("pointerdown", e => hold(e, "steering", { wheel: 0 }));
    steer.addEventListener("pointermove", e => { const q = hand.steering; if (q && q.id === e.pointerId) { const d = Math.max(-1, Math.min(1, (q.x - e.clientX) / range())); q.wheel = Math.sign(d) * Math.abs(d) ** 1.25; } });
    gas.addEventListener("pointerdown", e => hold(e, "driving", { from: hand.gear, way: 1 }));
    gas.addEventListener("pointermove", e => {
      const q = hand.driving;
      if (!q || q.id !== e.pointerId) return;
      const g = q.from + Math.round((q.y - e.clientY) / (range() * 0.36));
      q.way = g < 0 ? -1 : 1; hand.gear = Math.max(0, Math.min(5, g));
    });
    for (const [pad, name] of [[steer, "steering"], [gas, "driving"]]) for (const end of ["pointerup", "pointercancel", "lostpointercapture"]) pad.addEventListener(end, e => { if (hand[name] && hand[name].id === e.pointerId) hand[name] = null; });
  }

  function hands(dt) {
    const k = hand.keys, keyed = (k.has("left") ? 1 : 0) - (k.has("right") ? 1 : 0);
    if (hand.steering) hand.wheel += (hand.steering.wheel - hand.wheel) * (1 - Math.exp(-dt / 0.035));
    else { const to = keyed, rate = (to === 0 || to * hand.wheel < 0 ? 6.5 : 3.6) * dt; hand.wheel += Math.max(-rate, Math.min(rate, to - hand.wheel)); }
    hand.way = hand.driving ? hand.driving.way : k.has("go") ? 1 : k.has("back") ? -1 : 0;
  }

  // ===================================================================
  // START, RACE, RESULT
  // ===================================================================

  let last = "race", awake = null, blind = false;                    // blind: the test drives on without painting

  function choose(b) { board = b; race = new Car.Race(board); looks.clear(); scene.lay(board); refresh(); }

  function begin(what) {
    if (what === "watch" && !rivals.some(r => r.on)) return;
    mode = last = what; race = new Car.Race(board); clock = 0; moved = false; looks.clear(); eye.th = NaN; hand.keys.clear(); hand.wheel = 0; road = null;
    if (what === "watch") watched = 0;
    show("start", false); show("end", false); show("hud", true); show("qr", false); show("next", what === "watch");
    for (const id of ["wheel", "lever", "steer", "gas"]) $(id).style.display = what === "watch" ? "none" : "";
    $("hint").textContent = touch ? "Left thumb steers: slide it. Right thumb drives: hold it, slide up for faster, down for back. The clock starts when you move." : "Arrow keys steer and drive, 1 to 6 set the gear. R puts you back on the road, C changes the view. The clock starts when you move.";
    if (document.activeElement) document.activeElement.blur();
    if (navigator.wakeLock) navigator.wakeLock.request("screen").then(q => { awake = q; }, () => {});
    if (touch && document.documentElement.requestFullscreen && !TEST) document.documentElement.requestFullscreen().catch(() => {});
  }

  function home() {
    mode = "start"; race = new Car.Race(board); looks.clear(); refresh();
    show("hud", false); show("end", false); show("start", true); show("qr", online());
    if (awake) { awake.release().catch(() => {}); awake = null; }
    if (document.fullscreenElement) document.exitFullscreen().catch(() => {});
  }

  function nextView() { view = VIEWS[(VIEWS.indexOf(view) + 1) % VIEWS.length]; $("view").querySelector("span").textContent = view.toUpperCase(); eye.th = NaN; }
  function putBack() { if (mode === "race" && !race.over) { race.back(); looks.delete("you"); eye.th = NaN; } }

  function finish() {
    const watch = mode === "watch", rows = ghosts().map(g => ({ name: g.name, number: g.rival.number, paint: g.rival.paint, laps: g.laps, best: g.best, outs: g.outs }));
    if (!watch) rows.push({ name: "You", you: true, paint: "yellow", number: "", laps: race.referee.laps, best: race.referee.quickest, outs: race.referee.outs });
    rows.sort((a, b) => b.laps - a.laps);
    const place = rows.findIndex(r => r.you), beaten = rows.slice(place + 1).map(r => r.name);
    text("verdict", watch ? rows[0].name + " wins" : beaten.length ? (place ? "You beat " + beaten[0] : "You win") : rows.length > 1 ? "The bots win" : race.referee.laps.toFixed(2) + " laps");
    $("table").replaceChildren(...rows.map((r, i) => {
      const tr = document.createElement("tr"); if (r.you) tr.className = "you";
      tr.innerHTML = "<td>" + (i + 1) + '</td><td><span class="number ' + r.paint + '">' + (r.number || "&#9650;") + "</span>" + r.name + "</td><td>" + r.laps.toFixed(2) + "</td><td>" + (r.best ? r.best.toFixed(2) + " s" : "none") + "</td><td>" + (r.outs ? r.outs + (r.outs > 1 ? " times" : " time") : "never") + "</td>";
      return tr;
    }));
    const key = "best." + board.key, before = store.get(key);
    if (!watch) {
      const better = !before || race.referee.laps > before.laps;
      if (better) store.set(key, { laps: race.referee.laps });
      text("record", better && before ? "Your best on this board so far. Before: " + before.laps.toFixed(2) + " laps." : better ? "Your first result on this board." : "Your best on this board: " + before.laps.toFixed(2) + " laps.");
    } else text("record", "");
    mode = "end"; looks.delete("you"); eye.orbit = 0.62;
    show("hud", false); show("end", true); $("once").focus({ preventScroll: true });
  }

  // ===================================================================
  // EVERY PICTURE
  // ===================================================================

  function frame(dt) {
    hands(dt);
    let t = 0;
    if (mode === "race") {
      const happened = race.run(dt, hand.wheel, hand.way, hand.gear);
      if (race.t > 0) moved = true;
      if (happened.includes("out") && navigator.vibrate && touch) navigator.vibrate(70);
      t = race.time();
    } else if (mode === "watch") { clock = Math.min(clock + dt, Car.RACE_S); t = clock; }
    else if (mode === "end") t = Car.RACE_S;
    if (!race.pose) return;
    const list = cars(t, dt), first = (mode === "watch" ? list.find(q => !q.ghost) : null) || (mode === "end" && last === "watch" ? list.find(q => q.name !== "YOU") : null) || list[0];
    if (Number.isNaN(eye.th)) eye.th = first.th;
    if (mode === "end" && last === "watch") list.splice(list.findIndex(q => q.name === "YOU"), 1);
    const looks_from = camera(first, dt);
    if (!blind) scene.draw(looks_from, list);
    tags(list);
    if (mode === "race" || mode === "watch") overlay(list, t);
    if ((mode === "race" && race.over) || (mode === "watch" && clock >= Car.RACE_S)) finish();
  }

  /** A weak graphics chip gets fewer pixels. When that does not help, something else is slow (a screen with 30 pictures a second, for example), and it gets them back. */
  const tune = { sum: 0, n: 0, before: 0, full: 1, done: false };
  function sharpness(dt) {
    tune.sum += dt; tune.n++;
    if (tune.done || tune.n < 45) return;
    const mean = tune.sum / tune.n;
    tune.sum = tune.n = 0;
    if (tune.before && mean > tune.before * 0.88) { scene.scale = tune.full; tune.done = true; return; }
    if (mean > 0.0235 && scene.scale > 0.65) { if (!tune.before) tune.full = scene.scale; tune.before = mean; scene.scale *= 0.75; } else if (tune.before) tune.done = true;
  }

  let was = 0;
  function loop(now) {
    const dt = Math.min((now - was) / 1000 || 0, 0.1);
    was = now;
    if (!document.hidden) frame(dt);
    sharpness(dt);
    requestAnimationFrame(loop);
  }

  const online = () => /\.github\.io$/.test(location.hostname);

  function main() {
    const sharp = touch ? 3072 : 4096, canvas = $("scene");
    try { scene = new Scene(canvas, sharp); } catch (e) {
      text("lead", "This browser cannot draw the 3D picture (" + e.message + "). Please try another one."); show("go", false); errors.push(String(e.message)); if (TEST) tell({ errors }); return;
    }
    scene.scale = Math.min(devicePixelRatio || 1, 2);
    canvas.addEventListener("webglcontextlost", e => { e.preventDefault(); blind = true; });       // the graphics program of the browser crashed: the race goes on, and the picture comes back
    canvas.addEventListener("webglcontextrestored", () => { const old = scene; scene = new Scene(canvas, sharp); scene.scale = old.scale; scene.night = old.night; scene.lay(board); blind = false; });
    build(); pads(); choose(board); show("qr", online());
    if (/^https?:$/.test(location.protocol) && "serviceWorker" in navigator && !TEST) navigator.serviceWorker.register("sw.js").catch(() => {});
    addEventListener("beforeinstallprompt", e => { e.preventDefault(); show("install", true); $("install").onclick = () => { e.prompt(); show("install", false); }; });
    window.RaceCar = { frame, hand, begin, home, choose, boards, get scene() { return scene; }, get race() { return race; }, get mode() { return mode; }, set view(v) { view = v; } };
    if (TEST) tried(); else requestAnimationFrame(loop);
  }

  /** What TC-WEB-8 and TC-WEB-9 look at: three seconds of a race, every view once, and every key and finger as events of the browser. The answer stands in the page. */
  function tell(what) { const pre = document.createElement("pre"); pre.id = "told"; pre.textContent = JSON.stringify(what); document.body.append(pre); }

  function tried() {
    const told = { errors, boards: $("boards").children.length, word: document.querySelector("#start .plate").textContent, drawn: false, laps: 0 };
    try {
      frame(0.016); begin("race"); hand.keys.add("go");
      for (const v of VIEWS) { view = v; blind = true; for (let i = 0; i < 39; i++) frame(0.02); blind = false; frame(0.02); }
      const gl = scene.gl, w = gl.drawingBufferWidth, h = gl.drawingBufferHeight, p = new Uint8Array(4 * w * h), kinds = new Set();
      gl.readPixels(0, 0, w, h, gl.RGBA, gl.UNSIGNED_BYTE, p);
      for (let i = 0; i < p.length; i += 4 * 97) kinds.add((p[i] >> 4) * 256 + (p[i + 1] >> 4) * 16 + (p[i + 2] >> 4));
      told.kinds = kinds.size; told.drawn = kinds.size > 12 && gl.getError() === 0; told.laps = race.referee.laps;
      blind = true;
      const key = (kind, code) => dispatchEvent(new KeyboardEvent(kind, { code, cancelable: true })), wait = n => { for (let i = 0; i < n; i++) frame(0.02); };
      const at = () => ({ v: race.car.v, th: race.car.th, wheel: hand.wheel, way: hand.way, gear: hand.gear, view, mode, out: race.referee.out });
      const finger = (pad, kind, id, x, y) => $(pad).dispatchEvent(new PointerEvent(kind, { pointerId: id, clientX: x, clientY: y, bubbles: true, cancelable: true }));
      hand.keys.clear(); view = "behind"; begin("race"); const keys = told.keys = {};
      key("keydown", "Digit2"); key("keydown", "ArrowUp"); wait(50); keys.go = at();
      key("keydown", "ArrowLeft"); wait(12); keys.left = at(); key("keyup", "ArrowLeft"); key("keydown", "KeyD"); wait(45); keys.right = at(); key("keyup", "KeyD"); wait(20); keys.straight = at();
      key("keyup", "ArrowUp"); key("keydown", "ArrowDown"); wait(60); keys.back = at(); key("keyup", "ArrowDown"); wait(30); keys.stop = at();
      key("keydown", "KeyC"); keys.view = at(); key("keydown", "KeyC"); key("keydown", "KeyC");
      key("keydown", "Digit6"); key("keydown", "KeyW"); for (let i = 0; i < 400 && !race.referee.out; i++) frame(0.02); keys.off = Object.assign(at(), { warns: !$("warn").hidden });
      key("keydown", "KeyR"); frame(0.001); keys.again = Object.assign(at(), { warns: !$("warn").hidden }); key("keyup", "KeyW"); key("keydown", "Escape"); keys.home = at();
      hand.gear = 2; begin("race"); const two = told.fingers = {};
      finger("gas", "pointerdown", 5, 900, 600); wait(40); two.go = at(); finger("steer", "pointerdown", 6, 200, 600); finger("steer", "pointermove", 6, 130, 600); wait(10); two.left = at();
      finger("steer", "pointermove", 6, 900, 600); wait(10); two.right = at(); finger("gas", "pointermove", 5, 900, 400); wait(5); two.faster = at(); finger("gas", "pointermove", 5, 900, 800); wait(90); two.back = at();
      finger("gas", "pointerup", 5, 900, 800); finger("steer", "pointerup", 6, 900, 600); wait(60); two.off = at();
      for (let i = 0; i < 3100 && mode === "race"; i++) frame(0.02); told.end = { mode, rows: $("table").children.length, verdict: $("verdict").textContent };
      blind = false; begin("watch"); frame(0.5); home(); frame(0.016);
    } catch (e) { errors.push(String(e.stack || e)); }
    tell(told);
  }

  main();
})();
