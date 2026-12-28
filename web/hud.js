/* The instruments: steering wheel, gears, speed and the round map. Two pages use them: the web version (app.js) and the phone that drives a virtual car (virtual_car/phone_page).
   The page has a <div id="hud">, and style.css gives them their places. */

"use strict";

(function (all) {
  const $ = id => document.getElementById(id), KMH = 0.036, ticks = [];
  const PAINTS = { yellow: ["#f5bf1c", "#17212b"], red: ["#b32420", "#fff"], blue: ["#1c57ad", "#fff"], white: ["#eef2f5", "#17212b"] };      // of a car on the map: its colour, and that of its number

  const PARTS = `
  <div id="steer" class="pad" aria-label="Steering: slide left and right"></div>
  <div id="gas" class="pad" aria-label="Throttle: hold, slide up for faster, down for slower and back"></div>
  <svg id="wheel" viewBox="-100 -100 200 200" aria-hidden="true">
    <g id="turned">
      <path d="M-62 62A88 88 0 1 1 62 62L40 74H-40Z" fill="none" stroke="#0b2f5e" stroke-width="25" stroke-linejoin="round"/>
      <path d="M-62 62A88 88 0 1 1 62 62L40 74H-40Z" fill="none" stroke="#1f7de0" stroke-width="18" stroke-linejoin="round"/>
      <path d="M-81 -34A88 88 0 0 1 -57 -67M81 -34A88 88 0 0 0 57 -67" fill="none" stroke="#0f4f9e" stroke-width="18"/>
      <path d="M-13 -87A88 88 0 0 1 13 -87" fill="none" stroke="#ffcf33" stroke-width="18"/>
      <path d="M-78 -8 -26 -16V14L-74 30ZM78 -8 26 -16V14L74 30ZM-14 24H14L22 68H-22Z" fill="#17283b" stroke="#0a1622" stroke-width="3" stroke-linejoin="round"/>
      <circle r="31" fill="#122a45" stroke="#1f7de0" stroke-width="5"/>
      <path d="M6 -19-13 4H-2L-6 19 13 -4H2Z" fill="#ffcf33"/>
    </g>
  </svg>
  <div id="lever" aria-hidden="true"></div>
  <svg id="gauge" viewBox="-100 -100 200 200" aria-hidden="true">
    <circle r="72" fill="#0d1926" fill-opacity=".82" stroke="#9fe04a" stroke-width="2.5"/>
    <g id="ticks"></g>
    <text id="gear" y="-30" class="amber">GEAR 3 of 6</text>
    <text id="speed" y="22">0.0</text>
    <text y="46" class="unit">km/h</text>
  </svg>
`;

  const text = (id, what) => { const e = typeof id === "string" ? $(id) : id; if (e.textContent !== what) e.textContent = what; };

  /** Puts them into the page: the places for the two thumbs, the wheel, the lever and the speed. */
  function build() {
    $("hud").insertAdjacentHTML("beforeend", PARTS);
    for (let i = 0; i < 26; i++) {                                  // the light segments around the speed: green, yellow, red, and they grow
      const a = (150 + i * 240 / 25) * Math.PI / 180, b = a + 0.115, r0 = 78, r1 = 85 + i * 0.42, p = document.createElementNS("http://www.w3.org/2000/svg", "path"), q = (r, u) => (r * Math.cos(u)).toFixed(1) + " " + (r * Math.sin(u)).toFixed(1);
      p.setAttribute("d", "M" + q(r0, a) + "L" + q(r1, a) + "L" + q(r1, b) + "L" + q(r0, b) + "Z");
      p.dataset.colour = i < 13 ? "#9fe04a" : i < 20 ? "#ffcf33" : "#ff5a4d";
      $("ticks").append(p); ticks.push(p);
    }
    for (const name of ["6", "5", "4", "3", "2", "1", "BACK"]) { const i = document.createElement("i"); i.textContent = name === "BACK" ? "R" : name; $("lever").append(i); }
    speed(0);
  }

  /** v in cm/s. */
  function speed(v) {
    const kmh = Math.abs(v) * KMH, on = Math.round(kmh / 4 * 26);
    text("speed", kmh.toFixed(1));
    ticks.forEach((p, i) => { const c = i < on ? p.dataset.colour : "rgba(90,104,118,.75)"; if (p.getAttribute("fill") !== c) p.setAttribute("fill", c); });
  }

  /** What the hands do now (hands.js). */
  function hands(hand) {
    $("turned").setAttribute("transform", "rotate(" + (-hand.wheel * 110).toFixed(1) + ")");
    text("gear", hand.way < 0 ? "BACK" : "GEAR " + (hand.gear + 1) + " of 6");
    [...$("lever").children].forEach((e, i) => { const g = 5 - i; e.classList.toggle("on", hand.way > 0 ? g >= 0 && g <= hand.gear : hand.way < 0 && g < 0); });
  }

  let road = null;
  /** The round map: the whole board, and everyone on it. A car that is `first` is an arrow, the others are circles with their numbers. */
  function map(c, board, list) {
    const D = c.clientWidth, k = Math.min(devicePixelRatio || 1, 3);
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
      const [x, y] = at([q.x + 1.9 * Math.cos(q.th), q.y + 1.9 * Math.sin(q.th)]), first = q.first;
      if (first) {
        g.save(); g.translate(x, y); g.rotate(-q.th); g.beginPath(); g.moveTo(9 * k, 0); g.lineTo(-6 * k, 6 * k); g.lineTo(-3 * k, 0); g.lineTo(-6 * k, -6 * k); g.closePath();
        g.fillStyle = "#ffcf33"; g.strokeStyle = "#101820"; g.lineWidth = 1.6 * k; g.fill(); g.stroke(); g.restore();
      } else {
        g.beginPath(); g.arc(x, y, 7 * k, 0, 7); g.fillStyle = PAINTS[q.paint][0]; g.fill(); g.strokeStyle = PAINTS[q.paint][1]; g.lineWidth = 1.2 * k; g.stroke();
        g.fillStyle = PAINTS[q.paint][1]; g.font = "700 " + 8.5 * k + "px sans-serif"; g.textAlign = "center"; g.textBaseline = "middle"; g.fillText(q.number, x, y + 0.5 * k);
      }
    }
  }

  all.Hud = { build, text, speed, hands, map };
})(window);
