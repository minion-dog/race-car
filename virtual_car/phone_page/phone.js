/* The page of the phone that drives a virtual car (phone_car.py). What the thumbs do goes out, the picture of the car's camera and the numbers of the referee come back:
   one request after the other. No answer, no new request: then the car stops by itself. */

"use strict";

(function () {
  const $ = id => document.getElementById(id), scene = $("scene"), pen = scene.getContext("2d"), me = Math.random().toString(36).slice(2, 12);
  const WHY = { 404: "THIS CAR IS GONE: scan the new code", 409: "ANOTHER PHONE DRIVES THIS CAR" }, PAINTS = ["yellow", "red", "blue", "white"];
  let n = 0, driving = false, moved = false, talking = false, board = null, out = false, last = performance.now();

  Hud.build();
  const hand = new Hands($("steer"), $("gas"));

  function say(what) { $("hint").hidden = !what; Hud.text("hint", what); }

  /** What came with a picture. Without a game (only the program runs) there is no referee: then it is the number of the car alone. */
  function show(car) {
    Hud.text("number", String(car.number));
    moved = moved || hand.way !== 0;
    say(car.done ? car.laps.toFixed(2) + " " + car.unit + " IN 60 SECONDS" : driving && !moved ? "Hold here to drive \u2192" : "");
    if (car.laps === undefined) return;
    Hud.text("laps", car.laps.toFixed(2)); Hud.text("unit", car.unit); Hud.text("time", car.left.toFixed(1)); Hud.speed(car.v);
    $("place").hidden = car.cars.length < 2; Hud.text("place", "PLACE " + car.place + " OF " + car.cars.length + (car.place > 1 ? ", " + car.behind.toFixed(1) + " S BEHIND" : ""));
    $("warn").hidden = !car.out;
    if (car.out && !out && navigator.vibrate) navigator.vibrate(90);
    out = car.out;
    if (board) Hud.map($("map"), board, car.cars.map((c, i) => ({ x: c[0], y: c[1], th: c[2], number: i + 1, paint: PAINTS[i], first: i + 1 === car.number })));
  }

  async function talk() {
    if (talking) return;
    talking = true;
    while (!document.hidden) {
      try {
        const q = driving ? hand : { wheel: 0, way: 0, gear: 2 };
        const answer = await fetch("drive", { method: "POST", body: JSON.stringify({ me, wheel: Number(q.wheel.toFixed(3)), way: q.way, gear: q.gear, n }), signal: AbortSignal.timeout(1500) });
        if (!answer.ok) throw new Error(WHY[answer.status] || "SOMETHING IS WRONG: " + answer.status);
        const car = JSON.parse(answer.headers.get("X-Car"));
        if (answer.status === 200) {
          const picture = await createImageBitmap(await answer.blob());
          pen.drawImage(picture, 0, 0, scene.width, scene.height); picture.close(); n = car.n;
        }
        show(car);
      } catch (e) {
        say(e.name === "Error" ? e.message : "NO CONNECTION: is the window on the PC still open?");
        await new Promise(done => setTimeout(done, 400));
      }
    }
    talking = false;
  }

  function frame(now) {
    hand.move(Math.min((now - last) / 1000, 0.1)); last = now;
    Hud.hands(hand);
    requestAnimationFrame(frame);
  }

  $("drive").addEventListener("click", async () => {
    $("start").hidden = true; $("hud").hidden = false; driving = true;
    try { await document.documentElement.requestFullscreen({ navigationUI: "hide" }); await screen.orientation.lock("landscape"); } catch (e) { /* not every phone lets a page do that */ }
  });
  // a computer that opened the address drives with its keys
  addEventListener("keydown", e => { if (driving && !e.ctrlKey && !e.metaKey && !e.altKey && hand.press(e.code)) e.preventDefault(); });
  addEventListener("keyup", e => hand.release(e.code));
  addEventListener("blur", () => hand.drop());
  addEventListener("contextmenu", e => e.preventDefault());
  document.addEventListener("visibilitychange", () => { hand.drop(); talk(); });

  fetch("board.json").then(q => q.ok ? q.json() : null).then(q => { board = q; $("map").hidden = !q; }).catch(() => {});
  requestAnimationFrame(frame);
  talk();
})();
