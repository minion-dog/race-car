/* The hands of the player: arrow keys or W A S D and 1 to 6, and two thumbs on a phone. Two pages use them: the web version (app.js) and the phone that drives a virtual car (virtual_car/phone_page). */

"use strict";

(function (all) {
  const KEYS = { ArrowLeft: "left", KeyA: "left", ArrowRight: "right", KeyD: "right", ArrowUp: "go", KeyW: "go", ArrowDown: "back", KeyS: "back" };

  /** wheel: -1 = right ... 1 = left. way: 1 = throttle, -1 = back, 0 = let go. gear: 0 to 5. */
  class Hands {
    /** steer, gas: the parts of the page for the left and the right thumb. */
    constructor(steer, gas) {
      Object.assign(this, { wheel: 0, way: 0, gear: 2, keys: new Set(), steering: null, driving: null });
      const range = () => Math.max(56, Math.min(110, Math.min(innerWidth, innerHeight) * 0.2));
      const hold = (e, name, value) => { e.preventDefault(); if (this[name]) return; this[name] = Object.assign({ id: e.pointerId, x: e.clientX, y: e.clientY }, value); try { e.currentTarget.setPointerCapture(e.pointerId); } catch (x) { /* a pointer of the test */ } };
      steer.addEventListener("pointerdown", e => hold(e, "steering", { wheel: 0 }));
      steer.addEventListener("pointermove", e => { const q = this.steering; if (q && q.id === e.pointerId) { const d = Math.max(-1, Math.min(1, (q.x - e.clientX) / range())); q.wheel = Math.sign(d) * Math.abs(d) ** 1.25; } });
      gas.addEventListener("pointerdown", e => hold(e, "driving", { from: this.gear, way: 1 }));
      gas.addEventListener("pointermove", e => {
        const q = this.driving;
        if (!q || q.id !== e.pointerId) return;
        const g = q.from + Math.round((q.y - e.clientY) / (range() * 0.36));
        q.way = g < 0 ? -1 : 1; this.gear = Math.max(0, Math.min(5, g));
      });
      for (const [pad, name] of [[steer, "steering"], [gas, "driving"]]) for (const end of ["pointerup", "pointercancel", "lostpointercapture"]) pad.addEventListener(end, e => { if (this[name] && this[name].id === e.pointerId) this[name] = null; });
    }

    /** A key went down. Returns whether it is one for driving. */
    press(code) {
      if (KEYS[code]) this.keys.add(KEYS[code]);
      else if (/^(Digit|Numpad)[1-6]$/.test(code)) this.gear = Number(code.slice(-1)) - 1;
      else return false;
      return true;
    }

    release(code) { if (KEYS[code]) this.keys.delete(KEYS[code]); }

    /** Nobody holds anything any more: the page is not in front. */
    drop() { this.keys.clear(); this.steering = this.driving = null; }

    /** dt seconds later: the wheel turns towards the hand, or back to the middle. */
    move(dt) {
      const k = this.keys, keyed = (k.has("left") ? 1 : 0) - (k.has("right") ? 1 : 0);
      if (this.steering) this.wheel += (this.steering.wheel - this.wheel) * (1 - Math.exp(-dt / 0.035));
      else { const to = keyed, rate = (to === 0 || to * this.wheel < 0 ? 6.5 : 3.6) * dt; this.wheel += Math.max(-rate, Math.min(rate, to - this.wheel)); }
      this.way = this.driving ? this.driving.way : k.has("go") ? 1 : k.has("back") ? -1 : 0;
    }
  }

  all.Hands = Hands;
})(window);
