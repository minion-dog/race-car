/* The 3D picture of the web version: a lab room with daylight, the printed board on its floor, and the cars. Plain WebGL 2, no library.

   Nothing here decides anything about the race: car.js does that. Units: cm. x to the right and y up on the board, z = height.
   The room (walls, windows, lamps) is only arithmetic: the same function room() paints it behind everything and as the reflection in paint, glass and floor. */

"use strict";

(function (all) {

  // ===================================================================
  // THE SHADERS
  // ===================================================================

  const HEAD = `#version 300 es
  precision highp float;
  uniform vec3 eye, sun;
  uniform vec4 walls;                                 // where the room begins and ends: x, y, x, y
  uniform float night;                                // 0 = day, 1 = night
  uniform vec4 car[4];                                // middle x, y, direction, how strong its shadow is (0 = no car)
  const float HIGH = 270.0;

  vec3 lin(vec3 c) { return pow(c, vec3(2.2)); }
  vec3 film(vec3 c) { return pow(clamp((c * (2.51 * c + 0.03)) / (c * (2.43 * c + 0.59) + 0.14), 0.0, 1.0), vec3(1.0 / 2.2)); }
  float hash(vec2 p) { p = fract(p * vec2(123.34, 456.21)); p += dot(p, p + 45.32); return fract(p.x * p.y); }
  float noise(vec2 p) {
    vec2 i = floor(p), f = fract(p); f = f * f * (3.0 - 2.0 * f);
    return mix(mix(hash(i), hash(i + vec2(1, 0)), f.x), mix(hash(i + vec2(0, 1)), hash(i + vec2(1, 1)), f.x), f.y);
  }
  float within(float q, float low, float high, float soft) { return smoothstep(low - soft, low + soft, q) * (1.0 - smoothstep(high - soft, high + soft, q)); }

  // the windows are in the wall at the far y: 1 = glass
  float pane(float x, float z, float soft) {
    float c = mod(x, 175.0) - 87.5, bars = min(1.0, 3.0 / soft);
    float glass = within(c, -68.0, 68.0, soft) * within(z, 88.0, 236.0, soft);
    return glass * (1.0 - bars * within(c, -2.5, 2.5, max(soft * 0.5, 0.3))) * (1.0 - bars * within(z, 186.0, 190.0, max(soft * 0.5, 0.3)));
  }
  // how much of the sun reaches this place through the windows
  float sunny(vec3 p) {
    float t = (walls.w - p.y) / sun.y;
    vec3 q = p + sun * t;
    return pane(q.x, q.z, 7.0) * (1.0 - night);
  }
  // what one sees from p in this direction: the room without its things. soft = how blurred (cm)
  vec3 room(vec3 p, vec3 d, float soft) {
    vec3 t3 = (mix(vec3(walls.xy, 0.0), vec3(walls.zw, HIGH), step(0.0, d)) - p) / (d + vec3(1e-6));
    float t = min(min(t3.x, t3.y), t3.z);
    vec3 q = p + d * t, c;
    if (t == t3.z) {
      if (d.z < 0.0) return lin(vec3(0.66, 0.64, 0.60)) * mix(0.9, 0.03, night);
      vec2 l = abs(mod(q.xy, vec2(190.0, 260.0)) - vec2(95.0, 130.0));
      float lamp = (1.0 - smoothstep(16.0 - soft, 16.0 + soft, l.x)) * (1.0 - smoothstep(66.0 - soft, 66.0 + soft, l.y));
      return mix(lin(vec3(0.84, 0.85, 0.86)) * mix(0.62, 0.02, night), vec3(2.3, 2.3, 2.2), lamp * (1.0 - night));
    }
    bool far = t == t3.y;
    float along = far ? q.x : q.y;
    c = lin(vec3(0.87, 0.875, 0.86)) * mix(0.62, 0.86, smoothstep(0.0, 120.0, q.z)) * (1.0 - 0.15 * smoothstep(200.0, 270.0, q.z));
    if (far && d.y > 0.0) {                           // the wall with the windows: against the light it looks darker
      float glass = pane(q.x, q.z, soft);
      float frame = pane(q.x, q.z, soft + 6.0) - glass;
      c = mix(c * 0.72, lin(vec3(0.93)), clamp(frame, 0.0, 1.0) * 0.6);
      vec3 sky = mix(vec3(2.1, 2.3, 2.5), vec3(1.3, 1.6, 2.1), clamp((q.z - 88.0) / 150.0, 0.0, 1.0));
      c = mix(c, mix(sky, vec3(0.05, 0.07, 0.12), night), glass);
      c = mix(c * mix(1.0, 0.05, night), c, glass);
      return mix(c, lin(vec3(0.36, 0.38, 0.41)) * mix(1.0, 0.05, night), within(q.z, -1.0, 9.0, 0.2 + soft * 0.3));
    }
    if (far) {                                        // the wall across from it: a whiteboard, and a notice board of cork
      float edge = within(along, walls.x + 150.0, walls.x + 390.0, 0.4 + soft) * within(q.z, 86.0, 204.0, 0.4 + soft);
      float inside = within(along, walls.x + 153.0, walls.x + 387.0, 0.4 + soft) * within(q.z, 89.0, 201.0, 0.4 + soft);
      c = mix(mix(c, lin(vec3(0.42, 0.44, 0.47)), edge), lin(vec3(0.95, 0.96, 0.97)), inside);
      float cork = within(along, walls.x + 440.0, walls.x + 540.0, 0.4 + soft) * within(q.z, 100.0, 190.0, 0.4 + soft);
      c = mix(c, lin(vec3(0.70, 0.55, 0.38)), cork);
    } else if (d.x > 0.0) {                           // a door
      float door = within(along, walls.y + 90.0, walls.y + 180.0, 0.4 + soft) * within(q.z, -1.0, 208.0, 0.4 + soft);
      c = mix(c, lin(vec3(0.47, 0.55, 0.60)), door);
    } else {                                          // a dark blue stripe all along, as in many corridors
      c = mix(c, lin(vec3(0.60, 0.66, 0.71)), within(q.z, -1.0, 74.0, 0.4 + soft));
    }
    c = mix(c, lin(vec3(0.36, 0.38, 0.41)), within(q.z, -1.0, 9.0, 0.2 + soft * 0.3));
    return c * mix(1.0, 0.045, night);
  }
  // the lamps of the cars at night: how bright they make this place of the floor
  float lamps(vec3 p) {
    float light = 0.0;
    if (night < 0.5) return light;
    for (int i = 0; i < 4; i++) {
      if (car[i].w <= 0.0) continue;
      float c = cos(car[i].z), s = sin(car[i].z);
      vec2 q = p.xy - car[i].xy; q = vec2(c * q.x + s * q.y, c * q.y - s * q.x);
      for (float side = -1.0; side < 2.0; side += 2.0) {
        vec2 v = q - vec2(3.4, 1.05 * side);
        float r = length(v), a = atan(v.y, v.x);
        light += exp(-a * a / 0.11) * smoothstep(0.5, 6.0, r) / (1.0 + r * r / 420.0) * exp(-p.z * 0.06);
      }
    }
    return light * night;
  }
  vec3 daylight(vec3 p, vec3 n) {                     // the soft light from everywhere, without the sun
    vec3 soft = mix(vec3(0.27, 0.255, 0.235), vec3(0.40, 0.435, 0.49), 0.5 + 0.5 * n.z) * (1.0 + 0.22 * n.y);
    return soft * mix(1.0, 0.05, night);
  }
  const vec3 SUN = vec3(2.15, 1.93, 1.60), LAMP = vec3(1.9, 1.75, 1.45);
  `;

  const ROOM_V = `#version 300 es
  out vec2 at; void main() { at = vec2(float((gl_VertexID << 1) & 2), float(gl_VertexID & 2)) * 2.0 - 1.0; gl_Position = vec4(at, 0.99999, 1.0); }`;
  const ROOM_F = HEAD + `
  in vec2 at; out vec4 colour; uniform vec3 front, right, over; uniform vec4 lens;
  void main() {
    vec3 d = normalize(front + right * (at.x - lens.z) * lens.x + over * (at.y - lens.w) * lens.y);
    colour = vec4(film(room(eye, d, 0.35)), 1.0);
  }`;

  const FLOOR_V = `#version 300 es
  precision highp float;
  uniform mat4 view; uniform vec4 walls; out vec2 at;
  void main() { vec2 q = vec2(float(gl_VertexID & 1), float((gl_VertexID >> 1) & 1)); at = mix(walls.xy, walls.zw, q); gl_Position = view * vec4(at, 0.0, 1.0); }`;
  const FLOOR_F = HEAD + `
  in vec2 at; out vec4 colour; uniform sampler2D paper; uniform vec2 size;
  float box(vec2 q, vec2 h, float r) { vec2 d = abs(q) - h + r; return length(max(d, 0.0)) + min(max(d.x, d.y), 0.0) - r; }
  void main() {
    vec3 p = vec3(at, 0.0), v = normalize(eye - p);
    float far = length(eye - p), fine = max(fwidth(at.x), fwidth(at.y));
    // tiles
    vec2 g = at / 45.0, id = floor(g), e = 22.5 - abs(fract(g) - 0.5) * 45.0;
    float joint = 1.0 - smoothstep(0.16, 0.16 + fine + 0.05, min(e.x, e.y));
    vec3 base = lin(vec3(0.66, 0.64, 0.605)) * (0.93 + 0.13 * hash(id)) * (0.96 + 0.08 * noise(at * 0.11 + id * 7.0));
    base = mix(base, lin(vec3(0.42, 0.41, 0.39)), joint * clamp(0.32 / fine, 0.0, 1.0) * 0.8);
    float gloss = 1.0;
    // the board lies on them
    float edge = box(at - size * 0.5, size * 0.5, 0.25);
    float on = 1.0 - smoothstep(-fine * 0.5, fine * 0.5, edge);
    vec3 print = texture(paper, vec2(at.x / size.x, 1.0 - at.y / size.y)).rgb * (0.975 + 0.05 * noise(at * 0.045));
    base = mix(base, print, on); gloss = mix(gloss, 0.30, on);
    float open = 1.0 - (1.0 - on) * 0.42 * exp(-max(edge, 0.0) / 0.55);
    // the shadows of the cars: soft under them, and long where the sun comes in
    float shade = 1.0;
    for (int i = 0; i < 4; i++) {
      if (car[i].w <= 0.0) continue;
      float c = cos(car[i].z), s = sin(car[i].z);
      vec2 q = at - car[i].xy; if (dot(q, q) > 400.0) continue;
      q = vec2(c * q.x + s * q.y, c * q.y - s * q.x);
      vec2 fall = -vec2(c * sun.x + s * sun.y, c * sun.y - s * sun.x) / sun.z;
      open *= 1.0 - 0.86 * car[i].w * smoothstep(1.3, -1.1, box(q, vec2(3.35, 1.5), 0.6));
      float dark = 1e3;
      for (int k = 0; k < 9; k++) {
        float t = float(k) / 8.0;
        dark = min(dark, box(q - fall * mix(0.3, 1.5, t), vec2(3.4, 1.55), 0.4));
        dark = min(dark, box(q + vec2(1.05, 0.0) - fall * mix(1.5, 2.45, t), vec2(2.1, 1.38), 0.3));
        dark = min(dark, box(q + vec2(1.1, 0.0) - fall * mix(2.45, 3.55, t), vec2(1.55, 0.98), 0.1));
      }
      vec2 a = q - vec2(-2.3, 0.72) - fall * 3.5, b = fall * 3.0;                   // the antenna
      float thin = length(a - b * clamp(dot(a, b) / dot(b, b), 0.0, 1.0)) - 0.05;
      shade *= 1.0 - car[i].w * (1.0 - smoothstep(-0.20, 0.34, dark)) * 0.97;
      shade *= 1.0 - car[i].w * (1.0 - smoothstep(0.0, 0.16, thin)) * 0.55;
    }
    vec3 light = daylight(p, vec3(0, 0, 1)) * open + SUN * sun.z * sunny(p) * shade * mix(1.0, open, 0.35) + LAMP * lamps(p) * open;
    float f = gloss * (0.030 + 0.36 * pow(1.0 - max(v.z, 0.0), 5.0));
    vec3 mirror = room(p, reflect(-v, vec3(0, 0, 1)), mix(11.0, 45.0, on)) * open;
    colour = vec4(film(base * light + mirror * f), 1.0);
  }`;

  const THING_V = `#version 300 es
  precision highp float;
  in vec3 pos, nor; in vec4 tint; uniform mat4 view, model; out vec3 p, n; out vec4 t; out float low;
  void main() { vec4 w = model * vec4(pos, 1.0); p = w.xyz; n = mat3(model) * nor; t = tint; low = pos.z; gl_Position = view * w; }`;
  const THING_F = HEAD + `
  in vec3 p, n; in vec4 t; in float low; out vec4 colour; uniform float ghost; uniform vec3 paint; uniform float dim;               // ghost: 0 = a solid car, otherwise how much of the ghost is seen
  void main() {
    vec3 m = normalize(n), v = normalize(eye - p);
    if (dot(m, v) < 0.0) m = -m;
    vec3 base = lin(t.r < 0.0 ? paint : t.rgb);       // red below 0 = the colour of this car
    if (t.r < 0.0) base *= t.g;
    float up = clamp(p.z / 1.4, 0.0, 1.0);
    float open = mix(0.42, 1.0, up * up * (3.0 - 2.0 * up)) * dim;
    float s = max(dot(m, sun), 0.0) * sunny(p);
    vec3 light = daylight(p, m) * open + SUN * s + LAMP * lamps(p) * 0.35 * clamp(0.3 - dot(m.xy, normalize(p.xy - eye.xy)), 0.0, 1.0);
    vec3 c = base * light;
    float edge = pow(1.0 - max(dot(m, v), 0.0), 5.0);
    if (t.a > 0.5 && t.a < 2.5) {                     // 1 = paint, 2 = glass: they mirror the room
      float f = t.a < 1.5 ? 0.045 + 0.6 * edge : 0.10 + 0.8 * edge;
      c += room(p, reflect(-v, m), t.a < 1.5 ? 16.0 : 6.0) * f * mix(0.5, 1.0, up);
      vec3 h = normalize(sun + v);
      c += SUN * pow(max(dot(m, h), 0.0), t.a < 1.5 ? 180.0 : 400.0) * sunny(p) * 1.6;
    } else if (t.a > 2.5) c = base * mix(1.15, 3.2, night) + c * 0.3;               // 3 = a lamp
    else c += room(p, reflect(-v, m), 40.0) * edge * 0.10;
    colour = vec4(film(c), ghost > 0.0 ? ghost * (0.50 + 0.45 * pow(1.0 - max(dot(m, v), 0.0), 2.0)) : 1.0);
  }`;

  // ===================================================================
  // ARITHMETIC
  // ===================================================================

  const minus = (a, b) => [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
  const cross = (a, b) => [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
  const dot = (a, b) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
  const unit = a => { const q = Math.hypot(a[0], a[1], a[2]) || 1; return [a[0] / q, a[1] / q, a[2] / q]; };

  function times(a, b) {
    const o = new Float32Array(16);
    for (let c = 0; c < 4; c++) for (let r = 0; r < 4; r++) o[4 * c + r] = a[r] * b[4 * c] + a[4 + r] * b[4 * c + 1] + a[8 + r] * b[4 * c + 2] + a[12 + r] * b[4 * c + 3];
    return o;
  }

  /** A place in the world: moved to x, y, z, then turned around z (yaw), y (pitch) and x (roll). */
  function placed(x, y, z, yaw, pitch, roll) {
    const a = Math.cos(yaw), b = Math.sin(yaw), c = Math.cos(pitch), d = Math.sin(pitch), e = Math.cos(roll), f = Math.sin(roll);
    return new Float32Array([a * c, b * c, -d, 0, a * d * f - b * e, b * d * f + a * e, c * f, 0, a * d * e + b * f, b * d * e - a * f, c * e, 0, x, y, z, 1]);
  }

  // ===================================================================
  // SHAPES
  // ===================================================================

  /** Triangles that are put together from simple shapes. Every corner: place, normal, colour, kind of surface (0 dull, 1 paint, 2 glass, 3 lamp). */
  class Shape {
    constructor() { this.v = []; this.i = []; }

    corner(p, n, c, kind) { this.v.push(p[0], p[1], p[2], n[0], n[1], n[2], c[0], c[1], c[2], kind); return this.v.length / 10 - 1; }

    /** A box with round edges of radius r. bend: moves every corner, for example to make a slanted windscreen. */
    box(x0, x1, y0, y1, z0, z1, r, c, kind, bend) {
      const lo = [x0, y0, z0], hi = [x1, y1, z1], steps = r > 0.09 ? 3 : 1, first = this.v.length / 10, from = this.i.length;
      const cut = axis => {
        const out = [];
        for (let k = 0; k <= steps; k++) out.push(lo[axis] + r * (1 - Math.cos(k / steps * Math.PI / 2)));
        for (let k = steps; k >= 0; k--) out.push(hi[axis] - r * (1 - Math.cos(k / steps * Math.PI / 2)));
        return out;
      };
      for (let axis = 0; axis < 3; axis++) for (const side of [0, 1]) {
        const u = (axis + 1) % 3, w = (axis + 2) % 3, U = cut(u), W = cut(w), start = this.v.length / 10;
        for (const a of U) for (const b of W) {
          const p = [0, 0, 0]; p[axis] = side ? hi[axis] : lo[axis]; p[u] = a; p[w] = b;
          const q = p.map((v, k) => Math.max(lo[k] + r, Math.min(hi[k] - r, v))), n = unit(minus(p, q));
          this.corner(q.map((v, k) => v + n[k] * r), n, c, kind);
        }
        for (let a = 0; a + 1 < U.length; a++) for (let b = 0; b + 1 < W.length; b++) {
          const k = start + a * W.length + b, m = W.length;
          if (side) this.i.push(k, k + m, k + m + 1, k, k + m + 1, k + 1); else this.i.push(k, k + m + 1, k + m, k, k + 1, k + m + 1);
        }
      }
      if (bend) this.bent(first, from, bend);
      return this;
    }

    /** Moves the corners from number `first` on and works out their normals again: the mean of the faces that meet there. */
    bent(first, from, bend) {
      const v = this.v, sums = new Map(), key = k => [0, 1, 2].map(q => Math.round(v[10 * k + q] * 2000)).join();
      for (let k = first; k < v.length / 10; k++) { const p = bend(v[10 * k], v[10 * k + 1], v[10 * k + 2]); v[10 * k] = p[0]; v[10 * k + 1] = p[1]; v[10 * k + 2] = p[2]; }
      const at = k => [v[10 * k], v[10 * k + 1], v[10 * k + 2]];
      for (let q = from; q < this.i.length; q += 3) {
        const [a, b, c] = [this.i[q], this.i[q + 1], this.i[q + 2]], n = cross(minus(at(b), at(a)), minus(at(c), at(a)));
        for (const k of [a, b, c]) { const s = sums.get(key(k)) || [0, 0, 0]; sums.set(key(k), [s[0] + n[0], s[1] + n[1], s[2] + n[2]]); }
      }
      for (let k = first; k < v.length / 10; k++) { const n = unit(sums.get(key(k)) || [0, 0, 1]); v[10 * k + 3] = n[0]; v[10 * k + 4] = n[1]; v[10 * k + 5] = n[2]; }
    }

    /** Something round: a line of [radius, height] that is turned around an axis. put: where a point (x, y, height) belongs. */
    round(line, n, c, kind, put) {
      const place = put || ((x, y, h) => [x, y, h]);
      for (let k = 0; k + 1 < line.length; k++) {
        const [r0, h0] = line[k], [r1, h1] = line[k + 1], start = this.v.length / 10, tint = Array.isArray(c[0]) ? c[k] : c;
        const nr = h1 - h0, nh = r0 - r1, q = Math.hypot(nr, nh) || 1, o = place(0, 0, 0);
        for (let a = 0; a <= n; a++) {
          const x = Math.cos(2 * Math.PI * a / n), y = Math.sin(2 * Math.PI * a / n), m = minus(place(x * nr / q, y * nr / q, nh / q), o);
          this.corner(place(x * r0, y * r0, h0), m, tint, kind); this.corner(place(x * r1, y * r1, h1), m, tint, kind);
        }
        for (let a = 0; a < n; a++) { const b = start + 2 * a; this.i.push(b, b + 2, b + 3, b, b + 3, b + 1); }
      }
      return this;
    }
  }

  const OWN = [-1, 1, 0], OWN_DARK = [-1, 0.62, 0], BLACK = [0.10, 0.10, 0.11], RUBBER = [0.13, 0.13, 0.14], GLASS = [0.12, 0.14, 0.17], SILVER = [0.72, 0.73, 0.75];

  /** The toy car, its middle at 0, 0, driving to +x: the measures are those of virtual_car/toy.py. number: written on its roof. */
  function carShape(number) {
    const s = new Shape();
    s.box(-3.42, 3.42, -1.55, 1.55, 0.42, 1.46, 0.2, OWN, 1, (x, y, z) => [x, y * (1 - 0.035 * Math.max(0, z - 1.0)), z + (z > 1 && x > 1 ? -0.11 * (x - 1) / 2.4 : 0)]);      // body, the bonnet falls a little
    s.box(-3.30, 1.62, -1.44, 1.44, 1.36, 2.42, 0.12, GLASS, 2, (x, y, z) => { const up = (z - 1.36) / 1.06; return [x > 0 ? x - 0.95 * up : x + 0.22 * up, y * (1 - 0.10 * up), z]; });     // windows all round
    s.box(-3.16, 0.78, -1.34, 1.34, 2.34, 2.52, 0.08, OWN, 1);                      // roof
    for (const y of [-1, 1]) {
      for (const [x0, lean, wide] of [[1.44, -0.95, 0.15], [-0.42, 0, 0.17], [-1.92, 0, 0.16], [-3.24, 0.2, 0.2]]) {                                // the posts between the windows
        s.box(x0, x0 + wide, y * 1.405 - 0.05, y * 1.405 + 0.05, 1.4, 2.4, 0.03, OWN, 1, (x, q, z) => { const up = (z - 1.36) / 1.06; return [x + lean * up, q * (1 - 0.10 * up), z]; });
      }
      s.box(-3.3, 1.5, y * 1.45 - 0.05, y * 1.45 + 0.05, 1.38, 1.47, 0.03, BLACK, 0);
      s.box(-1.25, 1.42, y * 1.55 - 0.09, y * 1.55 + 0.09, 0.40, 0.56, 0.05, BLACK, 0);           // sill
      s.box(1.34, 1.62, y * 1.74 - 0.17, y * 1.74 + 0.17, 1.44, 1.68, 0.07, OWN_DARK, 1);         // mirror
      for (const x of [-1.9, 2.12]) s.round([[0.0, 0], [0.74, 0], [0.74, 0.12], [0.62, 0.14]], 28, BLACK, 0, (a, b, h) => [x + a, y * (1.47 + h), Math.max(0.55 + b * 0.97, 0.43)]);          // wheel arches
      s.box(3.33, 3.46, y * 1.12 - 0.27, y * 1.12 + 0.27, 0.90, 1.24, 0.05, [1.0, 0.97, 0.88], 3);                                                 // lamps
      s.box(-3.47, -3.36, y * 1.28 - 0.15, y * 1.28 + 0.15, 0.80, 1.30, 0.04, [0.80, 0.09, 0.08], 3);
      s.box(-2.9, 0.5, y * 1.12 - 0.05, y * 1.12 + 0.05, 2.52, 2.62, 0.03, BLACK, 0);              // rails on the roof
    }
    s.box(3.34, 3.45, -0.78, 0.78, 0.88, 1.24, 0.04, BLACK, 0);                     // grille
    for (let k = -2; k <= 2; k++) s.box(3.42, 3.48, k * 0.3 - 0.03, k * 0.3 + 0.03, 0.92, 1.2, 0.01, SILVER, 1);
    s.box(3.28, 3.62, -1.5, 1.5, 0.42, 0.78, 0.1, BLACK, 0);                        // bumpers
    s.box(-3.62, -3.28, -1.5, 1.5, 0.42, 0.78, 0.1, BLACK, 0);
    s.box(-3.50, -3.40, -0.48, 0.48, 0.92, 1.18, 0.02, [0.93, 0.93, 0.90], 0);
    s.box(-2.65, 0.45, -0.98, 0.98, 2.52, 3.55, 0.09, BLACK, 1);                    // the case with the camera
    s.box(-2.69, 0.49, -1.02, 1.02, 3.08, 3.15, 0.02, [0.2, 0.2, 0.21], 0);
    for (let k = 0; k < 4; k++) s.box(-2.70, -2.62, -0.62, 0.62, 2.68 + 0.1 * k, 2.73 + 0.1 * k, 0.01, [0.24, 0.24, 0.25], 0);
    s.round([[0.40, 0.40], [0.40, 0.92], [0.33, 0.98], [0.33, 0.86], [0, 0.86]], 26, [[0.16, 0.16, 0.17], [0.3, 0.3, 0.31], [0.05, 0.05, 0.06], [0.04, 0.05, 0.09]], 1, (a, b, h) => [h, a, 3.02 + b]);       // its lens
    s.round([[0.075, 3.5], [0.055, 5.9], [0.10, 5.92], [0.10, 6.1], [0, 6.14]], 10, [0.07, 0.07, 0.08], 0, (a, b, h) => [-2.3 + a - 0.05 * (h - 3.5), 0.72 + b, h]);
    if (number) digits(s, String(number)); else s.box(-1.95, -0.2, -0.16, 0.16, 3.55, 3.57, 0.005, [0.93, 0.74, 0.2], 0);
    return s;
  }

  /** Writes a number on the roof, to be read from behind: every digit is up to seven strokes. */
  function digits(s, text) {
    const ON = { 0: "abcdef", 1: "bc", 2: "abged", 3: "abgcd", 4: "fgbc", 5: "afgcd", 6: "afgedc", 7: "abc", 8: "abcdefg", 9: "abcdfg" };
    const h = 1.45, w = 0.62, t = 0.17, x0 = -1.85, white = [0.97, 0.97, 0.95];
    s.box(-2.35, 0.15, -0.88, 0.88, 3.54, 3.565, 0.005, OWN_DARK, 0);
    [...text].forEach((d, k) => {
      const left = (text.length * (w + 0.22) - 0.22) / 2 - k * (w + 0.22);
      const bar = (a, b, c, e) => s.box(x0 + a, x0 + b, left - e, left - c, 3.56, 3.585, 0.005, white, 0);
      const strokes = { a: [h - t, h, 0, w], d: [0, t, 0, w], g: [(h - t) / 2, (h + t) / 2, 0, w], f: [h / 2, h, 0, t], b: [h / 2, h, w - t, w], e: [0, h / 2, 0, t], c: [0, h / 2, w - t, w] };
      for (const q of ON[d] || "") bar(...strokes[q]);
    });
  }

  /** One wheel, its hub to the left (+y). */
  function wheelShape() {
    const s = new Shape(), put = (a, b, h) => [a, h, b];
    s.round([[0.0, -0.24], [0.48, -0.24], [0.55, -0.17], [0.55, 0.17], [0.49, 0.24], [0.36, 0.24], [0.34, 0.17], [0, 0.17]], 26, [RUBBER, RUBBER, RUBBER, RUBBER, RUBBER, SILVER, [0.22, 0.22, 0.24]], 0, put);
    for (let k = 0; k < 5; k++) {
      const c = Math.cos(2 * Math.PI * k / 5), d = Math.sin(2 * Math.PI * k / 5);
      s.box(0.02, 0.36, 0.16, 0.225, -0.055, 0.055, 0.01, SILVER, 1, (x, y, z) => [x * c - z * d, y, x * d + z * c]);
    }
    s.round([[0.1, 0.16], [0.1, 0.25], [0, 0.26]], 12, SILVER, 1, put);
    for (let k = 0; k < 18; k++) {                                  // the tread
      const c = Math.cos(2 * Math.PI * k / 18), d = Math.sin(2 * Math.PI * k / 18);
      s.box(0.535, 0.575, -0.2, 0.2, -0.045, 0.045, 0.01, RUBBER, 0, (x, y, z) => [x * c - z * d, y, x * d + z * c]);
    }
    return s;
  }

  /** The things of the lab around the board: tables, stools, a cupboard, and two cones. */
  function labShape(size, walls) {
    const s = new Shape(), wood = [0.80, 0.70, 0.56], grey = [0.42, 0.44, 0.47], blue = [0.30, 0.42, 0.55];
    const table = (x, y, a, b) => {
      s.box(x, x + a, y, y + b, 71, 74.5, 0.5, wood, 0);
      for (const [u, v] of [[4, 4], [a - 8, 4], [4, b - 8], [a - 8, b - 8]]) s.box(x + u, x + u + 4, y + v, y + v + 4, 0, 71, 0.3, grey, 0);
      s.box(x + 5, x + a - 5, y + b / 2 - 1.5, y + b / 2 + 1.5, 12, 15, 0.2, grey, 0);
    };
    const stool = (x, y) => {
      s.round([[0, 47.5], [16, 47.5], [17, 46.5], [17, 44.5], [0, 44.5]], 24, [blue, blue, blue, grey], 0, (a, b, h) => [x + a, y + b, h]);
      for (let k = 0; k < 4; k++) { const c = Math.cos(k * Math.PI / 2 + 0.6), d = Math.sin(k * Math.PI / 2 + 0.6); s.round([[1.3, 0], [1.3, 45]], 8, grey, 0, (a, b, h) => [x + a + c * (18 - h * 0.13), y + b + d * (18 - h * 0.13), h]); }
    };
    const cone = (x, y) => {
      const red = [0.86, 0.30, 0.10], white = [0.95, 0.95, 0.94];
      s.box(x - 5, x + 5, y - 5, y + 5, 0, 0.8, 0.3, red, 0);
      s.round([[3.7, 0.8], [2.75, 5], [2.1, 8], [1.4, 11], [0.75, 14], [0, 14.1]], 26, [red, white, red, white, red], 0, (a, b, h) => [x + a, y + b, h]);
    };
    table(walls[0] + 20, walls[3] - 95, 180, 75); table(walls[2] - 215, walls[3] - 95, 190, 75); table(walls[0] + 25, walls[1] + 60, 75, 170);
    stool(walls[0] + 250, walls[3] - 60); stool(walls[0] + 130, walls[1] + 130); stool(walls[2] - 130, walls[3] - 130);
    s.box(walls[2] - 48, walls[2] - 2, walls[1] + 230, walls[1] + 400, 0, 92, 0.6, [0.62, 0.66, 0.69], 0);
    for (let k = 0; k < 4; k++) s.box(walls[2] - 49.2, walls[2] - 47, walls[1] + 233 + 42 * k, walls[1] + 271 + 42 * k, 4, 89, 0.5, [0.70, 0.74, 0.77], 0);
    s.box(walls[2] - 40, walls[2] - 12, walls[1] + 250, walls[1] + 290, 92, 116, 0.8, [0.20, 0.21, 0.23], 0);
    cone(-24, size[1] * 0.86); cone(size[0] + 22, size[1] * 0.20); cone(size[0] * 0.7, size[1] + 26);
    return s;
  }

  // ===================================================================
  // THE SCENE
  // ===================================================================

  const PAINT = { yellow: [0.98, 0.76, 0.10], red: [0.80, 0.16, 0.14], blue: [0.13, 0.36, 0.72], white: [0.93, 0.94, 0.95] };

  class Scene {
    constructor(canvas, sharp) {
      const gl = canvas.getContext("webgl2", { antialias: true, alpha: false, powerPreference: "high-performance", preserveDrawingBuffer: false });
      if (!gl) throw new Error("this browser has no WebGL 2");
      this.gl = gl; this.canvas = canvas; this.sharp = sharp || 4096; this.scale = 1;
      this.room = this.program(ROOM_V, ROOM_F); this.floor = this.program(FLOOR_V, FLOOR_F); this.thing = this.program(THING_V, THING_F);
      this.none = gl.createVertexArray();
      this.cars = new Map();
      this.wheel = this.mesh(wheelShape());
      this.sun = unit([0.42, 0.75, 0.60]);
      this.night = 0;
      gl.enable(gl.DEPTH_TEST); gl.enable(gl.CULL_FACE);
    }

    program(vertex, fragment) {
      const gl = this.gl, p = gl.createProgram();
      for (const [kind, text] of [[gl.VERTEX_SHADER, vertex], [gl.FRAGMENT_SHADER, fragment]]) {
        const s = gl.createShader(kind);
        gl.shaderSource(s, text.trim()); gl.compileShader(s);
        if (!gl.getShaderParameter(s, gl.COMPILE_STATUS)) throw new Error("shader: " + gl.getShaderInfoLog(s));
        gl.attachShader(p, s);
      }
      ["pos", "nor", "tint"].forEach((name, i) => gl.bindAttribLocation(p, i, name));
      gl.linkProgram(p);
      if (!gl.getProgramParameter(p, gl.LINK_STATUS)) throw new Error("shader: " + gl.getProgramInfoLog(p));
      const at = {};
      for (let i = 0; i < gl.getProgramParameter(p, gl.ACTIVE_UNIFORMS); i++) { const name = gl.getActiveUniform(p, i).name; at[name.replace("[0]", "")] = gl.getUniformLocation(p, name); }
      return { p, at };
    }

    mesh(shape) {
      const gl = this.gl, vao = gl.createVertexArray();
      gl.bindVertexArray(vao);
      gl.bindBuffer(gl.ARRAY_BUFFER, gl.createBuffer()); gl.bufferData(gl.ARRAY_BUFFER, new Float32Array(shape.v), gl.STATIC_DRAW);
      gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, gl.createBuffer()); gl.bufferData(gl.ELEMENT_ARRAY_BUFFER, new Uint32Array(shape.i), gl.STATIC_DRAW);
      [[3, 0], [3, 12], [4, 24]].forEach(([n, from], i) => { gl.enableVertexAttribArray(i); gl.vertexAttribPointer(i, n, gl.FLOAT, false, 40, from); });
      gl.bindVertexArray(null);
      return { vao, n: shape.i.length };
    }

    /** Lays a board (car.js unpack) on the floor. */
    lay(board) {
      const gl = this.gl, [w, h] = board.size, most = Math.min(gl.getParameter(gl.MAX_TEXTURE_SIZE), this.sharp), k = most / Math.max(w, h);
      const sheet = document.createElement("canvas"); sheet.width = Math.round(w * k); sheet.height = Math.round(h * k);
      drawBoard(sheet.getContext("2d"), board, k, sheet.height);
      if (!this.paper) this.paper = gl.createTexture();
      gl.bindTexture(gl.TEXTURE_2D, this.paper);
      gl.pixelStorei(gl.UNPACK_FLIP_Y_WEBGL, false);
      gl.texImage2D(gl.TEXTURE_2D, 0, gl.SRGB8_ALPHA8, gl.RGBA, gl.UNSIGNED_BYTE, sheet);
      gl.generateMipmap(gl.TEXTURE_2D);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR_MIPMAP_LINEAR);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE); gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
      const flat = gl.getExtension("EXT_texture_filter_anisotropic");
      if (flat) gl.texParameterf(gl.TEXTURE_2D, flat.TEXTURE_MAX_ANISOTROPY_EXT, Math.min(16, gl.getParameter(flat.MAX_TEXTURE_MAX_ANISOTROPY_EXT)));
      this.size = [w, h];
      this.walls = [w / 2 - 330, h / 2 - 360, w / 2 + 330, h / 2 + 290];
      this.lab = this.mesh(labShape(this.size, this.walls));
    }

    /** Draws one picture. view: eye, at, up, fov (radians, of the smaller side of the picture when wide is set), shift (how far the middle of the picture is moved, -1 to 1).
        cars: x, y (rear axle), th, steer (radians), spin, roll, pitch, paint, number, ghost (0 = solid, up to 1), hidden. */
    draw(view, cars) {
      const gl = this.gl, c = this.canvas, w = Math.max(1, Math.round(c.clientWidth * this.scale)), h = Math.max(1, Math.round(c.clientHeight * this.scale));
      if (c.width !== w || c.height !== h) { c.width = w; c.height = h; }
      gl.viewport(0, 0, w, h);
      const front = unit(minus(view.at, view.eye)), right = unit(cross(front, view.up)), over = cross(right, front), e = view.eye, [sx, sy] = view.shift || [0, 0];
      const ty = Math.tan(view.fov / 2), tx = ty * w / h, near = 0.6, far = 1500;
      const look = new Float32Array([right[0], over[0], -front[0], 0, right[1], over[1], -front[1], 0, right[2], over[2], -front[2], 0, -dot(right, e), -dot(over, e), dot(front, e), 1]);
      const lens = new Float32Array([1 / tx, 0, 0, 0, 0, 1 / ty, 0, 0, -sx, -sy, (far + near) / (near - far), -1, 0, 0, 2 * far * near / (near - far), 0]);
      this.view = times(lens, look);
      const shadows = new Float32Array(16);
      cars.slice(0, 4).forEach((q, i) => shadows.set([q.x + 1.9 * Math.cos(q.th), q.y + 1.9 * Math.sin(q.th), q.th, q.ghost ? 0.45 * q.ghost : 1], 4 * i));
      const common = s => {
        gl.useProgram(s.p);
        gl.uniform3fv(s.at.eye, e); gl.uniform3fv(s.at.sun, this.sun); gl.uniform4fv(s.at.walls, this.walls); gl.uniform1f(s.at.night, this.night); gl.uniform4fv(s.at.car, shadows);
        if (s.at.view) gl.uniformMatrix4fv(s.at.view, false, this.view);
      };
      gl.clear(gl.DEPTH_BUFFER_BIT);
      gl.disable(gl.BLEND);

      common(this.floor);
      gl.bindVertexArray(this.none);
      gl.uniform2fv(this.floor.at.size, this.size); gl.activeTexture(gl.TEXTURE0); gl.bindTexture(gl.TEXTURE_2D, this.paper); gl.uniform1i(this.floor.at.paper, 0);
      gl.disable(gl.CULL_FACE); gl.drawArrays(gl.TRIANGLE_STRIP, 0, 4); gl.enable(gl.CULL_FACE);

      common(this.thing);
      gl.disable(gl.CULL_FACE);
      const still = placed(0, 0, 0, 0, 0, 0);
      this.one(this.lab, still, [1, 1, 1], 0, 0.85);
      for (const q of cars) if (!q.ghost && !q.hidden) this.whole(q);

      common(this.room);
      gl.bindVertexArray(this.none);
      gl.uniform3fv(this.room.at.front, front); gl.uniform3fv(this.room.at.right, right); gl.uniform3fv(this.room.at.over, over); gl.uniform4f(this.room.at.lens, tx, ty, sx, sy);
      gl.depthFunc(gl.LEQUAL); gl.drawArrays(gl.TRIANGLES, 0, 3);

      const ghosts = cars.filter(q => q.ghost && !q.hidden).sort((a, b) => Math.hypot(b.x - e[0], b.y - e[1]) - Math.hypot(a.x - e[0], a.y - e[1]));
      if (ghosts.length) {
        common(this.thing);
        for (const q of ghosts) {                                   // first only its depth: so one looks through the whole car, not into it
          gl.colorMask(false, false, false, false); this.whole(q);
          gl.colorMask(true, true, true, true); gl.enable(gl.BLEND); gl.blendFunc(gl.SRC_ALPHA, gl.ONE_MINUS_SRC_ALPHA); this.whole(q);
          gl.disable(gl.BLEND);
        }
      }
      gl.depthFunc(gl.LESS); gl.enable(gl.CULL_FACE);
      gl.bindVertexArray(null);
    }

    /** One car: body and four wheels. */
    whole(q) {
      const key = q.number || "", paint = PAINT[q.paint] || PAINT.yellow;
      if (!this.cars.has(key)) this.cars.set(key, this.mesh(carShape(q.number)));
      const on = placed(q.x, q.y, 0, q.th, 0, 0), body = times(on, placed(1.9, 0, 0, 0, q.pitch || 0, q.roll || 0));
      this.one(this.cars.get(key), body, paint, q.ghost || 0, 1);
      for (const [x, front] of [[0, false], [4.02, true]]) for (const side of [-1, 1]) {
        const wheel = times(placed(x, side * 1.36, 0.55, (front ? q.steer || 0 : 0) + (side < 0 ? Math.PI : 0), 0, 0), placed(0, 0, 0, 0, (q.spin || 0) * side, 0));
        this.one(this.wheel, times(on, wheel), paint, q.ghost || 0, 1);
      }
    }

    one(mesh, model, paint, ghost, dim) {
      const gl = this.gl, at = this.thing.at;
      gl.uniformMatrix4fv(at.model, false, model); gl.uniform3fv(at.paint, paint); gl.uniform1f(at.ghost, ghost); gl.uniform1f(at.dim, dim);
      gl.bindVertexArray(mesh.vao); gl.drawElements(gl.TRIANGLES, mesh.n, gl.UNSIGNED_INT, 0);
    }

    /** Where a place of the world is in the picture (CSS pixels), or null when it is behind the camera. */
    where(p) {
      const m = this.view, w = m[3] * p[0] + m[7] * p[1] + m[11] * p[2] + m[15];
      if (w < 1) return null;
      return [(0.5 + 0.5 * (m[0] * p[0] + m[4] * p[1] + m[8] * p[2] + m[12]) / w) * this.canvas.clientWidth, (0.5 - 0.5 * (m[1] * p[0] + m[5] * p[1] + m[9] * p[2] + m[13]) / w) * this.canvas.clientHeight];
    }
  }

  /** Paints a board as the printer or a pen would: two solid lines, the dashes, the start line. k = pixels per cm. */
  function drawBoard(g, board, k, high) {
    const X = p => p[0] * k, Y = p => high - p[1] * k, INK = 0.95;
    g.fillStyle = "#f7f6f2"; g.fillRect(0, 0, g.canvas.width, g.canvas.height);
    g.strokeStyle = g.fillStyle = "#17181b"; g.lineJoin = g.lineCap = "round";
    for (const [line, sign] of [[board.left, 1], [board.right, -1]]) {                             // the measured lines are the inner edges of the ink
      g.lineWidth = INK * k; g.beginPath();
      line.forEach((p, i) => { const a = board.way[i], q = [p[0] - sign * Math.sin(a) * INK / 2, p[1] + sign * Math.cos(a) * INK / 2]; if (i) g.lineTo(X(q), Y(q)); else g.moveTo(X(q), Y(q)); });
      g.closePath(); g.stroke();
    }
    g.lineCap = "butt"; g.lineWidth = 0.9 * k;
    for (const [x, y, a, long] of board.dash) { const c = Math.cos(a) * long / 2, d = Math.sin(a) * long / 2; g.beginPath(); g.moveTo(X([x - c]), Y([0, y - d])); g.lineTo(X([x + c]), Y([0, y + d])); g.stroke(); }
    const a = board.way[0], p = board.mid[0], n = [-Math.sin(a), Math.cos(a)], t = [Math.cos(a), Math.sin(a)], cells = 12, from = -board.halfRight[0], cell = (board.halfLeft[0] + board.halfRight[0]) / cells;
    for (let i = 0; i < cells; i++) for (let j = 0; j < 2; j++) if ((i + j) % 2) {                  // chequered, a bit ahead of the car's nose
      const at = (u, v) => [p[0] + t[0] * (6.2 + u) + n[0] * v, p[1] + t[1] * (6.2 + u) + n[1] * v];
      const q = [at(j * cell, from + i * cell), at((j + 1) * cell, from + i * cell), at((j + 1) * cell, from + (i + 1) * cell), at(j * cell, from + (i + 1) * cell)];
      g.beginPath(); q.forEach((c, m) => m ? g.lineTo(X(c), Y(c)) : g.moveTo(X(c), Y(c))); g.closePath(); g.fill();
    }
  }

  all.Scene = Scene;
  all.drawBoard = drawBoard;
})(window);
