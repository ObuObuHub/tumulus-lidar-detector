/* One mound in 3D. It turns under a lamp that stays with the viewer, throws shadows, and wears the same view of the ground as
   the map: relief, satellite picture or old map. Everything is worked out here from the heights, whatever the size of their
   cells, so it is the same in a notebook, on a computer and in a saved page. */
function groundView({TEXT, fill, num, el, still, tiles, seen}) {
  const RAD = Math.PI / 180, INK = '#1f282d';

  // ── heights and what is worked out from them; rows run from north to south ──
  async function unpack(b) {
    const packed = Uint8Array.from(atob(b.data), c => c.charCodeAt(0));
    const d = new Uint16Array(await new Response(new Blob([packed]).stream().pipeThrough(new DecompressionStream('deflate'))).arrayBuffer());
    const n = Math.sqrt(d.length), z = new Float32Array(d.length), gap = new Uint8Array(d.length);
    for (let i = 0; i < n; i++) for (let j = 0, v = 0; j < n; j++) {
      const k = i * n + j;
      if (i) d[k] += d[k - n];                    // the difference from the western neighbour, stored as its change from the row above
      v = v + d[k] & 65535; z[k] = (v & 32767) * b.step; gap[k] = v >> 15;
    }
    return {n, z, gap, cell: b.cell, low: b.low, map: b.map};
  }
  // mean over the square of 2r + 1 cells; at the border, over the cells that exist
  function mean(a, n, r) {
    if (!r) return a;
    const w = n + 1, s = new Float64Array(w * w), out = new Float32Array(n * n);
    for (let i = 0; i < n; i++) for (let j = 0, row = 0; j < n; j++) { row += a[i * n + j]; s[(i + 1) * w + j + 1] = s[i * w + j + 1] + row; }
    for (let i = 0; i < n; i++) for (let j = 0; j < n; j++) {
      const t = Math.max(0, i - r), b = Math.min(n, i + r + 1), l = Math.max(0, j - r), e = Math.min(n, j + r + 1);
      out[i * n + j] = (s[b * w + e] - s[t * w + e] - s[b * w + l] + s[t * w + l]) / (b - t) / (e - l);
    }
    return out;
  }
  // share of the sky seen from each cell, in 16 directions up to 10 m away (Zakšek et al. 2011), on ground made five times steeper
  function skyView(z, n, cell) {
    const most = Math.max(8, Math.round(10 / cell)), far = [...new Set([1, 2, 3, 4, 6, 8, 11, 15, 20, 28, 40].map(r => Math.min(r, most)))], m = far.length;
    const out = new Float32Array(n * n).fill(1), di = new Int32Array(m), dj = new Int32Array(m), per = new Float32Array(m);
    for (let a = 0; a < 16; a++) {
      far.forEach((r, k) => { di[k] = Math.round(r * Math.sin(a * Math.PI / 8)); dj[k] = Math.round(r * Math.cos(a * Math.PI / 8)); per[k] = 5 / cell / Math.hypot(di[k], dj[k]); });
      for (let i = 0; i < n; i++) for (let j = 0; j < n; j++) {
        const h = z[i * n + j];
        let t = 0;
        for (let k = 0; k < m; k++) {
          const y = i + di[k], x = j + dj[k];
          if (y < 0 || x < 0 || y >= n || x >= n) break;
          const v = (z[y * n + x] - h) * per[k];
          if (v > t) t = v;
        }
        out[i * n + j] -= t / Math.sqrt(1 + t * t) / 16;
      }
    }
    return out;
  }
  function read({n, z, gap, cell, low, map}, tall) {
    const half = n * cell / 2, east = j => (j + .5) * cell - half, north = i => half - (i + .5) * cell;
    z = mean(z, n, Math.round(.7 / cell));        // the measuring noise of single cells
    // the ground around: the plane through the ring 45-70 m away
    const plane = [0, 0, 0], up = new Float32Array(n * n);
    let xx = 0, m = 0;
    for (let i = 0; i < n; i++) for (let j = 0; j < n; j++) {
      const x = east(j), y = north(i), r = x * x + y * y, v = z[i * n + j];
      if (r >= 2025 && r <= 4900) { plane[0] += x * v; plane[1] += y * v; plane[2] += v; xx += x * x; m++; }
    }
    plane[0] /= xx; plane[1] /= xx; plane[2] /= m;
    for (let i = 0; i < n; i++) for (let j = 0; j < n; j++) up[i * n + j] = z[i * n + j] - plane[2] - plane[0] * east(j) - plane[1] * north(i);
    // the lower the mound, the softer the furrows on it, which would otherwise hide its form
    const twice = (a, m) => { const r = Math.max(1, Math.round(m / cell)); return mean(mean(a, n, r), n, r); }, keep = Math.min(1, Math.max(.25, tall / 1.2)), wide = keep < 1 && twice(up, 2);
    const form = wide ? up.map((v, k) => wide[k] + keep * (v - wide[k])) : up, calm = twice(form, 1), sorted = Float32Array.from(calm).sort(), part = q => sorted[Math.round(q * (sorted.length - 1))];
    return {n, gap, cell, half, plane, up, form, calm, low, map, soft: keep < 1, bottom: form.reduce((a, b) => Math.min(a, b)), top: part(1), common: [part(.02), part(.98)], sky: skyView(form, n, cell)};
  }

  // ── drawing ──
  const canvas = el('canvas', {tabindex: 0, role: 'img', 'aria-label': TEXT.turn}), gl = canvas.getContext('webgl2');
  if (!gl) throw new Error('no WebGL 2 here');
  const program = gl.createProgram(), exact = 'precision highp float; precision highp int; precision highp sampler2D;';
  [[gl.VERTEX_SHADER, `#version 300 es
    ${exact}
    uniform sampler2D ground; uniform int n, part; uniform float cell, times, low, deep; uniform vec2 slope; uniform mat4 see;
    out vec2 at;
    void main() {                                             // part 0: the ground, strip by strip; part 1: the four sides of the block
      int along = gl_VertexID >> 1, foot = gl_VertexID & 1, last = n - 1;
      ivec2 k = part == 0 ? ivec2(along, gl_InstanceID + foot) : gl_InstanceID == 0 ? ivec2(along, 0) : gl_InstanceID == 1 ? ivec2(along, last) : gl_InstanceID == 2 ? ivec2(0, along) : ivec2(last, along);
      at = vec2(k.x, last - k.y) * cell - .5 * float(last) * cell;
      gl_Position = see * vec4(at, part == 1 && foot == 1 ? low : max(texelFetch(ground, k, 0).r, deep) * times + dot(slope, at), 1.);
    }`], [gl.FRAGMENT_SHADER, `#version 300 es
    ${exact}
    in vec2 at;
    uniform sampler2D lie, rise, drape; uniform int part; uniform float dressed, times, every, from, size, top, cell;
    uniform vec2 right, slope; uniform vec3 lamp;
    out vec4 ink;
    vec2 sheet(vec2 at) { return vec2(at.x, -at.y) / size + .5; }
    float sun() {                                             // 1 where the lamp is seen, 0 in full shadow; the ray climbs until nothing is higher
      float side = length(lamp.xy), up = max(lamp.z / max(side, .001) - dot(slope, lamp.xy) / max(side, .001), .05) / times, here = textureLod(rise, sheet(at), 0.).r, far = min((top - here) / up, size), clear = 1.;
      if (far < cell) return 1.;
      vec2 way = lamp.xy / side; float coarse = log2(max(1., far / 40. / cell));
      for (int i = 1; i <= 40; i++) {
        float t = far * float(i) / 40.; vec2 q = at + way * t;
        if (max(abs(q.x), abs(q.y)) > .5 * size) break;
        clear = min(clear, 1. + (here + up * t - textureLod(rise, sheet(q), coarse).r) / (.3 * up * t + .03));
      }
      return smoothstep(0., 1., clear);
    }
    void main() {
      if (part == 1) { ink = vec4(vec3(.66, .675, .665) * (.86 + .14 * abs(dot(abs(at.x) > abs(at.y) ? vec2(1., 0.) : vec2(0., 1.), right))), 1.); return; }
      vec4 l = texture(lie, sheet(at)), r = texture(rise, sheet(at));
      float lit = max(dot(normalize(vec3(-l.xy * times - slope, 1.)), lamp), 0.) / lamp.z, light = .36 * mix(.35, 1., l.z) + .64 * min(lit, 1.75) * sun();
      // what rises above the ground around takes the colour of the mounds, as on the map
      vec3 c = dressed > .5 ? texture(drape, sheet(at)).rgb * mix(1., light, .55) : mix(vec3(.82, .82, .805), vec3(.85, .40, .27), .8 * smoothstep(.15, .8, r.y)) * light;
      c = mix(c, vec3(.55), .8 * l.w);                        // nothing was measured here
      float v = (r.x + dot(slope, at) + from) / every, w = fwidth(v), fifth = step(mod(floor(v + .5), 5.), .5);      // contours, every fifth heavier
      c = mix(c, vec3(.12, .15, .17), (1. - smoothstep(.0, 1., abs(fract(v - .5) - .5) / w - .3 - .3 * fifth)) * mix(.3, .5, dressed) * (1. - smoothstep(.25, .5, w)));
      float s = dot(at, vec2(right.y, -right.x));             // where the profile runs
      c = mix(c, vec3(.12, .15, .17), (1. - smoothstep(.3, 1.3, abs(s) / fwidth(s))) * .55);
      ink = vec4(c, 1.);
    }`]].forEach(([kind, text]) => { const s = gl.createShader(kind); gl.shaderSource(s, text); gl.compileShader(s); gl.attachShader(program, s); if (!gl.getShaderParameter(s, gl.COMPILE_STATUS) && !gl.isContextLost()) throw new Error(gl.getShaderInfoLog(s)); });
  gl.linkProgram(program);
  if (!gl.getProgramParameter(program, gl.LINK_STATUS) && !gl.isContextLost()) throw new Error(gl.getProgramInfoLog(program));
  gl.useProgram(program); gl.enable(gl.DEPTH_TEST);
  const spot = new Proxy({}, {get: (kept, k) => k in kept ? kept[k] : kept[k] = gl.getUniformLocation(program, k)});
  const [heights, lie, risen, drape] = ['ground', 'lie', 'rise', 'drape'].map((k, i) => { gl.uniform1i(spot[k], i); return gl.createTexture(); });
  const finer = gl.getExtension('EXT_texture_filter_anisotropic');
  function bind(i, texture, min, mag) {
    gl.activeTexture(gl.TEXTURE0 + i); gl.bindTexture(gl.TEXTURE_2D, texture);
    [[gl.TEXTURE_MIN_FILTER, min], [gl.TEXTURE_MAG_FILTER, mag], [gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE], [gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE]].forEach(([k, v]) => gl.texParameteri(gl.TEXTURE_2D, k, v));
    if (finer && min !== gl.NEAREST) gl.texParameterf(gl.TEXTURE_2D, finer.TEXTURE_MAX_ANISOTROPY_EXT, 8);
  }
  // up to four numbers per cell, with ever coarser copies, so that furrows fade into their mean instead of flickering when seen small
  function layers(i, texture, n, parts) {
    bind(i, texture, gl.LINEAR_MIPMAP_LINEAR, gl.LINEAR);
    let a = new Float32Array(n * n * 4), level = 0;
    parts.forEach((v, c) => { for (let k = 0; k < n * n; k++) a[k * 4 + c] = v[k]; });
    for (;; level++) {
      gl.texImage2D(gl.TEXTURE_2D, level, gl.RGBA16F, n, n, 0, gl.RGBA, gl.FLOAT, a);
      if (n === 1) break;
      const m = n >> 1, b = new Float32Array(m * m * 4);
      for (let y = 0; y < m; y++) for (let x = 0; x < m; x++) for (let c = 0; c < 4; c++) { const k = (y * 2 * n + x * 2) * 4 + c; b[(y * m + x) * 4 + c] = (a[k] + a[k + 4] + a[k + n * 4] + a[k + n * 4 + 4]) / 4; }
      a = b; n = m;
    }
  }

  // ── the satellite picture or the old map, laid along the grid of the ground ──
  const sheet = document.createElement('canvas'), pen = sheet.getContext('2d');
  sheet.width = sheet.height = 1024;
  let laid = null;
  function lay({address, deepest}) {
    const [X, Y, Xe, Ye, Xn, Yn] = g.map, turn = Xe * Yn - Xn * Ye, WORLD = 20037508.342789244;
    const mine = laid = {}, finest = 2 * g.half * Math.hypot(Xe, Ye) / 1024, z = Math.min(deepest, Math.ceil(Math.log2(2 * WORLD / 256 / finest))), m = 2 * WORLD / 256 / 2 ** z;
    pen.setTransform(1, 0, 0, 1, 0, 0); pen.fillStyle = '#d9dbd9'; pen.fillRect(0, 0, 1024, 1024); put();
    const s = 512 / g.half, wide = g.half * 1.03 * (Math.abs(Xe) + Math.abs(Xn)), first = v => Math.floor(v / m / 256);
    let left = 0, came = 0;
    for (let x = first(X - wide + WORLD); x <= first(X + wide + WORLD); x++) for (let y = first(WORLD - Y - wide); y <= first(WORLD - Y + wide); y++) {
      const picture = new Image(), u = x * 256 * m - WORLD - X, v = WORLD - y * 256 * m - Y;
      left++;
      const done = ok => {
        if (mine !== laid) return;
        if (ok) {
          came++;                                             // from the map's square to metres east and north of the place, then to the sheet
          pen.setTransform(s * m * Yn / turn, s * m * Ye / turn, s * m * Xn / turn, s * m * Xe / turn, 512 + s * (u * Yn - v * Xn) / turn, 512 - s * (v * Xe - u * Ye) / turn);
          pen.drawImage(picture, 0, 0, 256.6, 256.6);
        }
        if (!--left && !came) set.note.textContent = TEXT.noMap;
        if (!left || came % 4 === 1) put();
      };
      picture.crossOrigin = 'anonymous'; picture.onload = () => done(true); picture.onerror = () => done(false);
      picture.src = address(z, x, y);
    }
  }
  function put() {
    bind(3, drape, gl.LINEAR_MIPMAP_LINEAR, gl.LINEAR);
    gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA, gl.RGBA, gl.UNSIGNED_BYTE, sheet); gl.generateMipmap(gl.TEXTURE_2D); draw();
  }

  // ── what stands around the picture; opened large, it can also be made steeper and kept ──
  const icon = d => `<svg width="22" height="22" fill="none" stroke="currentColor" stroke-width="2" aria-hidden="true"><path d="${d}"/></svg>`;
  const tool = (name, act) => el('button', {type: 'button', class: name, on: {click: act}}), named = (b, text, d) => { b.title = text; b.setAttribute('aria-label', text); b.innerHTML = icon(d); };
  const set = {
    north: el('b', {}, 'N'), side: el('b', {class: 'side'}), note: el('small', {class: 'note'}), credit: el('small', {class: 'credit'}), times: el('span'), slide: el('input', {type: 'range', min: 1, max: 20, on: {input: () => said()}}),
    keep: tool('keep', () => picture()), larger: tool('larger', () => flip()), profile: el('div', {class: 'profile'})
  };
  named(set.keep, TEXT.picture, 'M11 3v11M6 9l5 5 5-5M4 19h14');
  const scene = el('div', {class: 'scene'}, canvas, set.north, set.side, set.note, set.credit, el('label', {class: 'times'}, set.times, set.slide), el('div', {class: 'tools'}, set.keep, set.larger));
  const LIGHT = [-.612, .612];                                // from the upper left, about 30 degrees above the horizon
  let g = null, place = null, home = null, turn = 0, tilt = 90, zoom = 1, aim = [0, 0], view = 'relief', corners = [], lines = 1, frame = null, met = false;
  function said() { set.times.textContent = fill(TEXT.times, {x: set.slide.value}); draw(); }
  function wear(name) {
    view = name; set.note.textContent = ''; set.credit.textContent = tiles[view].credit;
    if (!g) return;
    if (tiles[view].address) lay(tiles[view]); else { laid = null; draw(); }
  }

  // ── the camera ──
  // Heights are exaggerated above and below the slope of the ground around, which itself stays as it is: so a mound on a hillside
  // reads like one on a plain. A deep pit is cut off, or the block around it would be as tall as it is wide.
  const deep = x => Math.max(g.bottom, -.25 * g.half / x), tilted = (a, b) => g.plane[0] * a + g.plane[1] * b;
  const level = (a, b, x) => Math.max(height(a, b, g.form), deep(x)) * x + tilted(a, b), floor = x => deep(x) * x - g.half * (Math.abs(g.plane[0]) + Math.abs(g.plane[1]) + .11);
  function look(w, h) {
    const f = 1 / Math.tan(14 * RAD), x = +set.slide.value;
    const [ct, st, cp, sp] = [Math.cos(turn * RAD), Math.sin(turn * RAD), Math.sin(tilt * RAD), Math.cos(tilt * RAD)];
    const X = [ct, -st, 0, 0], Y = [cp * st, cp * ct, sp, 0], Z = [-sp * st, -sp * ct, cp, 0];
    const on = (R, c) => R[0] * c[0] + R[1] * c[1] + R[2] * c[2] + R[3];
    // stand back until the whole block fits whichever way it is turned, and keep it in the middle
    const outer = corners.map(([a, b, foot]) => [a, b, foot ? floor(x) : level(a, b, x)]);
    let away = 5 * g.half, middle = 0;
    for (let i = 0; i < 6; i++) {
      const at = outer.map(c => { const d = away - on(Z, c); return [Math.abs(on(X, c)) * f * h / w / d, on(Y, c) * f / d]; });
      const top = Math.max(...at.map(s => s[1])), foot = Math.min(...at.map(s => s[1]));
      middle = (top + foot) / 2; away *= Math.max(...at.map(s => s[0]), (top - foot) / 2) / .93;
    }
    const near = Math.min(1, Math.max(0, zoom - 1));           // coming closer, the middle of the picture moves to the place itself
    away /= zoom; middle *= (1 - near) / zoom;
    X[3] -= X[0] * aim[0] + X[1] * aim[1]; Y[3] -= Y[0] * aim[0] + Y[1] * aim[1]; Z[3] -= Z[0] * aim[0] + Z[1] * aim[1] + away;
    const front = away * .1, back = away * 6;
    return {w, h, x, ct, st, right: [ct, -st], per: away / f / h * 2,
      see: [0, 1, 2, 3].flatMap(j => [f * h / w * X[j], f * Y[j] + middle * Z[j], (back + front) / (front - back) * Z[j] + (j === 3 ? 2 * back * front / (front - back) : 0), -Z[j]])};
  }
  function spotOn(v, east, north, high) {
    const p = [0, 1, 3].map(k => v.see[k] * east + v.see[k + 4] * north + v.see[k + 8] * high + v.see[k + 12]);
    return [(p[0] / p[2] + 1) * v.w / 2, (1 - p[1] / p[2]) * v.h / 2];
  }
  const lampOver = v => [LIGHT[0] * v.ct + LIGHT[1] * v.st, -LIGHT[0] * v.st + LIGHT[1] * v.ct, Math.sqrt(1 - LIGHT[0] ** 2 - LIGHT[1] ** 2)];      // turning the ground moves its shadows, which brings out faint forms
  function render(v, width, height) {
    if (canvas.width !== width || canvas.height !== height) { canvas.width = width; canvas.height = height; }
    gl.viewport(0, 0, width, height); gl.clearColor(0, 0, 0, 0); gl.clear(gl.COLOR_BUFFER_BIT | gl.DEPTH_BUFFER_BIT);
    gl.uniformMatrix4fv(spot.see, false, v.see); gl.uniform1i(spot.n, g.n); gl.uniform2fv(spot.right, v.right); gl.uniform2f(spot.slope, g.plane[0], g.plane[1]); gl.uniform3fv(spot.lamp, lampOver(v));
    Object.entries({dressed: +!!tiles[view].address, cell: g.cell, times: v.x, low: floor(v.x), deep: deep(v.x), every: lines, top: g.top, size: 2 * g.half, from: (g.low + g.plane[2]) % (5 * lines)}).forEach(([k, x]) => gl.uniform1f(spot[k], x));
    gl.uniform1i(spot.part, 0); gl.drawArraysInstanced(gl.TRIANGLE_STRIP, 0, 2 * g.n, g.n - 1);
    gl.uniform1i(spot.part, 1); gl.drawArraysInstanced(gl.TRIANGLE_STRIP, 0, 2 * g.n, 4);
  }
  // the names around the block: north, and the length of the side nearest to the viewer
  function names(v) {
    const h = g.half, sides = [[0, -h], [h, 0], [0, h], [-h, 0]].map(([e, n]) => spotOn(v, e * 1.07, n * 1.07, floor(v.x)));
    return {north: spotOn(v, 0, h * 1.1, level(0, h, v.x)), side: sides.reduce((a, b) => b[1] > a[1] + .5 ? b : a)};
  }
  let waiting = 0, rest = 0, last = 0, slow = 0, ease = 1;
  function draw() { clearTimeout(rest); waiting = waiting || requestAnimationFrame(t => paint(t, false)); }
  function paint(now, resting) {
    waiting = 0;
    const w = canvas.clientWidth, h = canvas.clientHeight;
    if (!w || !h || !g) return;
    // moving, a slow device draws fewer points; standing still, every device draws all that its screen can show
    const most = Math.min(Math.max(devicePixelRatio || 1, 2), 3, Math.sqrt(9e6 / w / h));      // at least two points a pixel: thin lines stay thin on an ordinary screen
    if (!resting) { const took = now - last; last = now; if (took > 40 && took < 400) { if (++slow > 3) { slow = 0; ease = Math.max(.35, ease * .75); } } else slow = 0; }
    const sharp = resting ? most : most * ease, v = frame = look(w, h);
    render(v, Math.round(w * sharp), Math.round(h * sharp));
    if (sharp < most) rest = setTimeout(() => requestAnimationFrame(t => { if (!waiting) paint(t, true); }), 160);
    const put = (e, [x, y]) => { e.style.left = x + 'px'; e.style.top = y + 'px'; }, at = names(v);
    put(set.north, at.north); put(set.side, at.side); set.side.hidden = zoom > 1.02;
    section(v);
  }
  // height above the ground around, at a point, in m
  function height(x, y, a) {
    const n = g.n, c = Math.max(0, Math.min(n - 1.001, (x + g.half) / g.cell - .5)), r = Math.max(0, Math.min(n - 1.001, (g.half - y) / g.cell - .5)), j = c | 0, i = r | 0, k = i * n + j, u = c - j, v = r - i;
    return (a[k] * (1 - u) + a[k + 1] * u) * (1 - v) + (a[k + n] * (1 - u) + a[k + n + 1] * u) * v;
  }

  // ── the profile along the line that runs left to right through the place, as it is seen now ──
  const W = 340, LEFT = 34, N = 240, STEEP = 8;               // always eight times, so that two places can be compared
  let chart = null;
  function scale() {                                          // the same for every direction, so the profile does not jump while the ground turns
    const px = (W - LEFT) / 2 / g.half, tall = px * STEEP;
    let top = 1, low = -.2;
    for (let i = 0; i < g.n; i++) for (let j = 0; j < g.n; j++) if (Math.hypot(i + .5 - g.n / 2, j + .5 - g.n / 2) * g.cell < g.half) { const v = g.up[i * g.n + j]; if (v > top) top = v; if (v < low) low = v; }
    const every = [1, 2, 5, 10].find(s => s * tall >= 13) || 20, y = v => 8 + (top - v) * tall, H = y(low) + 28;
    let grid = '';
    for (let v = Math.ceil(low / every - 1e-6) * every; v <= top + 1e-6; v += every) grid += `<path d="M${LEFT} ${y(v).toFixed(1)}H${W}" fill="none" stroke="#d3d8d8"/><text x="${LEFT - 5}" y="${(y(v) + 4).toFixed(1)}" text-anchor="end">${v || 0} m</text>`;
    chart = {px, y, H};
    set.profile.innerHTML = `<svg viewBox="0 0 ${W} ${H.toFixed(1)}">${grid}<path fill="#cfd2cf"/><path fill="#cf6a4e"/><path fill="none" stroke="${INK}" stroke-width="1.5"/><g></g></svg>`;
  }
  const winds = a => TEXT.winds.split(' ')[Math.round(((a % 360) + 360) % 360 / 22.5) % 16];
  function section(v) {
    const r = g.half * .995, [earth, raised, top, names] = [...set.profile.firstChild.children].slice(-4), {px, y, H} = chart, line = [];
    for (let i = 0; i <= N; i++) { const t = (i / N * 2 - 1) * r; line.push(height(t * v.right[0], t * v.right[1], g.up)); }
    const draw = f => line.map((h, i) => (i ? 'L' : 'M') + (LEFT + (W - LEFT) * i / N).toFixed(1) + ' ' + y(f(h)).toFixed(1)).join(''), path = draw(h => h);
    top.setAttribute('d', path); earth.setAttribute('d', path + `V${(H - 20).toFixed(1)}H${LEFT}Z`); raised.setAttribute('d', draw(h => Math.max(h, 0)) + `V${y(0).toFixed(1)}H${LEFT}Z`);
    const angle = Math.atan2(v.right[0], v.right[1]) / RAD, m = LEFT + (W - LEFT) / 2, b = 25 * px;
    names.innerHTML = `<text x="${LEFT}" y="${H - 5}">${winds(angle + 180)}</text><text x="${W}" y="${H - 5}" text-anchor="end">${winds(angle)}</text><path d="M${m - b} ${H - 17}v4h${2 * b}v-4" fill="none" stroke="#56626a"/><text x="${m}" y="${H - 1}" text-anchor="middle">50 m</text>`;
  }

  // ── a picture to keep: the ground as it is seen now, its profile and what they show ──
  function picture() {
    const w = 1200, h = 760, k = 2, s = 3.2, foot = Math.round(chart.H * s), words = seen.caption(place), page = el('canvas', {width: w * k, height: (h + foot + 40 + 26 * (words.length + 2)) * k}), x = page.getContext('2d');
    const v = look(w, h), lamp = lampOver(v), font = getComputedStyle(scene).fontFamily, at = names(v);
    render(v, w * k, h * k);
    x.fillStyle = '#fff'; x.fillRect(0, 0, page.width, page.height); x.drawImage(canvas, 0, 0); draw();
    x.scale(k, k); x.fillStyle = INK; x.textAlign = 'center'; x.font = '600 24px ' + font;
    x.fillText('N', at.north[0], at.north[1] + 8); if (zoom < 1.02) x.fillText(set.side.textContent, at.side[0], at.side[1] + 8);
    x.save(); x.translate((w - W * s) / 2 - 20, h + 10); x.scale(s, s);
    for (const e of set.profile.querySelectorAll('path, text')) {
      const style = getComputedStyle(e), of = n => e.getAttribute(n);
      if (e.tagName === 'text') { x.fillStyle = style.fill; x.font = '11px ' + font; x.textAlign = {end: 'right', middle: 'center'}[of('text-anchor')] || 'left'; x.fillText(e.textContent, of('x'), of('y')); continue; }
      const d = new Path2D(of('d') || '');
      if (style.fill !== 'none') { x.fillStyle = style.fill; x.fill(d); }
      if (style.stroke !== 'none') { x.strokeStyle = style.stroke; x.lineWidth = parseFloat(style.strokeWidth); x.stroke(d); }
    }
    x.restore(); x.textAlign = 'left'; x.font = '19px ' + font; x.fillStyle = INK;
    [...words, [fill(TEXT.times, {x: v.x}), fill(TEXT.step, {d: num(lines, 1)}), g.soft && TEXT.soft, fill(TEXT.profile, {x: STEEP}), fill(TEXT.lit, {d: winds(Math.atan2(lamp[0], lamp[1]) / RAD)})].filter(Boolean).join(' · '),
      [...new Set([tiles.relief.credit, tiles[view].credit])].join(' · ')].forEach((t, i) => x.fillText(t, 40, h + foot + 50 + 26 * i, w - 80));
    page.toBlob(b => seen.keep(b, place), 'image/png');
  }

  // ── turning, coming closer ──
  const held = new Map(), spread = () => { const [a, b] = [...held.values()]; return [Math.hypot(a.x - b.x, a.y - b.y), (a.x + b.x) / 2, (a.y + b.y) / 2]; };
  const move = (a, b) => { turn += a; tilt = Math.max(5, Math.min(90, tilt + b)); draw(); }, closer = k => { zoom = Math.max(.7, Math.min(12, zoom * k)); if (zoom <= 1) aim = [0, 0]; draw(); };
  function slip(dx, dy) {                                     // moves the ground under the viewer
    if (!frame || zoom <= 1) return;
    const m = frame.per, c = Math.max(.3, Math.sin(tilt * RAD)), lim = v => Math.max(-g.half, Math.min(g.half, v));
    aim = [lim(aim[0] - m * (dx * frame.ct - dy / c * frame.st)), lim(aim[1] - m * (-dx * frame.st - dy / c * frame.ct))]; draw();
  }
  canvas.addEventListener('pointerdown', e => { if (e.isPrimary) held.clear(); canvas.setPointerCapture(e.pointerId); held.set(e.pointerId, {x: e.clientX, y: e.clientY, pan: e.button > 0 || e.shiftKey}); });
  canvas.addEventListener('contextmenu', e => e.preventDefault());
  canvas.addEventListener('pointermove', e => {
    const old = held.get(e.pointerId);
    if (!old) return;
    const before = held.size === 2 && spread();
    held.set(e.pointerId, {x: e.clientX, y: e.clientY, pan: old.pan});
    if (before) { const now = spread(); closer(now[0] / before[0]); slip(now[1] - before[1], now[2] - before[2]); }
    else if (held.size === 1) old.pan ? slip(e.clientX - old.x, e.clientY - old.y) : move((e.clientX - old.x) * .4, (e.clientY - old.y) * .3);
  });
  ['pointerup', 'pointercancel'].forEach(k => canvas.addEventListener(k, e => held.delete(e.pointerId)));
  canvas.addEventListener('wheel', e => { if (e.ctrlKey || big) { e.preventDefault(); closer(Math.exp(-e.deltaY * (e.ctrlKey ? .01 : .0015))); } }, {passive: false});
  canvas.addEventListener('dblclick', () => { zoom = 1; aim = [0, 0]; rise(); });
  canvas.addEventListener('keydown', e => { const k = {ArrowLeft: [-6, 0], ArrowRight: [6, 0], ArrowUp: [0, 4], ArrowDown: [0, -4]}[e.key]; if (k) { e.preventDefault(); move(...k); } else if (e.key === '+' || e.key === '-') closer(e.key === '+' ? 1.2 : 1 / 1.2); });
  function rise() {
    const t0 = performance.now(), of = place;
    (function step(now) {
      if (of !== place || held.size) return;
      const t = still() ? 1 : Math.min(1, Math.max(0, (now - t0) / 1100)), k = t * t * (3 - 2 * t);
      turn = -28 * k; tilt = 90 - 52 * k; draw();
      if (t < 1) requestAnimationFrame(step);
    })(t0);
  }

  // ── large: in the place of the map ──
  let big = false;
  function settle() {
    named(set.larger, big ? TEXT.smaller : TEXT.larger, big ? 'M5 5l12 12M17 5L5 17' : 'M13 4h5v5M9 18H4v-5M18 4l-6 6M4 18l6-6');
    home.more.replaceChildren(set.profile);
    (big ? seen.stand : home.view).append(scene); seen.large(big); draw();
  }
  function flip() { big = !big; if (!big) { zoom = 1; aim = [0, 0]; } settle(); set.larger.focus({preventScroll: true}); }
  window.addEventListener('keydown', e => { if (e.key === 'Escape' && big) { e.stopImmediatePropagation(); flip(); } }, true);      // before the notebook takes the key
  if (window.ResizeObserver) new ResizeObserver(draw).observe(canvas);
  function leave() { scene.remove(); set.profile.remove(); place = null; big = false; seen.large(false); }
  canvas.addEventListener('webglcontextlost', () => { leave(); seen.gone(home); });      // a phone may take the graphics back: the flat picture returns

  function load(p, ground) {
    g = read(ground, p.height); zoom = 1; aim = [0, 0];
    const {n, half, form: z, cell} = g, slopes = [new Float32Array(n * n), new Float32Array(n * n)], v = (i, j) => z[Math.max(0, Math.min(n - 1, i)) * n + Math.max(0, Math.min(n - 1, j))];
    for (let i = 0; i < n; i++) for (let j = 0; j < n; j++) { slopes[0][i * n + j] = (v(i, j + 1) - v(i, j - 1)) / 2 / cell; slopes[1][i * n + j] = (v(i - 1, j) - v(i + 1, j)) / 2 / cell; }
    bind(0, heights, gl.NEAREST, gl.NEAREST); gl.texImage2D(gl.TEXTURE_2D, 0, gl.R32F, n, n, 0, gl.RED, gl.FLOAT, z);
    layers(1, lie, n, [...slopes, g.sky, g.gap]); layers(2, risen, n, [g.calm, g.up]);
    corners = [[-1, 1], [1, 1], [-1, -1], [1, -1]].flatMap(([a, b]) => [[a * half, b * half, false], [a * half, b * half, true]]);
    corners.push([0, 0, false], [0, half * 1.12, false], ...[[0, -1.1], [1.1, 0], [0, 1.1], [-1.1, 0]].map(([a, b]) => [a * half, b * half, true]));
    const range = g.common[1] - g.common[0] + 2 * half * (Math.abs(g.plane[0]) + Math.abs(g.plane[1]));
    lines = [.1, .2, .5, 1, 2, 5].find(d => range / d <= 14 && p.height / d <= 6.6) || 10;
    set.side.textContent = num(2 * half, 0) + ' m';
    set.slide.value = Math.round(Math.max(4, Math.min(15, 11 / Math.max(p.height, .1), 25 / Math.max(g.common[1], .1))));      // a low mound is raised more, so that its form can be read
    scale(); wear(view);
  }
  return {
    leave, wear,
    async show(p, block, view, more) {
      const ground = await unpack(block), again = place && place.e === p.e && place.n === p.n;
      if (!view.isConnected) return;
      home = {view, more}; place = p;
      if (!again) load(p, ground);
      settle(); said();
      if (!met) { met = true; rise(); }                       // the first place stands up from the map; the next ones keep the side they are looked at from
    }
  };
}
