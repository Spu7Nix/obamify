/* obamify core, ported from the Rust/WGSL original:
 *
 *   src/app/calculate/mod.rs   -> assignment (genetic hill climbing)
 *   src/app/morph_sim.rs       -> cell physics
 *   src/shaders/shade.wgsl     -> nearest-seed (Voronoi) colouring
 *
 * Plain browser script: exposes window.ObamifyCore.
 */
(function (global) {
  'use strict';

  // ------------------------------------------------------------------ rng
  function makeRng(seed) {
    let a = seed >>> 0;
    return function () {
      a |= 0; a = (a + 0x6D2B79F5) | 0;
      let t = Math.imul(a ^ (a >>> 15), 1 | a);
      t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
      return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
    };
  }

  // -------------------------------------------------------- assignment job
  const COLOR_WEIGHT = 255;

  function heuristic(ax, ay, bx, by, ar, ag, ab, br, bg, bb, prox) {
    const dx = ax - bx, dy = ay - by;
    const spatial = dx * dx + dy * dy;
    const color = (ar - br) * (ar - br) + (ag - bg) * (ag - bg) + (ab - bb) * (ab - bb);
    const sw = spatial * prox;
    return color * COLOR_WEIGHT + sw * sw;
  }

  /**
   * Chunked genetic assignment (so the UI can keep breathing).
   *
   *   job = new AssignmentJob(srcRGB, tgtRGB, N, {proximity, swapsPerPixel, seed})
   *   while (!job.done) job.step(2)
   *   job.assignments  // Uint32Array, target index -> source index
   */
  class AssignmentJob {
    constructor(src, tgt, N, opts) {
      opts = opts || {};
      this.N = N;
      this.n = N * N;
      this.src = src;
      this.tgt = tgt;
      this.prox = opts.proximity != null ? opts.proximity : 13;
      this.swapsPerPixel = opts.swapsPerPixel != null ? opts.swapsPerPixel : 16;
      this.decay = opts.decay != null ? opts.decay : 0.99;
      this.maxGens = opts.maxGens || 400;
      this.rng = makeRng(opts.seed != null ? opts.seed : 12345);

      const n = this.n;
      this.px = new Uint16Array(n);
      this.py = new Uint16Array(n);
      this.pr = new Uint8Array(n);
      this.pg = new Uint8Array(n);
      this.pb = new Uint8Array(n);
      this.ph = new Float64Array(n);
      for (let i = 0; i < n; i++) {
        const x = i % N, y = (i / N) | 0;
        this.px[i] = x; this.py[i] = y;
        const o = i * 3;
        const r = src[o], g = src[o + 1], b = src[o + 2];
        this.pr[i] = r; this.pg[i] = g; this.pb[i] = b;
        const dr = r - tgt[o], dg = g - tgt[o + 1], db = b - tgt[o + 2];
        this.ph[i] = (dr * dr + dg * dg + db * db) * COLOR_WEIGHT;
      }
      this.maxDist = N;
      this.gens = 0;
      this.done = false;
      this.swapsMade = 0;
      this.assignments = null;
    }

    step(generations) {
      const n = this.n, N = this.N;
      const px = this.px, py = this.py, pr = this.pr, pg = this.pg, pb = this.pb, ph = this.ph;
      const tgt = this.tgt, rng = this.rng, prox = this.prox;
      const attempts = this.swapsPerPixel * n;

      for (let g = 0; g < generations && !this.done; g++) {
        let swapsMade = 0;
        const maxDist = this.maxDist;
        for (let s = 0; s < attempts; s++) {
          const a = (rng() * n) | 0;
          const ax = a % N;
          const ay = (a / N) | 0;

          let bx = ax + ((rng() * (2 * maxDist + 1)) | 0) - maxDist;
          let by = ay + ((rng() * (2 * maxDist + 1)) | 0) - maxDist;
          bx = bx < 0 ? 0 : bx >= N ? N - 1 : bx;
          by = by < 0 ? 0 : by >= N ? N - 1 : by;
          const b = by * N + bx;
          if (a === b) continue;

          const to = a * 3, bo = b * 3;
          const hAonB = heuristic(px[a], py[a], bx, by, pr[a], pg[a], pb[a],
            tgt[bo], tgt[bo + 1], tgt[bo + 2], prox);
          const hBonA = heuristic(px[b], py[b], ax, ay, pr[b], pg[b], pb[b],
            tgt[to], tgt[to + 1], tgt[to + 2], prox);

          if ((ph[a] - hBonA) + (ph[b] - hAonB) > 0) {
            let t = px[a]; px[a] = px[b]; px[b] = t;
            t = py[a]; py[a] = py[b]; py[b] = t;
            t = pr[a]; pr[a] = pr[b]; pr[b] = t;
            t = pg[a]; pg[a] = pg[b]; pg[b] = t;
            t = pb[a]; pb[a] = pb[b]; pb[b] = t;
            ph[a] = hBonA;
            ph[b] = hAonB;
            swapsMade++;
          }
        }
        this.swapsMade = swapsMade;
        this.gens++;
        if (this.maxDist < 4 && swapsMade < 10) this.done = true;
        else if (this.gens >= this.maxGens) this.done = true;
        else this.maxDist = Math.max(2, Math.floor(this.maxDist * this.decay));
      }

      if (this.done && !this.assignments) {
        const assignments = new Uint32Array(n);
        for (let i = 0; i < n; i++) assignments[i] = py[i] * N + px[i];
        this.assignments = assignments;
      }
      return this.done;
    }

    get progress() {
      return 1 - (this.maxDist - 2) / Math.max(1, this.N - 2);
    }
  }

  // ------------------------------------------------------------- physics
  const PERSONAL_SPACE = 0.95;
  const MAX_VELOCITY = 6.0;
  const ALIGNMENT_FACTOR = 0.8;
  const DST_FORCE = 0.13;

  function factorCurve(x) { return Math.min(x * x * x, 1000.0); }

  class Sim {
    constructor(N, canvas) {
      this.N = N;
      this.n = N * N;
      this.canvas = canvas;
      this.pixelSize = canvas / N;
      const n = this.n;
      this.sx = new Float32Array(n); this.sy = new Float32Array(n);
      this.tx = new Float32Array(n); this.ty = new Float32Array(n);
      this.x = new Float32Array(n); this.y = new Float32Array(n);
      this.vx = new Float32Array(n); this.vy = new Float32Array(n);
      this.ax = new Float32Array(n); this.ay = new Float32Array(n);
      this.age = new Uint32Array(n);
      this.cell = new Int32Array(n);
      this.starts = new Int32Array(n + 1);
      this.items = new Int32Array(n);
      this.counts = new Int32Array(n);
    }

    setAssignments(assignments) {
      const N = this.N, ps = this.pixelSize;
      for (let t = 0; t < this.n; t++) {
        const s = assignments[t];
        this.sx[s] = ((s % N) + 0.5) * ps;
        this.sy[s] = (((s / N) | 0) + 0.5) * ps;
        this.tx[s] = ((t % N) + 0.5) * ps;
        this.ty[s] = (((t / N) | 0) + 0.5) * ps;
      }
    }

    reset(progress) {
      // progress 0 -> source, 1 -> target
      const n = this.n, p = progress || 0;
      for (let i = 0; i < n; i++) {
        this.x[i] = this.sx[i] + (this.tx[i] - this.sx[i]) * p;
        this.y[i] = this.sy[i] + (this.ty[i] - this.sy[i]) * p;
        this.vx[i] = 0; this.vy[i] = 0; this.ax[i] = 0; this.ay[i] = 0;
        this.age[i] = 0;
      }
    }

    update() {
      const n = this.n, canvas = this.canvas;
      const gridSize = Math.sqrt(n), g = gridSize | 0;
      const ps = this.pixelSize, psSpace = ps * PERSONAL_SPACE;
      const xs = this.x, ys = this.y, vx = this.vx, vy = this.vy;
      const ax = this.ax, ay = this.ay;

      // bucket by grid cell
      const counts = this.counts, cellOf = this.cell;
      counts.fill(0);
      for (let i = 0; i < n; i++) {
        let cx = (xs[i] / ps) | 0, cy = (ys[i] / ps) | 0;
        cx = cx < 0 ? 0 : cx >= g ? g - 1 : cx;
        cy = cy < 0 ? 0 : cy >= g ? g - 1 : cy;
        const b = cy * g + cx;
        cellOf[i] = b; counts[b]++;
      }
      const starts = this.starts;
      let acc = 0;
      for (let b = 0; b < n; b++) { starts[b] = acc; acc += counts[b]; }
      starts[n] = acc;
      const cursor = counts; cursor.fill(0);
      const items = this.items;
      for (let i = 0; i < n; i++) {
        const b = cellOf[i];
        items[starts[b] + cursor[b]++] = i;
      }

      // wall + destination forces
      for (let i = 0; i < n; i++) {
        const xi = xs[i], yi = ys[i];
        const wall = psSpace * 0.5;
        if (xi < wall) ax[i] += (wall - xi) / wall;
        else if (xi > canvas - wall) ax[i] -= (xi - (canvas - wall)) / wall;
        if (yi < wall) ay[i] += (wall - yi) / wall;
        else if (yi > canvas - wall) ay[i] -= (yi - (canvas - wall)) / wall;

        const age = this.age[i];
        const elapsed = age / 60.0;
        const factor = factorCurve(elapsed * DST_FORCE);
        const dx = this.tx[i] - xi, dy = this.ty[i] - yi;
        const dist = Math.sqrt(dx * dx + dy * dy);
        ax[i] += (dx * dist * factor) / canvas;
        ay[i] += (dy * dist * factor) / canvas;
      }

      // neighbour forces + alignment
      for (let i = 0; i < n; i++) {
        const xi = xs[i], yi = ys[i];
        let col = (xi / ps) | 0, row = (yi / ps) | 0;
        col = col < 0 ? 0 : col >= g ? g - 1 : col;
        row = row < 0 ? 0 : row >= g ? g - 1 : row;

        let avgX = 0, avgY = 0, count = 0;
        for (let dy = 0; dy <= 2; dy++) {
          for (let dx = 0; dx <= 2; dx++) {
            const cc = col + dx, rr = row + dy;
            if (cc === 0 || rr === 0 || cc >= g || rr >= g) continue;
            const nb = (rr - 1) * g + (cc - 1);
            const s0 = starts[nb], s1 = starts[nb + 1];
            for (let k = s0; k < s1; k++) {
              const j = items[k];
              if (j === i) continue;
              const ox = xs[j], oy = ys[j];
              const ddx = ox - xi, ddy = oy - yi;
              const dist = Math.sqrt(ddx * ddx + ddy * ddy);
              if (dist === 0) {
                ax[i] += 0.001 * ((i % 7) - 3);
                ay[i] += 0.001 * (((i * 3) % 5) - 2);
                continue;
              }
              const weight = (1 / dist) * (psSpace - dist) / psSpace;
              if (dist < psSpace) {
                ax[i] -= ddx * weight;
                ay[i] -= ddy * weight;
              }
              if (weight > 0) {
                // same stroke id for every cell, exactly like the original
                ax[i] += ddx * weight * 0.8;
                ay[i] += ddy * weight * 0.8;
                avgX += vx[j] * weight;
                avgY += vy[j] * weight;
                count += weight;
              }
            }
          }
        }
        if (count > 0) {
          avgX /= count; avgY /= count;
          ax[i] += (avgX - vx[i]) * ALIGNMENT_FACTOR;
          ay[i] += (avgY - vy[i]) * ALIGNMENT_FACTOR;
        }
      }

      // integrate
      for (let i = 0; i < n; i++) {
        vx[i] += ax[i]; vy[i] += ay[i];
        ax[i] = 0; ay[i] = 0;
        vx[i] *= 0.97; vy[i] *= 0.97;
        let dvx = vx[i], dvy = vy[i];
        if (dvx > MAX_VELOCITY) dvx = MAX_VELOCITY; else if (dvx < -MAX_VELOCITY) dvx = -MAX_VELOCITY;
        if (dvy > MAX_VELOCITY) dvy = MAX_VELOCITY; else if (dvy < -MAX_VELOCITY) dvy = -MAX_VELOCITY;
        xs[i] += dvx; ys[i] += dvy;
        this.age[i]++;
      }
    }

    /** average speed of the cells, useful to stop the animation */
    speed() {
      let s = 0;
      for (let i = 0; i < this.n; i++) s += Math.abs(this.vx[i]) + Math.abs(this.vy[i]);
      return s / this.n;
    }
  }

  // ------------------------------------------------------------ rendering
  class VoronoiRenderer {
    constructor(N, res) {
      this.N = N;
      this.res = res;
      this.pixelSize = res / N;
      this.buckets = new Int32Array(N * N);
      this.items = new Int32Array(N * N);
      this.starts = new Int32Array(N * N + 1);
      this.rgba = new Uint8ClampedArray(res * res * 4);
    }

    render(sim, colors) {
      const res = this.res, N = this.N, g = N, ps = this.pixelSize;
      const xs = sim.x, ys = sim.y, rgba = this.rgba, n = N * N;
      const counts = this.buckets;
      counts.fill(0);
      for (let i = 0; i < n; i++) {
        let cx = (xs[i] / ps) | 0, cy = (ys[i] / ps) | 0;
        cx = cx < 0 ? 0 : cx >= g ? g - 1 : cx;
        cy = cy < 0 ? 0 : cy >= g ? g - 1 : cy;
        counts[cy * g + cx]++;
      }
      const starts = this.starts;
      let acc = 0;
      for (let b = 0; b < n; b++) { starts[b] = acc; acc += counts[b]; }
      starts[n] = acc;
      const cursor = counts;
      for (let b = 0; b < n; b++) cursor[b] = starts[b];
      const items = this.items;
      for (let i = 0; i < n; i++) {
        let cx = (xs[i] / ps) | 0, cy = (ys[i] / ps) | 0;
        cx = cx < 0 ? 0 : cx >= g ? g - 1 : cx;
        cy = cy < 0 ? 0 : cy >= g ? g - 1 : cy;
        const b = cy * g + cx;
        items[cursor[b]++] = i;
      }

      for (let y = 0; y < res; y++) {
        const py = y + 0.5;
        for (let x = 0; x < res; x++) {
          const px = x + 0.5;
          let best = Infinity, bestId = -1;
          let cx = (px / ps) | 0, cy = (py / ps) | 0;
          if (cx >= g) cx = g - 1;
          if (cy >= g) cy = g - 1;

          for (let r = 0; ; r++) {
            if (r > 0) {
              const ringDist = (r - 1) * ps;
              if (ringDist * ringDist > best) break;
            }
            const top = cy - r, bottom = cy + r;
            for (let by = top; by <= bottom; by++) {
              if (by < 0 || by >= g) continue;
              const edgeRow = by === top || by === bottom;
              const left = cx - r, right = cx + r;
              for (let bx = left; bx <= right; bx++) {
                if (bx < 0 || bx >= g) continue;
                if (!edgeRow && bx !== left && bx !== right) continue;
                const b = by * g + bx;
                const s0 = starts[b], s1 = starts[b + 1];
                for (let k = s0; k < s1; k++) {
                  const id = items[k];
                  const ddx = xs[id] - px, ddy = ys[id] - py;
                  const d2 = ddx * ddx + ddy * ddy;
                  if (d2 < best) { best = d2; bestId = id; }
                }
              }
            }
            if (r >= g) break;
          }

          const o = (y * res + x) * 4;
          if (bestId >= 0) {
            const c = bestId * 3;
            rgba[o] = colors[c]; rgba[o + 1] = colors[c + 1]; rgba[o + 2] = colors[c + 2];
          } else {
            rgba[o] = 0; rgba[o + 1] = 0; rgba[o + 2] = 0;
          }
          rgba[o + 3] = 255;
        }
      }
      return rgba;
    }
  }

  // --------------------------------------------------------------- export
  global.ObamifyCore = {
    AssignmentJob, Sim, VoronoiRenderer, makeRng, heuristic,
  };

  if (typeof module !== 'undefined' && module.exports) module.exports = global.ObamifyCore;
})(typeof window !== 'undefined' ? window : globalThis);
