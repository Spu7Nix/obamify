/* Minimal GIF89a encoder: median-cut palette + LZW, animated, infinite loop. */
(function (global) {
  'use strict';

  class ByteWriter {
    constructor(cap) {
      this.buf = new Uint8Array(cap || 1 << 20);
      this.len = 0;
    }
    ensure(extra) {
      if (this.len + extra <= this.buf.length) return;
      let cap = this.buf.length * 2;
      while (cap < this.len + extra) cap *= 2;
      const nb = new Uint8Array(cap);
      nb.set(this.buf.subarray(0, this.len));
      this.buf = nb;
    }
    byte(b) { this.ensure(1); this.buf[this.len++] = b; }
    u16(v) { this.ensure(2); this.buf[this.len++] = v & 0xff; this.buf[this.len++] = (v >> 8) & 0xff; }
    bytes(arr) { this.ensure(arr.length); this.buf.set(arr, this.len); this.len += arr.length; }
    ascii(s) { for (let i = 0; i < s.length; i++) this.byte(s.charCodeAt(i)); }
    finish() { return this.buf.subarray(0, this.len); }
  }

  // ------------------------------------------------------------ palette
  function medianCut(samples, maxColors) {
    // samples: Uint8Array of packed 0xRRGGBB values
    let buckets = [{ colors: samples, r: -1, g: -1, b: -1 }];

    function describe(bk) {
      const c = bk.colors;
      let rmin = 255, rmax = 0, gmin = 255, gmax = 0, bmin = 255, bmax = 0;
      for (let i = 0; i < c.length; i++) {
        const v = c[i];
        const r = (v >> 16) & 255, g = (v >> 8) & 255, b = v & 255;
        if (r < rmin) rmin = r; if (r > rmax) rmax = r;
        if (g < gmin) gmin = g; if (g > gmax) gmax = g;
        if (b < bmin) bmin = b; if (b > bmax) bmax = b;
      }
      bk.rmin = rmin; bk.rmax = rmax; bk.gmin = gmin; bk.gmax = gmax;
      bk.bmin = bmin; bk.bmax = bmax;
      bk.range = Math.max(rmax - rmin, gmax - gmin, bmax - bmin);
      bk.channel = (rmax - rmin) >= (gmax - gmin) && (rmax - rmin) >= (bmax - bmin) ? 16
        : (gmax - gmin) >= (bmax - bmin) ? 8 : 0;
      bk.size = c.length;
    }

    describe(buckets[0]);
    while (buckets.length < maxColors) {
      // pick bucket with the largest colour range and more than 1 colour
      let bi = -1, best = -1;
      for (let i = 0; i < buckets.length; i++) {
        const bk = buckets[i];
        if (bk.size > 1 && bk.range > best) { best = bk.range; bi = i; }
      }
      if (bi < 0) break;
      const bk = buckets[bi];
      const ch = bk.channel, shift = ch === 16 ? 16 : ch === 8 ? 8 : 0;
      const sorted = bk.colors.slice().sort((a, b) => ((a >> shift) & 255) - ((b >> shift) & 255));
      const mid = sorted.length >> 1;
      const a = { colors: sorted.slice(0, mid) };
      const b = { colors: sorted.slice(mid) };
      describe(a); describe(b);
      buckets.splice(bi, 1, a, b);
    }

    const palette = new Uint8Array(buckets.length * 3);
    buckets.forEach((bk, i) => {
      let r = 0, g = 0, b = 0;
      const c = bk.colors;
      for (let j = 0; j < c.length; j++) {
        r += (c[j] >> 16) & 255; g += (c[j] >> 8) & 255; b += c[j] & 255;
      }
      const n = Math.max(1, c.length);
      palette[i * 3] = Math.round(r / n);
      palette[i * 3 + 1] = Math.round(g / n);
      palette[i * 3 + 2] = Math.round(b / n);
    });
    return palette;
  }

  function collectSamples(frames, maxSamples) {
    const total = frames.reduce((s, f) => s + (f.length / 3) | 0, 0);
    const stride = Math.max(1, Math.floor(total / maxSamples));
    const out = new Uint32Array(Math.ceil(total / stride) + frames.length);
    let o = 0;
    for (let fi = 0; fi < frames.length; fi++) {
      const f = frames[fi];
      const npix = f.length / 3 | 0;
      for (let p = fi * npix; p < (fi + 1) * npix; p += stride) {
        const q = (p - fi * npix) * 3;
        out[o++] = (f[q] << 16) | (f[q + 1] << 8) | f[q + 2];
      }
    }
    return out.subarray(0, o);
  }

  function buildLut(palette) {
    const n = palette.length / 3;
    const lut = new Uint8Array(32768);
    for (let r5 = 0; r5 < 32; r5++) {
      for (let g5 = 0; g5 < 32; g5++) {
        for (let b5 = 0; b5 < 32; b5++) {
          const r = (r5 << 3) | 4, g = (g5 << 3) | 4, b = (b5 << 3) | 4;
          let best = Infinity, bestI = 0;
          for (let i = 0; i < n; i++) {
            const dr = r - palette[i * 3], dg = g - palette[i * 3 + 1], db = b - palette[i * 3 + 2];
            const d = dr * dr + dg * dg + db * db;
            if (d < best) { best = d; bestI = i; }
          }
          lut[(r5 << 10) | (g5 << 5) | b5] = bestI;
        }
      }
    }
    return lut;
  }

  // ---------------------------------------------------------------- LZW
  function lzwEncode(indices, minCodeSize) {
    const clear = 1 << minCodeSize;
    const eoi = clear + 1;
    const out = new ByteWriter(indices.length >> 1);
    let codeSize = minCodeSize + 1;
    let next = eoi + 1;
    const dict = new Map();

    let bitBuf = 0, bitCount = 0;
    function write(code) {
      bitBuf |= code << bitCount;
      bitCount += codeSize;
      while (bitCount >= 8) {
        out.byte(bitBuf & 0xff);
        bitBuf >>>= 8;
        bitCount -= 8;
      }
    }

    write(clear);
    let prefix = indices[0];
    for (let i = 1; i < indices.length; i++) {
      const k = indices[i];
      const key = (prefix << 8) | k;
      const found = dict.get(key);
      if (found !== undefined) { prefix = found; continue; }
      write(prefix);
      if (next < 4096) {
        dict.set(key, next++);
        if (next > (1 << codeSize) && codeSize < 12) codeSize++;
      } else {
        write(clear);
        dict.clear();
        codeSize = minCodeSize + 1;
        next = eoi + 1;
      }
      prefix = k;
    }
    write(prefix);
    write(eoi);
    if (bitCount > 0) out.byte(bitBuf & 0xff);
    return out.finish();
  }

  // ------------------------------------------------------------ assembly
  function writeFrame(w, width, height, indices, delayCs) {
    // graphic control extension
    w.byte(0x21); w.byte(0xF9); w.byte(0x04); w.byte(0x04);
    w.u16(delayCs); w.byte(0x00); w.byte(0x00);
    // image descriptor
    w.byte(0x2C); w.u16(0); w.u16(0); w.u16(width); w.u16(height); w.byte(0x00);
    // LZW data
    w.byte(8);
    const data = lzwEncode(indices, 8);
    for (let p = 0; p < data.length; p += 255) {
      const end = Math.min(p + 255, data.length);
      w.byte(end - p);
      w.bytes(data.subarray(p, end));
    }
    w.byte(0x00);
  }

  const nextTick = () => new Promise((r) => setTimeout(r, 0));

  async function encode(frames, width, height, opts) {
    opts = opts || {};
    const delay = opts.delay != null ? opts.delay : 8; // 1/100 s
    const onProgress = opts.onProgress || null;

    const samples = collectSamples(frames, opts.maxSamples || 24000);
    let palette = medianCut(samples, 256);
    if (palette.length < 768) {
      const padded = new Uint8Array(768);
      padded.set(palette);
      for (let i = palette.length; i < 768; i += 3) {
        padded[i] = padded[i - 3]; padded[i + 1] = padded[i - 2]; padded[i + 2] = padded[i - 1];
      }
      palette = padded;
    }
    const lut = buildLut(palette);

    const w = new ByteWriter(1 << 22);
    w.ascii('GIF89a');
    w.u16(width); w.u16(height);
    w.byte(0xF7); // global colour table, 256 entries
    w.byte(0);    // background colour index
    w.byte(0);    // pixel aspect ratio
    w.bytes(palette);
    // NETSCAPE2.0 loop forever
    w.byte(0x21); w.byte(0xFF); w.byte(0x0B);
    w.ascii('NETSCAPE2.0');
    w.byte(0x03); w.byte(0x01); w.u16(0); w.byte(0x00);

    const indices = new Uint8Array(width * height);
    for (let f = 0; f < frames.length; f++) {
      const rgb = frames[f];
      for (let i = 0, o = 0; i < indices.length; i++, o += 3) {
        const key = ((rgb[o] >> 3) << 10) | ((rgb[o + 1] >> 3) << 5) | (rgb[o + 2] >> 3);
        indices[i] = lut[key];
      }
      writeFrame(w, width, height, indices, delay);
      if (onProgress) onProgress((f + 1) / frames.length);
      if ((f & 3) === 3) await nextTick();
    }
    w.byte(0x3B); // trailer
    return w.finish();
  }

  global.ObamifyGif = { encode, medianCut, lzwEncode };
  if (typeof module !== 'undefined' && module.exports) module.exports = global.ObamifyGif;
})(typeof window !== 'undefined' ? window : globalThis);
