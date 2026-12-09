/* UI glue: image loading/cropping, generation, playback, GIF export. */
(function () {
  'use strict';

  const { AssignmentJob, Sim, VoronoiRenderer } = window.ObamifyCore;
  const { encode } = window.ObamifyGif;

  const VIEW = 512;
  const PREVIEW = 320;
  const GIF_RES = 400;
  const GIF_FRAMES = 110;
  const GIF_DELAY = 8; // 1/100 s -> 12.5 fps

  const SAMPLE_IMAGES = window.OBAMIFY_SAMPLE_IMAGES || {};
  const SAMPLES = {
    src: [
      { url: SAMPLE_IMAGES.tank, label: 'танк' },
      { url: SAMPLE_IMAGES.cat, label: 'кот' },
      { url: SAMPLE_IMAGES.wisetree, label: 'мудрое дерево' },
    ],
    tgt: [
      { url: SAMPLE_IMAGES.wisetree, label: 'мудрое дерево' },
      { url: SAMPLE_IMAGES.obama, label: 'обама' },
      { url: SAMPLE_IMAGES.cat, label: 'кот' },
    ],
  };

  const $ = (id) => document.getElementById(id);
  const view = $('view');
  const ctx = view.getContext('2d', { alpha: false });
  const emptyHint = $('emptyHint');
  const overlay = $('overlay');
  const ovTitle = $('ovTitle');
  const barFill = $('barFill');
  const ovPct = $('ovPct');
  const cancelBtn = $('cancelBtn');
  const playBtn = $('playBtn');
  const replayBtn = $('replayBtn');
  const gifBtn = $('gifBtn');
  const stageHint = $('stageHint');
  const strength = $('strength');
  const strengthOut = $('strengthOut');
  const strengthNote = $('strengthNote');
  const detail = $('detail');

  const S = {
    src: { img: null, crop: { x: 0, y: 0, scale: 1 }, name: '', canvas: null },
    tgt: { img: null, crop: { x: 0, y: 0, scale: 1 }, name: '', canvas: null },
    N: 128,
    strength: 50,
    job: null,
    sim: null,
    colors: null,
    renderer: null,
    imageData: null,
    playing: false,
    raf: 0,
    last: 0,
    generating: false,
    capturing: false,
    gifBlob: null,
    genToken: 0,
    gifToken: 0,
    genTimer: 0,
    pending: false,
  };

  const clamp = (v, a, b) => (v < a ? a : v > b ? b : v);
  const nextFrame = () => new Promise((r) => requestAnimationFrame(() => r()));

  // ------------------------------------------------------------ toast
  let toastTimer = 0;
  function toast(msg, isError) {
    const el = $('toast');
    el.textContent = msg;
    el.classList.toggle('error', !!isError);
    el.classList.remove('hidden');
    requestAnimationFrame(() => el.classList.add('show'));
    clearTimeout(toastTimer);
    toastTimer = setTimeout(() => {
      el.classList.remove('show');
      setTimeout(() => el.classList.add('hidden'), 220);
    }, 3600);
  }

  // ---------------------------------------------------------- overlay
  function showOverlay(title, frac) {
    overlay.classList.remove('hidden');
    setOverlay(title, frac);
  }
  function setOverlay(title, frac) {
    if (title) ovTitle.textContent = title;
    const p = clamp(frac || 0, 0, 1);
    barFill.style.width = (p * 100).toFixed(1) + '%';
    ovPct.textContent = Math.round(p * 100) + '%';
  }
  function hideOverlay() {
    overlay.classList.add('hidden');
  }

  // ------------------------------------------------------------ crop
  function cropRect(img, crop) {
    const w = img.naturalWidth, h = img.naturalHeight;
    const base = Math.min(w, h);
    let side = Math.floor(base / Math.max(1, crop.scale));
    side = Math.max(1, Math.min(side, w, h));
    const maxX = Math.max(0, w - side);
    const maxY = Math.max(0, h - side);
    const xn = (clamp(crop.x, -1, 1) + 1) / 2;
    const yn = (clamp(crop.y, -1, 1) + 1) / 2;
    return {
      sx: Math.floor(xn * maxX),
      sy: Math.floor(yn * maxY),
      side,
      maxX,
      maxY,
    };
  }

  function sample(state, N) {
    const img = state.img;
    const crop = cropRect(img, state.crop);
    const c = document.createElement('canvas');
    c.width = N;
    c.height = N;
    const g = c.getContext('2d', { willReadFrequently: true });
    g.imageSmoothingEnabled = true;
    g.imageSmoothingQuality = 'high';
    g.drawImage(img, crop.sx, crop.sy, crop.side, crop.side, 0, 0, N, N);
    const data = g.getImageData(0, 0, N, N).data;
    const rgb = new Uint8Array(N * N * 3);
    for (let i = 0, o = 0; i < N * N; i++, o += 4) {
      rgb[i * 3] = data[o];
      rgb[i * 3 + 1] = data[o + 1];
      rgb[i * 3 + 2] = data[o + 2];
    }
    return rgb;
  }

  function drawPreview(state) {
    const canvas = state.canvas;
    if (!canvas) return;
    const g = canvas.getContext('2d');
    g.clearRect(0, 0, PREVIEW, PREVIEW);
    if (!state.img) return;
    const crop = cropRect(state.img, state.crop);
    g.imageSmoothingEnabled = true;
    g.imageSmoothingQuality = 'high';
    try {
      g.drawImage(state.img, crop.sx, crop.sy, crop.side, crop.side, 0, 0, PREVIEW, PREVIEW);
    } catch (e) {
      /* ignore draw races */
    }
  }

  // ------------------------------------------------------ generation
  function proximity() {
    return (100 - S.strength) * 0.26;
  }

  function scheduleGenerate(delay) {
    if (!S.src.img || !S.tgt.img) return;
    if (S.generating || S.capturing) {
      S.pending = true;
      return;
    }
    clearTimeout(S.genTimer);
    S.genTimer = setTimeout(() => runGenerate(), delay == null ? 420 : delay);
  }

  async function runGenerate() {
    if (!S.src.img || !S.tgt.img) return;
    const token = ++S.genToken;
    S.generating = true;
    S.playing = false;
    cancelAnimationFrame(S.raf);
    S.gifBlob = null;
    setGifButton('busy', 'Считаю превращение…');
    showOverlay('Считаю превращение…', 0);
    await nextFrame();

    let src, tgt;
    try {
      src = sample(S.src, S.N);
      tgt = sample(S.tgt, S.N);
    } catch (e) {
      S.generating = false;
      hideOverlay();
      toast('Не удалось прочитать картинку: ' + e.message, true);
      return;
    }

    const job = new AssignmentJob(src, tgt, S.N, { proximity: proximity(), swapsPerPixel: 16 });

    while (true) {
      const t0 = performance.now();
      while (!job.done && performance.now() - t0 < 12) job.step(1);
      if (token !== S.genToken) return; // a newer run superseded this one
      if (job.done) break;
      setOverlay('Считаю превращение…', Math.min(0.9, job.progress * 0.9));
      await nextFrame();
    }

    if (token !== S.genToken) return;
    setOverlay('Готовлю анимацию…', 0.94);
    await nextFrame();
    if (token !== S.genToken) return;

    try {
      S.job = job;
      S.colors = src;
      S.sim = new Sim(S.N, VIEW);
      S.sim.setAssignments(job.assignments);
      S.renderer = new VoronoiRenderer(S.N, VIEW);
      if (!S.imageData) S.imageData = new ImageData(VIEW, VIEW);
      S.sim.reset(0);
    } catch (e) {
      S.generating = false;
      hideOverlay();
      toast('Ошибка: ' + e.message, true);
      return;
    }

    S.generating = false;
    S.pending = false;
    emptyHint.classList.add('hidden');
    hideOverlay();
    setGifButton('idle');
    playBtn.disabled = false;
    replayBtn.disabled = false;
    stageHint.textContent = `${S.N}×${S.N} ячеек · сила ${S.strength}`;
    draw();
    play();
    if (S.pending) { S.pending = false; scheduleGenerate(120); }
  }

  // --------------------------------------------------------- playback
  function draw() {
    if (!S.sim || !S.renderer) return;
    const rgba = S.renderer.render(S.sim, S.colors);
    S.imageData.data.set(rgba);
    ctx.putImageData(S.imageData, 0, 0);
  }

  function loop(ts) {
    if (!S.playing || !S.sim) return;
    let steps = 1;
    if (S.last) steps = Math.min(3, Math.max(1, Math.round((ts - S.last) / 16.67)));
    S.last = ts;
    for (let i = 0; i < steps; i++) S.sim.update();
    draw();
    S.raf = requestAnimationFrame(loop);
  }

  function play() {
    if (!S.sim) return;
    S.playing = true;
    S.last = 0;
    cancelAnimationFrame(S.raf);
    S.raf = requestAnimationFrame(loop);
    playBtn.textContent = '⏸ Пауза';
  }

  function pause() {
    S.playing = false;
    cancelAnimationFrame(S.raf);
    playBtn.textContent = '▶ Играть';
  }

  function replay() {
    if (!S.sim) return;
    S.sim.reset(0);
    play();
  }

  // -------------------------------------------------------------- gif
  function gifSizeLabel(bytes) {
    return (bytes / 1048576).toFixed(1) + ' МБ';
  }

  function setGifButton(mode, label) {
    if (mode === 'busy') {
      gifBtn.textContent = label || 'Готовлю GIF…';
      gifBtn.disabled = true;
    } else if (mode === 'ready') {
      gifBtn.textContent = '💾 Сохранить GIF · ' + (label || '');
      gifBtn.disabled = false;
    } else {
      gifBtn.textContent = '⬇ Скачать GIF';
      gifBtn.disabled = !S.sim;
    }
  }

  function saveBlobNow(blob) {
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = gifName();
    document.body.appendChild(a);
    a.click();
    // keep the anchor attached for a moment: removing it right away can cancel
    // the download in Chromium
    setTimeout(() => a.remove(), 2000);
    setTimeout(() => URL.revokeObjectURL(url), 60000);
  }

  async function downloadGif() {
    if (!S.job || !S.sim || S.generating || S.capturing) return;

    // second click on the "save" state
    if (S.gifBlob) {
      saveBlobNow(S.gifBlob);
      toast('Сохраняю GIF…');
      return;
    }

    // Ask for a destination while the click's user gesture is still fresh.
    // Writing through the handle later needs no gesture, unlike <a download>.
    let fileHandle = null;
    if (typeof window.showSaveFilePicker === 'function') {
      try {
        fileHandle = await window.showSaveFilePicker({
          suggestedName: gifName(),
          types: [{ description: 'GIF', accept: { 'image/gif': ['.gif'] } }],
        });
      } catch (e) {
        if (e && e.name === 'AbortError') { toast('Сохранение отменено'); return; }
        fileHandle = null;
      }
    }

    const token = ++S.gifToken;
    S.capturing = true;
    S.playing = false;
    cancelAnimationFrame(S.raf);
    setGifButton('busy', 'Записываю…');
    showOverlay('Записываю кадры…', 0);
    await nextFrame();

    const frames = [];
    try {
      const sim = new Sim(S.N, GIF_RES);
      sim.setAssignments(S.job.assignments);
      sim.reset(0);
      for (let i = 0; i < 20; i++) sim.update();
      const ren = new VoronoiRenderer(S.N, GIF_RES);
      const rgb = new Uint8Array(GIF_RES * GIF_RES * 3);

      for (let f = 0; f < GIF_FRAMES; f++) {
        const px = ren.render(sim, S.colors);
        for (let i = 0, o = 0; i < GIF_RES * GIF_RES; i++, o += 4) {
          const q = i * 3;
          rgb[q] = px[o];
          rgb[q + 1] = px[o + 1];
          rgb[q + 2] = px[o + 2];
        }
        frames.push(rgb.slice());
        for (let k = 0; k < 9; k++) sim.update();

        if ((f & 3) === 0) {
          setOverlay('Записываю кадры…', 0.04 + 0.56 * (f / GIF_FRAMES));
          await nextFrame();
          if (token !== S.gifToken) return;
        }
      }

      setOverlay('Собираю GIF…', 0.62);
      const data = await encode(frames, GIF_RES, GIF_RES, {
        delay: GIF_DELAY,
        onProgress: (p) => setOverlay('Собираю GIF…', 0.62 + 0.36 * p),
      });
      if (token !== S.gifToken) return;

      hideOverlay();
      setGifButton('idle');
      const blob = new Blob([data], { type: 'image/gif' });

      if (fileHandle) {
        try {
          const writable = await fileHandle.createWritable();
          await writable.write(blob);
          await writable.close();
          toast(`GIF сохранён · ${gifSizeLabel(blob.size)} · ${GIF_FRAMES} кадров`);
        } catch (e) {
          S.gifBlob = blob;
          setGifButton('ready', gifSizeLabel(blob.size));
          toast('Не удалось записать файл — нажмите «Сохранить GIF»', true);
        }
      } else {
        // No save dialog available: keep the bytes and let the next click save
        // them synchronously (otherwise Chrome may drop the stale gesture).
        S.gifBlob = blob;
        setGifButton('ready', gifSizeLabel(blob.size));
        toast('GIF готов — нажмите «Сохранить GIF»');
      }
      play();
    } catch (e) {
      hideOverlay();
      setGifButton('idle');
      toast('Не удалось собрать GIF: ' + e.message, true);
    } finally {
      S.capturing = false;
    }
  }

  function baseName(name) {
    return (name || 'image')
      .replace(/\.[^.]+$/, '')
      .replace(/[^\p{L}\p{N}_-]+/gu, '_')
      .slice(0, 32) || 'image';
  }

  function gifName() {
    return `obamify_${baseName(S.src.name)}_to_${baseName(S.tgt.name)}.gif`;
  }

  // ----------------------------------------------------------- loading
  function setupImage(state, card, input, zoom, nameEl) {
    state.canvas = card.querySelector('canvas');

    const pick = () => input.click();

    const apply = (img, name) => {
      state.img = img;
      state.name = name || 'image';
      state.crop = { x: 0, y: 0, scale: 1 };
      zoom.value = '1';
      zoom.disabled = false;
      card.classList.add('has-image');
      state.canvas.parentElement.classList.add('has-image');
      nameEl.textContent = state.name;
      nameEl.title = state.name + ' — нажмите, чтобы заменить';
      drawPreview(state);
      scheduleGenerate(500);
    };

    const loadFile = (file) => {
      if (!file) return;
      if (!file.type || !file.type.startsWith('image/')) {
        toast('Это не картинка: ' + (file.name || 'файл'), true);
        return;
      }
      const url = URL.createObjectURL(file);
      const img = new Image();
      img.onload = () => {
        URL.revokeObjectURL(url);
        apply(img, file.name);
      };
      img.onerror = () => {
        URL.revokeObjectURL(url);
        toast('Не получилось открыть ' + (file.name || 'файл'), true);
      };
      img.src = url;
    };

    const loadURL = (url, name) => {
      const img = new Image();
      img.onload = () => apply(img, name);
      img.onerror = () => toast('Не удалось загрузить пример', true);
      img.src = url;
    };
    state.loadURL = loadURL;

    // sample thumbnails
    const sampleWrap = card.querySelector('.samples');
    if (sampleWrap) {
      const list = (SAMPLES[card.id === 'srcCard' ? 'src' : 'tgt'] || []).filter((s) => s.url);
      for (const sample of list) {
        const b = document.createElement('button');
        b.type = 'button';
        b.className = 'sample';
        b.title = sample.label;
        b.setAttribute('aria-label', 'пример: ' + sample.label);
        b.style.backgroundImage = `url("${sample.url}")`;
        b.addEventListener('click', (e) => {
          e.stopPropagation();
          loadURL(sample.url, sample.label);
        });
        sampleWrap.appendChild(b);
      }
    }

    input.addEventListener('change', () => {
      loadFile(input.files && input.files[0]);
      input.value = '';
    });

    card.addEventListener('click', (e) => {
      if (!state.img) pick();
    });
    card.addEventListener('keydown', (e) => {
      if (e.key === 'Enter' || e.key === ' ') {
        e.preventDefault();
        pick();
      }
    });

    // drag & drop
    ['dragenter', 'dragover'].forEach((ev) =>
      card.addEventListener(ev, (e) => {
        e.preventDefault();
        e.stopPropagation();
        card.classList.add('dragover');
      })
    );
    ['dragleave', 'dragend'].forEach((ev) =>
      card.addEventListener(ev, (e) => {
        e.preventDefault();
        card.classList.remove('dragover');
      })
    );
    card.addEventListener('drop', (e) => {
      e.preventDefault();
      e.stopPropagation();
      card.classList.remove('dragover');
      const f = e.dataTransfer && e.dataTransfer.files && e.dataTransfer.files[0];
      loadFile(f);
    });

    // panning + click-to-replace
    let drag = null;
    const canvas = state.canvas;
    canvas.addEventListener('pointerdown', (e) => {
      if (!state.img) return;
      const crop = cropRect(state.img, state.crop);
      drag = {
        id: e.pointerId,
        x: e.clientX,
        y: e.clientY,
        cx: state.crop.x,
        cy: state.crop.y,
        side: crop.side,
        maxX: crop.maxX,
        maxY: crop.maxY,
        rect: canvas.getBoundingClientRect(),
        moved: false,
      };
      canvas.setPointerCapture(e.pointerId);
      canvas.classList.add('dragging');
    });
    canvas.addEventListener('pointermove', (e) => {
      if (!drag || drag.id !== e.pointerId) return;
      const dx = e.clientX - drag.x;
      const dy = e.clientY - drag.y;
      if (Math.abs(dx) + Math.abs(dy) > 3) drag.moved = true;
      const kx = drag.rect.width ? drag.side / drag.rect.width : 0;
      const ky = drag.rect.height ? drag.side / drag.rect.height : 0;
      if (drag.maxX > 0) {
        state.crop.x = clamp(drag.cx - (2 * dx * kx) / drag.maxX, -1, 1);
      }
      if (drag.maxY > 0) {
        state.crop.y = clamp(drag.cy - (2 * dy * ky) / drag.maxY, -1, 1);
      }
      drawPreview(state);
    });
    const endDrag = (e) => {
      if (!drag || drag.id !== e.pointerId) return;
      const moved = drag.moved;
      drag = null;
      canvas.classList.remove('dragging');
      if (!moved) {
        pick();
      } else {
        scheduleGenerate(600);
      }
    };
    canvas.addEventListener('pointerup', endDrag);
    canvas.addEventListener('pointercancel', endDrag);

    // zoom
    zoom.addEventListener('input', () => {
      if (!state.img) return;
      state.crop.scale = parseFloat(zoom.value);
      drawPreview(state);
      scheduleGenerate(600);
    });

    canvas.addEventListener(
      'wheel',
      (e) => {
        if (!state.img) return;
        e.preventDefault();
        const s = clamp(state.crop.scale * Math.exp(-e.deltaY * 0.0012), 1, 4);
        state.crop.scale = s;
        zoom.value = String(s);
        drawPreview(state);
        scheduleGenerate(600);
      },
      { passive: false }
    );
  }

  // ------------------------------------------------------------ init
  setupImage(S.src, $('srcCard'), $('srcFile'), $('srcZoom'), $('srcName'));
  setupImage(S.tgt, $('tgtCard'), $('tgtFile'), $('tgtZoom'), $('tgtName'));

  $('demoBtn').addEventListener('click', () => {
    S.src.loadURL(SAMPLE_IMAGES.tank, 'танк');
    S.tgt.loadURL(SAMPLE_IMAGES.wisetree, 'мудрое дерево');
    toast('Пример: танк → мудрое дерево');
  });

  strength.addEventListener('input', () => {
    S.strength = parseInt(strength.value, 10);
    strengthOut.textContent = String(S.strength);
    strengthNote.textContent =
      S.strength < 25
        ? 'аккуратно: почти не меняет композицию'
        : S.strength < 65
          ? 'умеренно: сохраняет композицию'
          : 'сильно: перестраивает картинку';
    scheduleGenerate(450);
  });

  detail.addEventListener('change', () => {
    S.N = parseInt(detail.value, 10) || 128;
    scheduleGenerate(300);
  });

  playBtn.addEventListener('click', () => {
    if (!S.sim) return;
    if (S.playing) pause();
    else play();
  });
  replayBtn.addEventListener('click', replay);
  gifBtn.addEventListener('click', downloadGif);

  cancelBtn.addEventListener('click', () => {
    S.genToken++;
    S.gifToken++;
    S.generating = false;
    S.capturing = false;
    hideOverlay();
    setGifButton('idle');
    toast('Отменено');
    if (S.sim) play();
  });

  // help modal
  const helpModal = $('helpModal');
  $('helpBtn').addEventListener('click', () => helpModal.classList.remove('hidden'));
  $('helpClose').addEventListener('click', () => helpModal.classList.add('hidden'));
  helpModal.addEventListener('click', (e) => {
    if (e.target === helpModal) helpModal.classList.add('hidden');
  });

  document.addEventListener('keydown', (e) => {
    if (e.key === 'Escape') helpModal.classList.add('hidden');
    if (e.target && /INPUT|SELECT|TEXTAREA/.test(e.target.tagName)) return;
    if (!S.sim) return;
    if (e.code === 'Space') {
      e.preventDefault();
      S.playing ? pause() : play();
    } else if (e.key === 'r' || e.key === 'R' || e.key === 'к' || e.key === 'К') {
      replay();
    }
  });

  // prevent the browser from opening dropped files outside the cards
  ['dragover', 'drop'].forEach((ev) =>
    window.addEventListener(ev, (e) => {
      if (e.target && e.target.closest && e.target.closest('.card')) return;
      e.preventDefault();
    })
  );

  stageHint.textContent = 'загрузите две картинки';
  draw();
})();


