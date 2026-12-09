# obamify local (standalone web version)

A zero-install JavaScript port of the obamify algorithm. It runs entirely in the browser, straight from disk — no Rust toolchain, Trunk, WASM build or server required.

Open `index.html` (double-click) or run `open.bat` on Windows, then drag two images into **Начальная** (start) and **Целевая** (target). The start image morphs into the target automatically.

This folder is not part of the Cargo build. The Rust application remains the reference implementation; this is a self-contained port for quick local experiments and for machines without a Rust setup.

## Using it

| Element | What it does |
|---|---|
| Start / target card | click to replace the image, drag inside to move the crop, wheel or the «кадр» slider to zoom |
| **Сила превращения** | how strongly the image is rearranged; raise it for very different subjects |
| **Детализация** | 96 / 128 / 160 cells: fewer is faster and chunkier, more is finer and slower |
| **Пауза / Заново** | pause and replay (`Space` / `R`) |
| **Скачать GIF** | 400×400, 110 frames, infinite loop, ~8 MB |

In Chromium-based browsers the file is saved through the system dialog when available; otherwise the button turns into «Сохранить GIF» after encoding, and the next click downloads it.

## How it maps to the Rust implementation

- `js/core.js` — pixel assignment (genetic hill climbing from [`src/app/calculate/mod.rs`](../src/app/calculate/mod.rs)), flight physics from [`src/app/morph_sim.rs`](../src/app/morph_sim.rs), and nearest-seed (Voronoi) colouring matching [`src/shaders/shade.wgsl`](../src/shaders/shade.wgsl);
- `js/gif.js` — small GIF89a encoder (median-cut palette + LZW), so no external libraries are needed;
- `js/app.js` — UI, image loading/cropping, animation loop, GIF export;
- `index.html` / `style.css` — the page itself.

Everything is processed locally; images never leave the machine.

## Tips

- obamify rearranges pixels locally rather than drawing a new object, so aligning meaningful parts (faces, eyes) with the crop helps a lot.
- For very different subjects (a tank and a tree, say) raise **Сила превращения**.
- Pick detail 96 on slower machines.

## License

MIT, same as the rest of the repository. Original obamify © 2025 Spu7Nix.
