# SANKUAI MOUSE — M5StopWatch 3D Benchmark

A Utah-Teapot-style real-time 3D software-rasterizer benchmark for **M5Stack StopWatch** (ESP32-S3 + `468×466` round 80 MHz QSPI CO5300 AMOLED), plus a zero-dependency **48.6 KB WebAssembly** port runnable directly in the browser.

- **Live WebAssembly Demo (GitHub Pages)**: https://icingtomato.github.io/M5StopWatch-Benchmark/
- **Branches**:
  - `main` — 9-in-1 classic M5StopWatch benchmark suite (Utah Teapot, Stanford Bunny, glxgears, etc.)
  - `benchmark` — **Sankuai Mouse 3D Benchmark** ESP-IDF firmware (`100.3–101.2 FPS` @ `468×466`)
  - `wasm` — Firmware + freestanding C++ WebAssembly port (`wasm/`)
  - `gh-pages` — Static GitHub Pages build (`index.html` + `sankuai_mouse.wasm`)

## Hardware Benchmark Results (M5StopWatch ESP32-S3)

| Metric | Value |
| --- | --- |
| Resolution / Bus | `468×466` circular AMOLED, 80 MHz 4-line QSPI (`365,120 B/frame`), 4-slot internal DMA ring |
| Mesh | **1,528 vertices / 2,700 triangles** (`33.7 KB`), 100% resident in internal SRAM (`sram=1/1`) |
| 360° Uncapped FPS (`TE:OFF`) | **100.3 – 101.2 FPS** (wire-limited across full 360°, including heaviest front view `1,597` vis tris) |
| Engine | **TurboV5.2-GOURAUD**: rigid 9-FMA transform, object-space lighting + Fresnel rim + baked AO, 5×256 guarded 1D velvet Gouraud LUTs, 14-strip closed-loop 50/50 dual-core split, lock-free Core 1 worker |
| Low-Poly Curvature Compensation | Curvature-adaptive QEM + 1.5M high-res normal transfer + convex chord-height arc volume compensation + 20-gon 3D hemispherical button eyes |

## Controls

- **Touch / Pointer Drag**: Free 360° 3D orbit with inertia damping (clicks/taps have zero reaction)
- **BtnA (Top-Left Yellow, GPIO2)**: Toggle `TE:OFF` ↔ `TE:ON` on hardware (cycles shading/wireframe modes in WebAssembly demo)
- **BtnB (Top-Right Blue, GPIO1)**: Resume auto-orbit if paused, or toggle HUD on/off
- **PWR (Bottom-Left Red, WASM demo)**: Reset front angle & resume auto-orbit

## Build & Flash (ESP-IDF v5.5)

```bash
idf.py set-target esp32s3
idf.py -p /dev/cu.usbmodem* build flash monitor
```

Re-bake `main/dog_mesh.h` from `摆件.stl`:

```bash
clang++ -O3 -std=c++17 tools/bake_stl_mesh.cpp -o /tmp/bake_stl_mesh
/tmp/bake_stl_mesh 摆件.stl main/dog_mesh.h
```

## Build & Run WebAssembly Demo (`wasm` branch)

Requires only `clang++` + `wasm-ld` (e.g. Homebrew `llvm@21` + `lld@21`, no Emscripten needed):

```bash
./wasm/build.sh
python3 wasm/serve.py 8765
# Open http://127.0.0.1:8765/
```
