# M5StopWatch Dual-Model 3D Benchmark (`SANKUAI MOUSE` / `MILK FROG`)

A Utah-Teapot-style real-time 3D software-rasterizer benchmark for **M5Stack StopWatch** (ESP32-S3 + `468×466` round 80 MHz QSPI CO5300 AMOLED), featuring **one-click switching** between **`SANKUAI MOUSE`** (2,700 tris) and **`MILK FROG`** (2,700 tris), plus a zero-dependency **91.7 KB WebAssembly** port runnable directly in the browser.

- **Live WebAssembly Demo (GitHub Pages)**: https://icingtomato.github.io/M5StopWatch-Benchmark/
- **Branches**:
  - `main` — 9-in-1 classic M5StopWatch benchmark suite (Utah Teapot, Stanford Bunny, glxgears, etc.)
  - `benchmark` — Dual-Model **Sankuai Mouse / Milk Frog** ESP-IDF firmware (`100+ FPS` @ `468×466`)
  - `wasm` — Firmware + freestanding C++ WebAssembly port (`wasm/`)
  - `gh-pages` — Static GitHub Pages build (`index.html` + `sankuai_mouse.wasm`)

## Hardware Benchmark Specs (M5StopWatch ESP32-S3)

| Metric | Value |
| --- | --- |
| Resolution / Bus | `468×466` circular AMOLED, 80 MHz 4-line QSPI (`365,120 B/frame`), 4-slot internal DMA ring |
| Built-in Models | **SANKUAI MOUSE** (`1,528v / 2,700t`) & **MILK FROG** (`1,728v / 2,700t`), hot-swapped into a shared internal SRAM active buffer (`0.2 ms`, `sram=1/1`) |
| 360° Uncapped FPS (`TE:OFF`) | **100+ FPS** (80 MHz QSPI wire-limited across full 360°) |
| Engine | **TurboV5.2-GOURAUD**: rigid 9-FMA transform, object-space lighting + Fresnel rim + baked AO, 6×256 guarded 1D velvet Gouraud LUTs, 14-strip closed-loop 50/50 dual-core split, lock-free Core 1 worker |
| Low-Poly Curvature Compensation | Curvature-adaptive QEM + high-res normal transfer + convex chord-height arc volume compensation + 20-gon 3D hemispherical eyes |

## Controls

- **Touch / Pointer Drag**: Free 360° 3D orbit with inertia damping (clicks/taps have zero reaction)
- **BtnA (Top-Left Yellow, GPIO2)**: One-click switch **`SANKUAI MOUSE` ↔ `MILK FROG`** (both hardware & WebAssembly!)
- **BtnB (Top-Right Blue, GPIO1)**: Resume auto-orbit if paused, else toggle `TE:OFF` ↔ `TE:ON` on hardware (HUD ON/OFF in WebAssembly)
- **PWR (Bottom-Left Red, WASM demo)**: Reset front angle & resume auto-orbit
- **USB Serial Commands**: `CMD MODEL 0|1`, `CMD TE 0|1`, `CMD HUD 0|1`, `CMD SPIN 0|1`, `CMD ANGLE <yaw> <pitch>`, `CMD STAT`

## Build & Flash (ESP-IDF v5.5)

```bash
idf.py set-target esp32s3
idf.py -p /dev/cu.usbmodem* build flash monitor
```

Re-bake meshes:

```bash
# SANKUAI MOUSE (摆件.stl -> main/dog_mesh.h)
clang++ -O3 -std=c++17 tools/bake_stl_mesh.cpp -o /tmp/bake_stl_mesh
/tmp/bake_stl_mesh 摆件.stl main/dog_mesh.h /tmp/dog_preview.ppm 2340

# MILK FROG (textured OBJ + 2048x2048 PPM -> main/frog_mesh.h)
clang++ -O3 -std=c++17 tools/bake_frog_mesh.cpp -o /tmp/bake_frog_mesh
/tmp/bake_frog_mesh frog.obj frog_tex.ppm main/frog_mesh.h /tmp/frog_preview.ppm 2260
```

## Build & Run WebAssembly Demo (`wasm` branch)

Requires only `clang++` + `wasm-ld` (e.g. Homebrew `llvm@21` + `lld@21`, no Emscripten needed):

```bash
./wasm/build.sh
python3 wasm/serve.py 8765
# Open http://127.0.0.1:8765/
```
