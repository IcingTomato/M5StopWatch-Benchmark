# M5-Benchmark

Bare-metal, zero-dependency 9-in-1 classic OpenGL / demoscene GPU/FPS benchmark suite for **M5Stack StopWatch** (ESP32-S3 + CO5300 468×466 QSPI AMOLED @ 80 MHz).

No `M5GFX`, `mooncake-ui`, `M5IOE1`, or `M5PM1` library dependencies — built solely on ESP-IDF v5.5+ native `spi_master`, `i2c_master`, `gpio`, `esp_timer`, `nvs_flash`, and dual-core FreeRTOS.

## Features

- **Bare-metal CO5300 QSPI driver** (`main/co5300_raw.cpp`):
  - `80 MHz` half-duplex 4-line QIO DMA (`SPI2_HOST`), 4-slot internal-SRAM strip ring (`4 × 468×34×2 B = 127 KB`, under ESP32-S3's `32,764 B` single-transfer DMA limit)
  - Round-screen horizontal strip trimming (`365,120 B/frame`, ~16.3% wire savings vs full rectangle) with redundant `CASET (0x2A)` skipping
  - `cs_ena_pretrans/posttrans = 4` (50 ns) + `GPIO_DRIVE_CAP_3` + boot-time full `480×480` GRAM clear
  - Cold-boot-safe `M5PM1` & `M5IOE1` (PY32) wake sequence using `REG_REV (0x02)` read retries + NVS boot black-box + TE alive self-check
  - GPIO38 TE rising-edge ISR (~59.1 Hz measured panel refresh) with toggleable VSync
- **Dual-core parallel rasterization** (`main/main.cpp`):
  - Core 0 & Core 1 concurrently render top/bottom halves of each strip (plus parallel `64×64` bump-map pre-shading for `TEX+BUMP CUBE`) while QSPI GDMA streams previously queued strips
  - `std::atomic<bool>` parked-flag wakeup avoids unnecessary FreeRTOS notify overhead when Core 1 is hot-spinning
  - Per-core strip-local 16-bit Z-buffers (`2 × 468×17×2 B = 31.8 KB` internal SRAM) for exact `GL_DEPTH_TEST`

## Verified Hardware Results (`TE:OFF`, `80 MHz` QSPI, `365,120 B/frame`)

Raw 4-line 80 MHz QIO payload ceiling is `40.0 MB/s` (`365,120 B` → `9.13 ms` = `109.5 FPS` before command/CS/DMA overhead).

| Scene | Final FPS | CPU (C0 / C1) | Wait | Wire Throughput | Notes |
|---|---:|---:|---:|---:|---|
| **`GLXGEARS`** | **`98.5–98.9 FPS`** | `7.76–8.18 ms` / `5.94–6.02 ms` | `0.96–1.32 ms` | `34.4 MiB/s` | Analytical meshing + `2×2` Bayer LUT smooth shading |
| **`UTAH TEAPOT`** | **`98.4–98.5 FPS`** | `7.03–7.38 ms` / `4.49–5.00 ms` | `1.93–2.27 ms` | `34.3 MiB/s` | Constant-slope Gouraud + beveled spout rim/mouth cap |
| **`CORNELL RT`** | **`12.1–12.2 FPS`** | `79.72–80.02 ms` / `78.55–78.58 ms` | `0.10 ms` | `4.2 MiB/s` | `2×2` dual-core ray tracer (reflections + hard shadows) |
| **`TEX+BUMP CUBE`** | **`100.3–101.5 FPS`** | `4.99–5.42 ms` / `3.96–4.40 ms` | `3.66–4.02 ms` | `35.3 MiB/s` | Dual-core pre-lit bump texture, perspective-correct |
| **`STANFORD BUNNY`** | **`98.2–98.3 FPS`** | `6.71–6.92 ms` / `4.30–4.40 ms` | `2.42–2.64 ms` | `34.2 MiB/s` | Shared mesh pool, porcelain Gouraud shading |
| **`METABALLS`** | **`40.2–49.9 FPS`** | `17.91–22.69 ms` / `16.75–21.36 ms` | `0.09–0.18 ms` | `14.0–17.4 MiB/s` | `2×2` liquid chrome SDF + bounding box + MatCap |
| **`TORUS KNOT`** | **`84.7–85.8 FPS`** | `10.48–10.54 ms` / `7.58–7.78 ms` | `0.09–0.12 ms` | `29.9 MiB/s` | Parallel-transport `(2,3)` trefoil, real-time MatCap |
| **`NEON TUNNEL`** | **`99.5–99.8 FPS`** | `6.51–6.54 ms` / `4.82–4.86 ms` | `2.65–2.70 ms` | `34.8 MiB/s` | Precomputed cyber rings & radial spokes |
| **`BOING BALL`** | **`52.9–53.1 FPS`** | `16.33–16.34 ms` / `13.92–13.94 ms` | `0.92–0.95 ms` | `18.5 MiB/s` | 1984 Amiga bouncing sphere, LUT `asin`/`cos`, floor grid |

## 9 Classic Scenes (`main/scenes.cpp`)

1. **`GLXGEARS`** — Faithful Brian Paul Mesa `glxgears.c` interlocking Red (20T) / Green (10T) / Blue (10T) 3D gears with analytical meshing phases (`-27°` / `-6.23°`), wrapped directional light, precomputed `2×2` ordered Bayer LUT (`124/252/124` effective levels), smooth inner bores/tips/valleys
2. **`UTAH TEAPOT`** — Lathe body + lid/knob + Bézier spout/handle with beveled spout rim & recessed dark mouth cap, exact 2D perspective backface culling, `GL_SMOOTH` Gouraud shading + 16-bit Z-buffer
3. **`CORNELL RT`** — Dual-core real-time ray-traced Cornell Box (`2×2` pixel blocks, even-aligned Core 0/1 split, unnormalized primary rays, multiplication-guarded wall tests, sqrt-free shadow occlusion, mirror + gold spheres)
4. **`TEX+BUMP CUBE`** — Perspective-correct `(u/z, v/z, 1/z)` rotating cube with exact perspective backface culling, dual-core pre-lit `64×64` tangent-space bump-mapped textures
5. **`STANFORD BUNNY`** — Official 1994 Stanford 3D Scanning Repository `bun_zipper.obj` (Garland-Heckbert QEM decimated to `536` verts / `1,049` tris in Flash `rodata`, `0` extra mesh SRAM), porcelain Gouraud shading
6. **`METABALLS`** — 4 orbiting liquid chrome SDF blobs on a tight-bbox `2×2` even-aligned grid reflecting a shared `64×64` studio Chrome MatCap
7. **`TORUS KNOT`** — 3D `(p=2, q=3)` trefoil knot built with a twist-free parallel-transport frame (`880` tris, shared mesh pool) using constant-slope `fill_tri_matcap_z` studio Chrome reflection
8. **`NEON TUNNEL`** — Receding Tron-style cyan/magenta perspective wireframe tunnel (ring vertices precomputed once/frame, touch-drag bends the tunnel!)
9. **`BOING BALL`** — 1984 Amiga red/white checkered bouncing sphere over purple wall & perspective floor grid with translucent shadow, zero per-pixel libm trig/floor

## Controls

- **`BtnA` (GPIO2)**: Previous scene (`←`)
- **`BtnB` (GPIO1)**: Next scene (`→`)
- **Touch drag**: Orbit 3D camera (`rotx` / `roty`)
- **Tap top edge (`y < 88`)**: Toggle `TE: OFF` (max FPS) / `TE: ON` (~59 Hz tear-free lock)

## Build & Flash (ESP-IDF v5.5+)

```bash
. /path/to/esp-idf/export.sh
idf.py -DIDF_TARGET=esp32s3 -p /dev/cu.usbmodemXXXX flash monitor
```
