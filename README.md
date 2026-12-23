# M5-Benchmark

Bare-metal, zero-dependency OpenGL-style GPU/FPS benchmark suite for **M5Stack StopWatch** (ESP32-S3 + CO5300 468×466 QSPI AMOLED @ 80 MHz).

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

| Scene | Baseline | Final | Speedup | CPU (C0 / C1) | Wait | Wire Throughput |
|---|---:|---:|---:|---:|---:|---:|
| **`GLXGEARS`** | `101.7–101.8 FPS` | **`101.8–101.9 FPS`** | SPI-bound | `5.65–5.89 ms` / `4.19–4.37 ms` | `3.16–3.42 ms` | **`35.48 MiB/s`** (`93.0%` of 40 MB/s) |
| **`UTAH TEAPOT`** | `74.2–74.6 FPS` | **`99.3–99.6 FPS`** | **`+33.8%`** | `6.79–7.14 ms` / `4.35–4.86 ms` | `2.11–2.42 ms` | **`34.68 MiB/s`** (`90.9%` of 40 MB/s) |
| **`CORNELL RT`** | `4.2 FPS` | **`12.1–12.2 FPS`** | **`2.90×`** | `79.70–80.03 ms` / `78.52–78.57 ms` | `0.10 ms` | `4.23 MiB/s` (CPU-bound `2×2` RT) |
| **`TEX+BUMP CUBE`** | `61.8–66.0 FPS` | **`100.7–101.8 FPS`** | **`+60%`** | `4.95–5.39 ms` / `3.94–4.37 ms` | `3.67–4.07 ms` | **`35.46 MiB/s`** (`92.9%` of 40 MB/s) |

## 4 Classic OpenGL Scenes (`main/scenes.cpp`)

1. **`GLXGEARS`** — Faithful Brian Paul Mesa `glxgears.c` interlocking Red (20T) / Green (10T) / Blue (10T) 3D gears, directional light `(5, 5, 10)`, backface culling, constant-slope 16-bit Z-buffer
2. **`UTAH TEAPOT`** — Lathe body + lid/knob + Bézier spout/handle (`~330–370` visible front-facing triangles), exact 2D perspective backface culling, consistent outward normals, true `GL_SMOOTH` Gouraud shading with constant planar `dz/dx` & `ds/dx` + 16-bit Z-buffer
3. **`CORNELL RT`** — Dual-core real-time ray-traced Cornell Box (`2×2` pixel blocks, even-aligned Core 0/1 split, unnormalized primary rays with per-row hoisted floor/ceiling planes, multiplication-guarded wall tests, sqrt-free algebraic shadow occlusion, chrome mirror + glossy gold spheres, 1-bounce reflections + hard shadows)
4. **`TEX+BUMP CUBE`** — Perspective-correct `(u/z, v/z, 1/z)` rotating cube with exact perspective backface culling, dual-core pre-lit `64×64` tangent-space bump-mapped textures (single 32-bit `0x07E0F81F` RGB565 scale per texel), and reused reciprocal endpoints across 32-px affine chunks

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
