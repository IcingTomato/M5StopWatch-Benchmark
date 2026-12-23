# M5-Benchmark

Bare-metal, zero-dependency OpenGL-style GPU/FPS benchmark suite for **M5Stack StopWatch** (ESP32-S3 + CO5300 468×466 QSPI AMOLED @ 80 MHz).

No `M5GFX`, `mooncake-ui`, `M5IOE1`, or `M5PM1` library dependencies — built solely on ESP-IDF v5.5+ native `spi_master`, `i2c_master`, `gpio`, `esp_timer`, `nvs_flash`, and dual-core FreeRTOS.

## Features

- **Bare-metal CO5300 QSPI driver** (`main/co5300_raw.cpp`):
  - `80 MHz` half-duplex 4-line QIO DMA (`SPI2_HOST`), 4-slot internal-SRAM strip ring (`4 × 468×34×2 B = 127 KB`, under ESP32-S3's `32,764 B` single-transfer DMA limit)
  - Round-screen horizontal strip trimming (`365,120 B/frame`, ~16.3% wire savings vs full rectangle)
  - `cs_ena_pretrans/posttrans = 4` (50 ns) + `GPIO_DRIVE_CAP_3` + boot-time full `480×480` GRAM clear
  - Cold-boot-safe `M5PM1` & `M5IOE1` (PY32) wake sequence using `REG_REV (0x02)` read retries + NVS boot black-box + TE alive self-check
  - GPIO38 TE rising-edge ISR (~59.1 Hz measured panel refresh) with toggleable VSync
- **Dual-core parallel rasterization** (`main/main.cpp`):
  - Core 0 & Core 1 concurrently render top/bottom halves of each strip while QSPI GDMA streams previously queued strips
  - Per-core strip-local 16-bit Z-buffers (`2 × 468×17×2 B = 31.8 KB` internal SRAM) for exact `GL_DEPTH_TEST`

## 4 Classic OpenGL Scenes (`main/scenes.cpp`)

1. **`GLXGEARS`** — Faithful Brian Paul Mesa `glxgears.c` interlocking Red (20T) / Green (10T) / Blue (10T) 3D gears, directional light `(5, 5, 10)`, backface culling, 16-bit Z-buffer (**verified: `509 frames in 5.0 s = 101.740 FPS`**, `35.42 MB/s`, `88.6%` of 40 MB/s theoretical QSPI ceiling)
2. **`UTAH TEAPOT`** — Lathe body + lid/knob + Bézier spout/handle (`844` triangles), smooth `GL_SMOOTH` Gouraud shading + metallic specular + 16-bit Z-buffer
3. **`CORNELL RT`** — Dual-core real-time ray-traced Cornell Box (`2×2` pixel pairs, red/green walls, ceiling area light, mirror chrome sphere + glossy gold sphere, 1-bounce reflections + hard shadows)
4. **`TEX+BUMP CUBE`** — 16-px subdivided perspective-correct `(u/z, v/z, 1/z)` textured rotating cube with tangent-space bump mapping + 16-bit Z-buffer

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
