#include "clay_engine.h"
#include "co5300_raw.h"

#include <driver/usb_serial_jtag.h>
#include <esp_log.h>
#include <esp_timer.h>
#include <freertos/FreeRTOS.h>
#include <freertos/task.h>
#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>

namespace {

constexpr const char* kTag = "SANKUAI_MOUSE";

raw_hw::Co5300Raw g_disp;
clay3d::ClayEngine g_engine;

enum class WorkerCmd : uint8_t {
    TransformVerts = 0,
    CullTris = 1,
    ScatterBins = 2,
    RenderSubStrip = 3,
};

struct SubJob {
    WorkerCmd cmd = WorkerCmd::RenderSubStrip;
    int v_start = 0, v_end = 0;
    int tile_idx = 0;
    int x0 = 0, y0 = 0, w = 0, h = 0, dst_stride = 0;
    uint16_t* dst = nullptr;
    const clay3d::FrameOverlay* ov = nullptr;
    int32_t elapsed_us = 0;
};

SubJob g_job_c1{};
std::atomic<uint32_t> g_job_seq{0};
std::atomic<uint32_t> g_job_done{0};
std::atomic<bool> g_worker_parked{false};
TaskHandle_t g_worker_task = nullptr;

// Lock-free hot-spin Core 1 worker (<0.2 us dispatch latency, zero FreeRTOS overhead while rendering!)
void IRAM_ATTR worker_task(void*) {
    uint32_t seen = 0;
    int idle_spins = 0;
    while (true) {
        const uint32_t seq = g_job_seq.load(std::memory_order_acquire);
        if (seq == seen) {
            if (idle_spins < 8000) {
                ++idle_spins;
                __asm__ __volatile__("nop");
            } else {
                g_worker_parked.store(true, std::memory_order_seq_cst);
                if (g_job_seq.load(std::memory_order_seq_cst) == seen) {
                    ulTaskNotifyTake(pdTRUE, pdMS_TO_TICKS(1));
                }
                g_worker_parked.store(false, std::memory_order_relaxed);
                idle_spins = 0;
            }
            continue;
        }
        idle_spins = 0;
        seen = seq;
        if (g_job_c1.cmd == WorkerCmd::TransformVerts) {
            g_engine.transformVertsRange(g_job_c1.v_start, g_job_c1.v_end);
        } else if (g_job_c1.cmd == WorkerCmd::CullTris) {
            g_engine.cullTrianglesInterleaved(1);
        } else if (g_job_c1.cmd == WorkerCmd::ScatterBins) {
            g_engine.scatterBinsWorker(1);
        } else {
            const int64_t t0 = esp_timer_get_time();
            g_engine.renderSubStrip(1, g_job_c1.tile_idx, g_job_c1.x0, g_job_c1.y0,
                                    g_job_c1.w, g_job_c1.h, g_job_c1.dst_stride, g_job_c1.dst, *g_job_c1.ov);
            g_job_c1.elapsed_us = static_cast<int32_t>(esp_timer_get_time() - t0);
        }
        g_job_done.store(seen, std::memory_order_release);
    }
}

static inline void IRAM_ATTR dispatch_c1(uint32_t& seq) {
    ++seq;
    g_job_seq.store(seq, std::memory_order_release);
    if (g_worker_parked.load(std::memory_order_seq_cst)) {
        xTaskNotifyGive(g_worker_task);
    }
}

static inline void IRAM_ATTR wait_c1(uint32_t seq) {
    while (g_job_done.load(std::memory_order_acquire) != seq) {
        __asm__ __volatile__("nop");
    }
}

// Benchmark state: classic Utah Teapot continuous 3D orbit (NO tap reaction, NO IMU!)
clay3d::AnimState g_anim{};
bool g_auto_spin = true;   // Continuous 3D turntable orbit like Utah Teapot benchmark!
bool g_te_sync = false;    // TE:OFF by default -> unthrottled max FPS!
bool g_show_hud = true;
float g_yaw_vel = 0.0f;
float g_pitch_vel = 0.0f;

// Telemetry
float g_fps = 0.0f;
int g_fps_frames = 0;
float g_fps_win_s = 0.0f;
clay3d::RenderStats g_rstats{};
uint32_t g_last_render_us = 0;
uint32_t g_last_wait_us = 0;

void refresh_model_hud(clay3d::FrameOverlay& ov) {
    std::snprintf(ov.title_text, sizeof(ov.title_text), "%s", g_engine.modelTitle());
    std::snprintf(ov.sub_text, sizeof(ov.sub_text), "%d TRIS  TE:%s",
                  g_engine.triCount(), g_te_sync ? "ON" : "OFF");
}

void print_stat() {
    std::printf(
        "STAT model=%d(%s) fps=%.1f prep_ms=%.2f render_ms=%.2f bg_ms=%.2f tri_ms=%.2f wait_ms=%.2f vis_tri=%d bins=%d "
        "yaw=%.1f pitch=%.1f spin=%d te=%d\n",
        static_cast<int>(g_engine.model()), g_engine.modelTitle(),
        static_cast<double>(g_fps),
        static_cast<double>(g_rstats.prep_us) * 0.001,
        static_cast<double>(g_last_render_us) * 0.001,
        static_cast<double>(g_rstats.bg_us) * 0.001,
        static_cast<double>(g_rstats.tri_us) * 0.001,
        static_cast<double>(g_last_wait_us) * 0.001,
        g_rstats.visible_tris, g_rstats.binned_entries,
        static_cast<double>(g_anim.yaw_rad * 57.2958f),
        static_cast<double>(g_anim.pitch_rad * 57.2958f),
        g_auto_spin ? 1 : 0, g_te_sync ? 1 : 0);
}

void handle_cmd(const char* line, clay3d::FrameOverlay& ov) {
    while (*line == ' ' || *line == '\t') ++line;
    if (!*line) return;
    int a = 0;
    float fy = 0.0f, fp = 0.0f;
    if (std::sscanf(line, "CMD ANGLE %f %f", &fy, &fp) == 2) {
        g_auto_spin = false;
        g_yaw_vel = 0.0f;
        g_pitch_vel = 0.0f;
        g_anim.yaw_rad = fy * 0.01745329f;
        g_anim.pitch_rad = fp * 0.01745329f;
        std::printf("ACK ANGLE %.1f %.1f\n", static_cast<double>(fy), static_cast<double>(fp));
    } else if (std::sscanf(line, "CMD MODEL %d", &a) == 1) {
        g_engine.setModel((a & 1) ? clay3d::BenchmarkModel::MilkFrog : clay3d::BenchmarkModel::SankuaiMouse);
        refresh_model_hud(ov);
        std::printf("ACK MODEL %d (%s)\n", static_cast<int>(g_engine.model()), g_engine.modelTitle());
    } else if (std::strcmp(line, "CMD MODEL") == 0) {
        const auto next = (g_engine.model() == clay3d::BenchmarkModel::SankuaiMouse)
            ? clay3d::BenchmarkModel::MilkFrog : clay3d::BenchmarkModel::SankuaiMouse;
        g_engine.setModel(next);
        refresh_model_hud(ov);
        std::printf("ACK MODEL %d (%s)\n", static_cast<int>(g_engine.model()), g_engine.modelTitle());
    } else if (std::sscanf(line, "CMD SPIN %d", &a) == 1) {
        g_auto_spin = (a != 0);
        std::printf("ACK SPIN %d\n", g_auto_spin ? 1 : 0);
    } else if (std::sscanf(line, "CMD TE %d", &a) == 1) {
        g_te_sync = (a != 0);
        refresh_model_hud(ov);
        std::printf("ACK TE %d\n", g_te_sync ? 1 : 0);
    } else if (std::sscanf(line, "CMD HUD %d", &a) == 1) {
        g_show_hud = (a != 0);
        std::printf("ACK HUD %d\n", g_show_hud ? 1 : 0);
    } else if (std::strcmp(line, "CMD ZERO") == 0) {
        g_anim.yaw_rad = 0.0f;
        g_anim.pitch_rad = 0.10f;
        g_yaw_vel = 0.0f;
        g_pitch_vel = 0.0f;
        std::printf("ACK ZERO\n");
    } else if (std::strcmp(line, "CMD STAT") == 0) {
        print_stat();
    } else {
        std::printf("ERR unknown: %s\n", line);
    }
}

void poll_serial(clay3d::FrameOverlay& ov) {
    static char buf[96];
    static size_t len = 0;
    uint8_t ch = 0;
    while (usb_serial_jtag_read_bytes(&ch, 1, 0) == 1) {
        if (ch == '\r' || ch == '\n') {
            if (len > 0) {
                buf[len] = '\0';
                handle_cmd(buf, ov);
                len = 0;
            }
        } else if (len + 1 < sizeof(buf)) {
            buf[len++] = static_cast<char>(ch);
        }
    }
}

} // namespace

extern "C" void app_main(void) {
    usb_serial_jtag_driver_config_t usb_cfg = USB_SERIAL_JTAG_DRIVER_CONFIG_DEFAULT();
    usb_serial_jtag_driver_install(&usb_cfg);

    ESP_LOGI(kTag, "=== Sankuai Mouse 3D Benchmark (Utah-Teapot Style, Pure AMOLED Black, 468x466) ===");
    if (!g_disp.init(80000000)) {
        ESP_LOGE(kTag, "CO5300 init failed");
        return;
    }
    if (!g_engine.init()) {
        ESP_LOGE(kTag, "ClayEngine init failed");
        return;
    }
    for (int i = 0; i < raw_hw::kNumStrips; ++i) {
        const raw_hw::StripGeom& sg = g_disp.strip(i);
        g_engine.setStripBounds(i, sg.x0, sg.w);
    }

    xTaskCreatePinnedToCore(worker_task, "clay_c1", 4096, nullptr, configMAX_PRIORITIES - 2, &g_worker_task, 1);

    const uint64_t t_boot_us = static_cast<uint64_t>(esp_timer_get_time());
    float prev_s = 0.0f;
    float last_log_s = 0.0f;
    uint64_t last_touch_us = 0;
    uint32_t job_seq = 0;
    raw_hw::TouchState last_touch{};

    bool prev_touch = false;
    float touch_drag_dist = 0.0f;

    clay3d::FrameOverlay ov{};
    refresh_model_hud(ov);
    std::snprintf(ov.fps_text, sizeof(ov.fps_text), "--.- FPS");

    while (true) {
        const uint64_t now_us = static_cast<uint64_t>(esp_timer_get_time());
        const float now_s = static_cast<float>(now_us - t_boot_us) * 1e-6f;
        const float dt = std::clamp((now_s > prev_s) ? (now_s - prev_s) : 0.010f, 0.001f, 0.08f);
        prev_s = now_s;

        poll_serial(ov);

        // Adaptive touch/button poll (60 Hz dragging, 20 Hz idle). Tapping does NOTHING!
        const uint64_t poll_interval = last_touch.pressed ? 16000u : 50000u;
        raw_hw::TouchState touch = last_touch;
        raw_hw::InputEvent ev = raw_hw::InputEvent::None;
        bool polled_touch = false;
        float touch_dt = dt;
        if (now_us - last_touch_us >= poll_interval) {
            touch_dt = std::clamp(static_cast<float>(now_us - last_touch_us) * 1e-6f, 0.010f, 0.08f);
            last_touch_us = now_us;
            ev = g_disp.pollInput(now_us, touch);
            last_touch = touch;
            polled_touch = true;
        } else {
            touch.dx = 0;
            touch.dy = 0;
        }

        if (ev == raw_hw::InputEvent::PrevScene) {
            // BtnA (Yellow Top-Left): one-click switch SANKUAI MOUSE <-> MILK FROG!
            const auto next = (g_engine.model() == clay3d::BenchmarkModel::SankuaiMouse)
                ? clay3d::BenchmarkModel::MilkFrog : clay3d::BenchmarkModel::SankuaiMouse;
            g_engine.setModel(next);
            refresh_model_hud(ov);
            ESP_LOGI(kTag, "Switched model -> %s (%d verts, %d tris)",
                     g_engine.modelTitle(), g_engine.vertCount(), g_engine.triCount());
        } else if (ev == raw_hw::InputEvent::NextScene) {
            // BtnB (Blue Top-Right): resume auto-spin if paused, else toggle TE:OFF <-> TE:ON
            if (!g_auto_spin) {
                g_auto_spin = true;
                g_yaw_vel = 0.0f;
                g_pitch_vel = 0.0f;
            } else {
                g_te_sync = !g_te_sync;
                refresh_model_hud(ov);
            }
        }

        // Touch drag orbits 3D camera freely; clicks/taps have ZERO reaction!
        if (touch.pressed) {
            if (!prev_touch) {
                touch_drag_dist = 0.0f;
            } else if (polled_touch) {
                const float dx = static_cast<float>(touch.dx);
                const float dy = static_cast<float>(touch.dy);
                touch_drag_dist += std::fabs(dx) + std::fabs(dy);
                if (touch_drag_dist > 10.0f) {
                    g_auto_spin = false;
                    g_anim.yaw_rad += dx * 0.011f;
                    g_anim.pitch_rad = std::clamp(g_anim.pitch_rad + dy * 0.008f, -0.60f, 0.78f);
                    g_yaw_vel = dx * 0.011f / touch_dt;
                    g_pitch_vel = dy * 0.008f / touch_dt;
                }
            }
        } else {
            if (g_auto_spin) {
                // Classic Utah Teapot benchmark continuous 360 deg turntable + subtle pitch wave!
                g_anim.yaw_rad += 0.90f * dt;
                const float target_pitch = 0.14f + 0.16f * std::sin(now_s * 0.55f);
                g_anim.pitch_rad += (target_pitch - g_anim.pitch_rad) * std::min(1.0f, 3.0f * dt);
            } else {
                g_anim.yaw_rad += g_yaw_vel * dt;
                g_anim.pitch_rad = std::clamp(g_anim.pitch_rad + g_pitch_vel * dt, -0.60f, 0.78f);
                const float damp = std::exp(-5.0f * dt);
                g_yaw_vel *= damp;
                g_pitch_vel *= damp;
            }
        }
        prev_touch = touch.pressed;

        // Dual-core parallel frame preparation (lock-free atomic dispatch!)
        g_engine.beginPrepare(g_anim);
        const int v_mid = g_engine.vertCount() / 2;
        g_job_c1.cmd = WorkerCmd::TransformVerts;
        g_job_c1.v_start = v_mid;
        g_job_c1.v_end = g_engine.vertCount();
        dispatch_c1(job_seq);
        g_engine.transformVertsRange(0, v_mid);
        wait_c1(job_seq);

        g_job_c1.cmd = WorkerCmd::CullTris;
        dispatch_c1(job_seq);
        g_engine.cullTrianglesInterleaved(0);
        wait_c1(job_seq);

        g_engine.prepareBinOffsets(g_rstats);
        g_job_c1.cmd = WorkerCmd::ScatterBins;
        dispatch_c1(job_seq);
        g_engine.scatterBinsWorker(0);
        wait_c1(job_seq);
        g_engine.finishPrepareTiming(g_rstats);

        ov.show_hud = g_show_hud;

        // Dual-core closed-loop per-strip 50/50 split + 4-slot 80 MHz QSPI DMA streaming!
        uint32_t wait_te_us = 0, wait_slot_us = 0;
        uint32_t bg_us_c0 = 0, tri_us_c0 = 0;
        const int64_t t_ren0 = esp_timer_get_time();
        g_disp.beginFrame(g_te_sync, wait_te_us);

        for (int i = 0; i < raw_hw::kNumStrips; ++i) {
            const raw_hw::StripGeom& sg = g_disp.strip(i);
            const int slot = g_disp.nextSlot();
            uint16_t* px = g_disp.acquireSlot(slot, wait_slot_us);

            const int split_x = g_engine.stripSplitX(i);
            const int w0 = std::clamp(split_x - sg.x0, 0, static_cast<int>(sg.w));
            const int w1 = sg.w - w0;

            g_job_c1.cmd = WorkerCmd::RenderSubStrip;
            g_job_c1.tile_idx = i * 2 + 1;
            g_job_c1.x0 = sg.x0 + w0;
            g_job_c1.y0 = sg.y0;
            g_job_c1.w = w1;
            g_job_c1.h = sg.h;
            g_job_c1.dst_stride = sg.w;
            g_job_c1.dst = px + w0;
            g_job_c1.ov = &ov;

            dispatch_c1(job_seq);
            const int64_t t_c0_0 = esp_timer_get_time();
            g_engine.renderSubStrip(0, i * 2, sg.x0, sg.y0, w0, sg.h, sg.w, px, ov, &bg_us_c0, &tri_us_c0);
            const int32_t c0_us = static_cast<int32_t>(esp_timer_get_time() - t_c0_0);
            wait_c1(job_seq);
            g_disp.submitStrip(slot, i);
            g_engine.updateStripSplit(i, c0_us, g_job_c1.elapsed_us);
        }

        g_rstats.bg_us = bg_us_c0;
        g_rstats.tri_us = tri_us_c0;
        g_last_wait_us = wait_slot_us;
        g_last_render_us = static_cast<uint32_t>(esp_timer_get_time() - t_ren0);

        ++g_fps_frames;
        if (now_s - g_fps_win_s >= 0.5f) {
            g_fps = static_cast<float>(g_fps_frames) / (now_s - g_fps_win_s);
            g_fps_frames = 0;
            g_fps_win_s = now_s;
            const int fps10 = static_cast<int>(g_fps * 10.0f + 0.5f);
            std::snprintf(ov.fps_text, sizeof(ov.fps_text), "%d.%d FPS", fps10 / 10, fps10 % 10);
        }
        if (now_s - last_log_s >= 1.0f) {
            last_log_s = now_s;
            print_stat();
        }
    }
}
