#include "co5300_raw.h"
#include "scenes.h"

#include <esp_heap_caps.h>
#include <esp_log.h>
#include <esp_timer.h>
#include <freertos/FreeRTOS.h>
#include <freertos/task.h>
#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdio>

namespace {

constexpr const char* kTag = "OPENGL_SUITE";

struct WorkerJob {
    const glx::OpenGlSuite* engine = nullptr;
    glx::SceneId scene = glx::SceneId::GlxGears;
    bool prep_mode = false;
    raw_hw::StripGeom geom{};
    int row_begin = 0;
    int row_end = 0;
    uint16_t* dst = nullptr;
    const glx::HudState* hud = nullptr;
};

WorkerJob g_job{};
std::atomic<uint32_t> g_job_seq{0};
std::atomic<uint32_t> g_job_done{0};
std::atomic<uint32_t> g_core1_us{0};
std::atomic<bool> g_worker_parked{false};
TaskHandle_t g_worker_task = nullptr;

void worker_entry(void*)
{
    uint32_t seen = 0;
    int idle_spins = 0;
    while (true) {
        const uint32_t seq = g_job_seq.load(std::memory_order_seq_cst);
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
        const int64_t t0 = esp_timer_get_time();
        if (g_job.prep_mode) {
            g_job.engine->prepParallelSlice(g_job.scene, 1);
        } else {
            g_job.engine->renderSlice(g_job.scene, 1, g_job.geom, g_job.row_begin, g_job.row_end, g_job.dst, *g_job.hud);
        }
        g_core1_us.fetch_add(static_cast<uint32_t>(esp_timer_get_time() - t0), std::memory_order_relaxed);
        g_job_done.store(seen, std::memory_order_release);
    }
}

} // namespace

extern "C" void app_main(void)
{
    ESP_LOGI(kTag, "=== M5StopWatch Bare-Metal OpenGL 9-in-1 Suite ===");
    ESP_LOGI(kTag, "Free internal SRAM before init: %u bytes",
             static_cast<unsigned>(heap_caps_get_free_size(MALLOC_CAP_INTERNAL | MALLOC_CAP_8BIT)));

    static raw_hw::Co5300Raw hw;
    if (!hw.init(80000000)) {
        ESP_LOGE(kTag, "Display initialization failed!");
        return;
    }

    static glx::OpenGlSuite engine;
    if (!engine.init()) {
        ESP_LOGE(kTag, "OpenGL suite init failed (out of internal SRAM)!");
        return;
    }

    ESP_LOGI(kTag, "Ready! SPI=%d Hz, frame=%u B, free internal SRAM=%u B (BtnA:Prev, BtnB:Next, TapTop:TE)",
             hw.actualSpiHz(), static_cast<unsigned>(hw.bytesPerFrame()),
             static_cast<unsigned>(heap_caps_get_free_size(MALLOC_CAP_INTERNAL | MALLOC_CAP_8BIT)));

    xTaskCreatePinnedToCore(worker_entry, "c1_glx", 4096, nullptr, configMAX_PRIORITIES - 2, &g_worker_task, 1);

    glx::SceneId scene = glx::SceneId::GlxGears;
    float rotx = 20.0f, roty = 30.0f, rotz = 0.0f;
    float orbit_t = 0.0f;
    bool user_rotated = false;
    bool te_enabled = false;

    uint64_t last_frame_us  = static_cast<uint64_t>(esp_timer_get_time());
    uint64_t win_1s_us      = last_frame_us;
    uint64_t win_5s_us      = last_frame_us;
    uint32_t win_1s_frames  = 0;
    uint32_t win_5s_frames  = 0;
    uint64_t win_1s_cpu_us  = 0;
    uint64_t win_1s_wait_us = 0;

    glx::HudState hud{};
    hud.scene_name = glx::sceneName(scene);
    hud.te_enabled = te_enabled;
    hud.refreshStrings(0, scene);

    raw_hw::TouchState touch{};

    while (true) {
        const uint64_t frame_start = static_cast<uint64_t>(esp_timer_get_time());
        const float dt = static_cast<float>(frame_start - last_frame_us) * 1e-6f;
        last_frame_us = frame_start;

        const auto ev = hw.pollInput(frame_start, touch);
        constexpr uint8_t count = static_cast<uint8_t>(glx::SceneId::Count);
#ifdef BENCH_AUTOSWEEP
        static uint64_t sweep_t = 0;
        if (sweep_t == 0) sweep_t = frame_start;
        if (frame_start - sweep_t >= 3500000ULL) {
            sweep_t = frame_start;
            scene = static_cast<glx::SceneId>((static_cast<uint8_t>(scene) + 1) % count);
            hud.scene_name = glx::sceneName(scene);
            hud.refreshStrings(engine.metricValue(scene), scene);
            user_rotated = false;
            rotx = 20.0f; roty = 30.0f; rotz = 0.0f;
            win_1s_us = frame_start; win_1s_frames = 0; win_1s_cpu_us = 0; win_1s_wait_us = 0;
            win_5s_us = frame_start; win_5s_frames = 0;
            g_core1_us.store(0, std::memory_order_relaxed);
            ESP_LOGI(kTag, "[SWEEP] -> %s", hud.scene_name);
        }
#endif
        if (ev == raw_hw::InputEvent::PrevScene) {
            scene = static_cast<glx::SceneId>((static_cast<uint8_t>(scene) + count - 1) % count);
            hud.scene_name = glx::sceneName(scene);
            hud.refreshStrings(engine.metricValue(scene), scene);
            user_rotated = false;
            rotx = 20.0f; roty = 30.0f; rotz = 0.0f;
            win_5s_us = frame_start; win_5s_frames = 0;
            ESP_LOGI(kTag, "<- Prev scene: %s", hud.scene_name);
        } else if (ev == raw_hw::InputEvent::NextScene) {
            scene = static_cast<glx::SceneId>((static_cast<uint8_t>(scene) + 1) % count);
            hud.scene_name = glx::sceneName(scene);
            hud.refreshStrings(engine.metricValue(scene), scene);
            user_rotated = false;
            rotx = 20.0f; roty = 30.0f; rotz = 0.0f;
            win_5s_us = frame_start; win_5s_frames = 0;
            ESP_LOGI(kTag, "-> Next scene: %s", hud.scene_name);
        } else if (ev == raw_hw::InputEvent::ToggleTe) {
            te_enabled = !te_enabled;
            hud.te_enabled = te_enabled;
            hud.refreshStrings(engine.metricValue(scene), scene);
            ESP_LOGI(kTag, "TE sync -> %s", te_enabled ? "ON" : "OFF");
        }

        if (touch.pressed && (touch.dx != 0 || touch.dy != 0)) {
            roty += touch.dx * 0.45f;
            rotx += touch.dy * 0.45f;
            rotx = std::clamp(rotx, -75.0f, 75.0f);
            user_rotated = true;
        } else if (!user_rotated) {
            orbit_t += std::clamp(dt, 0.001f, 0.05f);
            rotx = 20.0f + std::sin(orbit_t * 0.55f) * 14.0f;
            roty = 30.0f + std::sin(orbit_t * 0.72f) * 26.0f;
        }

        uint32_t wait_te_us = 0, dma_wait_us = 0;
        hw.beginFrame(te_enabled, wait_te_us);

        const int64_t t_prep = esp_timer_get_time();
        engine.prepareFrame(scene, dt, rotx, roty, rotz);
        if (engine.needsParallelPrep(scene)) {
            g_job.engine = &engine;
            g_job.scene = scene;
            g_job.prep_mode = true;
            const uint32_t seq = g_job_seq.fetch_add(1, std::memory_order_seq_cst) + 1;
            if (g_worker_parked.load(std::memory_order_seq_cst)) xTaskNotifyGive(g_worker_task);
            engine.prepParallelSlice(scene, 0);
            while (g_job_done.load(std::memory_order_acquire) != seq) {
                __asm__ __volatile__("nop");
            }
        }
        uint64_t cpu_us = static_cast<uint64_t>(esp_timer_get_time() - t_prep);

        for (int s = 0; s < raw_hw::kNumStrips; ++s) {
            const int slot = hw.nextSlot();
            uint16_t* dst = hw.acquireSlot(slot, dma_wait_us);
            const auto& g = hw.strip(s);
            // Keep 2x2 ray/field scenes even-aligned (16 vs 18) so Core 1 never re-traces an odd row!
            const int mid = (scene == glx::SceneId::CornellRt || scene == glx::SceneId::Metaballs)
                ? ((g.h / 2) & ~1) : (g.h / 2);

            const int64_t t_rast = esp_timer_get_time();
            if (mid > 0) {
                g_job.engine = &engine;
                g_job.scene = scene;
                g_job.prep_mode = false;
                g_job.geom = g;
                g_job.row_begin = mid;
                g_job.row_end = g.h;
                g_job.dst = dst;
                g_job.hud = &hud;
                const uint32_t seq = g_job_seq.fetch_add(1, std::memory_order_seq_cst) + 1;
                if (g_worker_parked.load(std::memory_order_seq_cst)) xTaskNotifyGive(g_worker_task);

                engine.renderSlice(scene, 0, g, 0, mid, dst, hud);

                while (g_job_done.load(std::memory_order_acquire) != seq) {
                    __asm__ __volatile__("nop");
                }
            } else {
                engine.renderSlice(scene, 0, g, 0, g.h, dst, hud);
            }
            cpu_us += static_cast<uint64_t>(esp_timer_get_time() - t_rast);

            hw.submitStrip(slot, s);
        }

        const uint64_t frame_end = static_cast<uint64_t>(esp_timer_get_time());
        const uint32_t frame_us = static_cast<uint32_t>(frame_end - frame_start);

        hud.history_us[hud.history_head] = static_cast<uint16_t>(std::min<uint32_t>(frame_us, 65000));
        hud.history_head = static_cast<uint8_t>((hud.history_head + 1) % 48);

        ++win_1s_frames;
        ++win_5s_frames;
        win_1s_cpu_us += cpu_us;
        win_1s_wait_us += wait_te_us + dma_wait_us;

        const uint64_t span1 = frame_end - win_1s_us;
        if (span1 >= 1000000ULL) {
            const float fps = 1000000.0f * static_cast<float>(win_1s_frames) / static_cast<float>(span1);
            const float avg_cpu_ms = static_cast<float>(win_1s_cpu_us) / (1000.0f * win_1s_frames);
            const float c1_ms = static_cast<float>(g_core1_us.exchange(0, std::memory_order_relaxed)) / (1000.0f * win_1s_frames);
            const float wait_ms = static_cast<float>(win_1s_wait_us) / (1000.0f * win_1s_frames);
            const float bw = (fps * static_cast<float>(hw.bytesPerFrame())) / (1024.0f * 1024.0f);
            const float te_hz = hw.sampleTeHz();

            hud.fps = fps;
            hud.refreshStrings(engine.metricValue(scene), scene);

            std::printf("GLX scene=%s te=%s fps=%.1f cpu=%.2fms c1=%.2fms wait=%.2fms bw=%.2fMB/s te_hz=%.2f\n",
                        hud.scene_name, te_enabled ? "ON" : "OFF",
                        fps, avg_cpu_ms, c1_ms, wait_ms, bw, te_hz);

            win_1s_us = frame_end;
            win_1s_frames = 0;
            win_1s_cpu_us = 0;
            win_1s_wait_us = 0;
        }

        const uint64_t span5 = frame_end - win_5s_us;
        if (span5 >= 5000000ULL) {
            const double sec = static_cast<double>(span5) * 1e-6;
            std::printf("[%s] %u frames in %.1f seconds = %.3f FPS\n",
                        hud.scene_name, static_cast<unsigned>(win_5s_frames), sec, win_5s_frames / sec);
            win_5s_us = frame_end;
            win_5s_frames = 0;
        }
    }
}
