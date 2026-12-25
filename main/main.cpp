#include "clay_engine.h"
#include "co5300_raw.h"
#include "imu_tilt.h"

#include <driver/usb_serial_jtag.h>
#include <esp_log.h>
#include <esp_timer.h>
#include <freertos/FreeRTOS.h>
#include <freertos/semphr.h>
#include <freertos/task.h>
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>

namespace {

constexpr const char* kTag = "YDOG3D";
constexpr int kMaxHearts = 8;

raw_hw::Co5300Raw g_disp;
imu_tilt::ImuTilt g_imu;
clay3d::ClayEngine g_engine;

TaskHandle_t g_main_task = nullptr;
TaskHandle_t g_worker_task = nullptr;

enum class WorkerCmd : uint8_t {
    TransformVerts = 0,
    CullTris = 1,
    RenderSubStrip = 2,
};

struct SubJob {
    WorkerCmd cmd = WorkerCmd::RenderSubStrip;
    int v_start = 0, v_end = 0;
    int tile_idx = 0;
    int x0 = 0, y0 = 0, w = 0, h = 0, dst_stride = 0;
    uint16_t* dst = nullptr;
    clay3d::FrameOverlay ov{};
};

SubJob g_job_c1{};

void IRAM_ATTR worker_task(void*) {
    while (true) {
        ulTaskNotifyTake(pdTRUE, portMAX_DELAY);
        if (g_job_c1.cmd == WorkerCmd::TransformVerts) {
            g_engine.transformVertsRange(g_job_c1.v_start, g_job_c1.v_end);
        } else if (g_job_c1.cmd == WorkerCmd::CullTris) {
            g_engine.cullTrianglesRange(1, g_job_c1.v_start, g_job_c1.v_end);
        } else {
            g_engine.renderSubStrip(1, g_job_c1.tile_idx, g_job_c1.x0, g_job_c1.y0,
                                    g_job_c1.w, g_job_c1.h, g_job_c1.dst_stride, g_job_c1.dst, g_job_c1.ov);
        }
        xTaskNotifyGive(g_main_task);
    }
}

// Interactive state
clay3d::AnimState g_anim{};
clay3d::HeartParticle g_hearts[kMaxHearts]{};
bool g_auto_spin = false; // Default: hero 3/4 clay showcase matching user's photo! Drag or BtnA to spin 360!
bool g_gyro_on = true;
bool g_show_hud = true;
float g_yaw_vel = 0.0f;
float g_pitch_vel = 0.0f;
float g_banner_until_s = 3.0f;
char g_banner_txt[40] = "YELLOW DOG 3D";

// Stats
float g_fps = 0.0f;
int g_fps_frames = 0;
float g_fps_win_s = 0.0f;
clay3d::RenderStats g_rstats{};
uint32_t g_last_render_us = 0;
uint32_t g_last_wait_us = 0;
imu_tilt::Sample g_imu_sample{};

const char* backdrop_name(clay3d::Backdrop b) {
    switch (b) {
        case clay3d::Backdrop::StudioBright: return "STUDIO";
        case clay3d::Backdrop::OledSpotlight: return "SPOTLIGHT";
        default: return "COZY ROOM";
    }
}

void trigger_pet(float now_s) {
    g_anim.pet_pulse = 1.0f;
    static uint32_t rng = 0x1234567u;
    auto randf = [&]() {
        rng = rng * 1664525u + 1013904223u;
        return static_cast<float>((rng >> 8) & 0xFFFFu) / 65535.0f;
    };
    for (int i = 0; i < kMaxHearts; ++i) {
        g_hearts[i].x = 234.0f + (randf() - 0.5f) * 140.0f;
        g_hearts[i].y = 185.0f + (randf() - 0.5f) * 70.0f;
        g_hearts[i].vx = (randf() - 0.5f) * 48.0f;
        g_hearts[i].vy = -65.0f - randf() * 55.0f;
        g_hearts[i].life = 0.85f + randf() * 0.35f;
    }
    std::snprintf(g_banner_txt, sizeof(g_banner_txt), "GOOD BOY");
    g_banner_until_s = now_s + 1.6f;
}

void print_stat() {
    std::printf(
        "STAT fps=%.1f prep_ms=%.2f render_ms=%.2f bg_ms=%.2f tri_ms=%.2f wait_ms=%.2f vis_tri=%d bins=%d "
        "yaw=%.1f pitch=%.1f spin=%d bg=%s gyro=%d tilt=%.2f,%.2f\n",
        static_cast<double>(g_fps),
        static_cast<double>(g_rstats.prep_us) * 0.001,
        static_cast<double>(g_last_render_us) * 0.001,
        static_cast<double>(g_rstats.bg_us) * 0.001,
        static_cast<double>(g_rstats.tri_us) * 0.001,
        static_cast<double>(g_last_wait_us) * 0.001,
        g_rstats.visible_tris, g_rstats.binned_entries,
        static_cast<double>(g_anim.yaw_rad * 57.2958f),
        static_cast<double>(g_anim.pitch_rad * 57.2958f),
        g_auto_spin ? 1 : 0, backdrop_name(g_anim.backdrop),
        g_gyro_on ? 1 : 0,
        static_cast<double>(g_anim.gyro_yaw), static_cast<double>(g_anim.gyro_pitch));
}

void handle_cmd(const char* line, float now_s) {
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
    } else if (std::sscanf(line, "CMD SPIN %d", &a) == 1) {
        g_auto_spin = (a != 0);
        std::snprintf(g_banner_txt, sizeof(g_banner_txt), g_auto_spin ? "360 SPIN" : "3/4 POSE");
        g_banner_until_s = now_s + 2.0f;
        std::printf("ACK SPIN %d\n", g_auto_spin ? 1 : 0);
    } else if (std::sscanf(line, "CMD BG %d", &a) == 1) {
        g_anim.backdrop = static_cast<clay3d::Backdrop>(((a % 3) + 3) % 3);
        std::snprintf(g_banner_txt, sizeof(g_banner_txt), "%s", backdrop_name(g_anim.backdrop));
        g_banner_until_s = now_s + 2.0f;
        std::printf("ACK BG %s\n", backdrop_name(g_anim.backdrop));
    } else if (std::strcmp(line, "CMD PET") == 0) {
        trigger_pet(now_s);
        std::printf("ACK PET\n");
    } else if (std::sscanf(line, "CMD GYRO %d", &a) == 1) {
        g_gyro_on = (a != 0);
        std::printf("ACK GYRO %d\n", g_gyro_on ? 1 : 0);
    } else if (std::sscanf(line, "CMD HUD %d", &a) == 1) {
        g_show_hud = (a != 0);
        std::printf("ACK HUD %d\n", g_show_hud ? 1 : 0);
    } else if (std::strcmp(line, "CMD ZERO") == 0) {
        g_imu.recalibrate();
        g_anim.yaw_rad = 0.0f;
        g_anim.pitch_rad = 0.06f;
        std::printf("ACK ZERO\n");
    } else if (std::strcmp(line, "CMD STAT") == 0) {
        print_stat();
    } else {
        std::printf("ERR unknown: %s\n", line);
    }
}

void poll_serial(float now_s) {
    static char buf[96];
    static size_t len = 0;
    uint8_t ch = 0;
    while (usb_serial_jtag_read_bytes(&ch, 1, 0) == 1) {
        if (ch == '\r' || ch == '\n') {
            if (len > 0) {
                buf[len] = '\0';
                handle_cmd(buf, now_s);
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

    ESP_LOGI(kTag, "Starting 100%% Original Yellow Dog 3D Clay Engine on M5StopWatch (468x466 AMOLED)");
    if (!g_disp.init(80000000)) {
        ESP_LOGE(kTag, "CO5300 init failed");
        return;
    }
    g_imu.init(g_disp.i2cBus());
    if (!g_engine.init()) {
        ESP_LOGE(kTag, "ClayEngine init failed");
        return;
    }

    g_main_task = xTaskGetCurrentTaskHandle();
    xTaskCreatePinnedToCore(worker_task, "clay_c1", 6144, nullptr, 5, &g_worker_task, 1);

    const uint64_t t_boot_us = static_cast<uint64_t>(esp_timer_get_time());
    float prev_s = 0.0f;
    float last_log_s = 0.0f;
    uint64_t last_touch_us = 0;
    uint64_t last_imu_us = 0;
    raw_hw::TouchState last_touch{};

    bool prev_touch = false;
    int16_t touch_start_x = 0, touch_start_y = 0;
    float touch_drag_dist = 0.0f;

    clay3d::FrameOverlay ov{};
    std::snprintf(ov.fps_text, sizeof(ov.fps_text), "-- FPS");
    ov.hearts = g_hearts;
    ov.heart_count = kMaxHearts;

    while (true) {
        const uint64_t now_us = static_cast<uint64_t>(esp_timer_get_time());
        const float now_s = static_cast<float>(now_us - t_boot_us) * 1e-6f;
        const float dt = std::clamp((now_s > prev_s) ? (now_s - prev_s) : 0.016f, 0.002f, 0.08f);
        prev_s = now_s;

        poll_serial(now_s);

        // Time-paced non-overlapping 40 Hz I2C reads: max 1 sensor per frame, 0 I2C on 60%+ of frames at 70+ FPS!
        raw_hw::TouchState touch = last_touch;
        raw_hw::InputEvent ev = raw_hw::InputEvent::None;
        bool polled_touch = false;
        float touch_dt = dt;
        if (now_us - last_touch_us >= 25000u) {
            touch_dt = std::clamp(static_cast<float>(now_us - last_touch_us) * 1e-6f, 0.010f, 0.08f);
            last_touch_us = now_us;
            ev = g_disp.pollInput(now_us, touch);
            last_touch = touch;
            polled_touch = true;
        } else {
            touch.dx = 0;
            touch.dy = 0;
            if (now_us - last_imu_us >= 25000u) {
                const float imu_dt = std::clamp(static_cast<float>(now_us - last_imu_us) * 1e-6f, 0.010f, 0.08f);
                last_imu_us = now_us;
                g_imu_sample = g_imu.update(imu_dt);
            }
        }
        if (ev == raw_hw::InputEvent::PrevScene) {
            // BtnA: toggle 360 turntable spin vs crisp front pose
            g_auto_spin = !g_auto_spin;
            if (!g_auto_spin) {
                g_anim.yaw_rad = 0.0f;
                g_anim.pitch_rad = 0.06f;
                g_yaw_vel = 0.0f;
                g_pitch_vel = 0.0f;
            }
            std::snprintf(g_banner_txt, sizeof(g_banner_txt), g_auto_spin ? "360 SPIN" : "FRONT POSE");
            g_banner_until_s = now_s + 2.2f;
        } else if (ev == raw_hw::InputEvent::NextScene) {
            // BtnB: cycle Studio Bright -> OLED Spotlight -> Cozy Pastel Room
            const int next_bg = (static_cast<int>(g_anim.backdrop) + 1) % 3;
            g_anim.backdrop = static_cast<clay3d::Backdrop>(next_bg);
            std::snprintf(g_banner_txt, sizeof(g_banner_txt), "%s", backdrop_name(g_anim.backdrop));
            g_banner_until_s = now_s + 2.2f;
        }

        if (touch.pressed) {
            if (!prev_touch) {
                touch_start_x = touch.x;
                touch_start_y = touch.y;
                touch_drag_dist = 0.0f;
            } else if (polled_touch) {
                const float dx = static_cast<float>(touch.dx);
                const float dy = static_cast<float>(touch.dy);
                touch_drag_dist += std::fabs(dx) + std::fabs(dy);
                if (touch_drag_dist > 10.0f) {
                    g_auto_spin = false;
                    g_anim.yaw_rad += dx * 0.011f;
                    g_anim.pitch_rad = std::clamp(g_anim.pitch_rad + dy * 0.008f, -0.55f, 0.72f);
                    g_yaw_vel = dx * 0.011f / touch_dt;
                    g_pitch_vel = dy * 0.008f / touch_dt;
                }
            }
            // Eyes curiously follow your finger!
            g_anim.gaze_x = std::clamp((touch.x - 234.0f) / 140.0f, -1.0f, 1.0f);
            g_anim.gaze_y = std::clamp((200.0f - touch.y) / 140.0f, -1.0f, 1.0f);
        } else {
            if (prev_touch && touch_drag_dist <= 16.0f) {
                // Quick tap -> pet the yellow dog!
                (void)touch_start_x;
                (void)touch_start_y;
                trigger_pet(now_s);
            }
            if (g_auto_spin) {
                g_anim.yaw_rad += 0.65f * dt;
                g_anim.pitch_rad += (0.14f - g_anim.pitch_rad) * 2.5f * dt;
            } else {
                // Buttery coasting inertia after touch spin
                g_anim.yaw_rad += g_yaw_vel * dt;
                g_anim.pitch_rad = std::clamp(g_anim.pitch_rad + g_pitch_vel * dt, -0.55f, 0.72f);
                const float damp = std::exp(-5.0f * dt);
                g_yaw_vel *= damp;
                g_pitch_vel *= damp;
            }
        }
        prev_touch = touch.pressed;

        // Smoothly apply latest BMI270 sample (updated at 40 Hz above)
        if (g_gyro_on && g_imu_sample.ok) {
            g_anim.gyro_yaw = g_imu_sample.yaw_norm;
            g_anim.gyro_pitch = g_imu_sample.pitch_norm;
            g_anim.gyro_vel = (g_imu_sample.gy_dps + g_imu_sample.gz_dps * 0.5f) * 0.02f;
            if (!touch.pressed) {
                // Pupils glance gently toward tilt direction!
                g_anim.gaze_x += (g_imu_sample.yaw_norm * 0.75f - g_anim.gaze_x) * 0.15f;
                g_anim.gaze_y += (-g_imu_sample.pitch_norm * 0.60f - g_anim.gaze_y) * 0.15f;
            }
        } else {
            g_anim.gyro_yaw = 0.0f;
            g_anim.gyro_pitch = 0.0f;
            g_anim.gyro_vel = 0.0f;
            if (!touch.pressed) {
                g_anim.gaze_x += (std::sin(now_s * 0.7f) * 0.35f - g_anim.gaze_x) * 0.06f;
                g_anim.gaze_y += (0.0f - g_anim.gaze_y) * 0.08f;
            }
        }

        // Advance pet bounce & floating heart particles
        g_anim.time_s = now_s;
        if (g_anim.pet_pulse > 0.0f) {
            g_anim.pet_pulse = std::max(0.0f, g_anim.pet_pulse - dt * 1.15f);
        }
        for (int i = 0; i < kMaxHearts; ++i) {
            if (g_hearts[i].life > 0.0f) {
                g_hearts[i].x += g_hearts[i].vx * dt;
                g_hearts[i].y += g_hearts[i].vy * dt;
                g_hearts[i].vy += 20.0f * dt;
                g_hearts[i].life -= dt * 0.95f;
            }
        }

        // Core 0 + Core 1: parallel vertex transform AND parallel triangle cull/count!
        g_engine.beginPrepare(g_anim);
        const int v_mid = g_engine.vertCount() / 2;
        g_job_c1.cmd = WorkerCmd::TransformVerts;
        g_job_c1.v_start = v_mid;
        g_job_c1.v_end = g_engine.vertCount();
        xTaskNotifyGive(g_worker_task);
        g_engine.transformVertsRange(0, v_mid);
        ulTaskNotifyTake(pdTRUE, portMAX_DELAY);
        g_engine.computeDynamicSplitX();

        const int t_mid = g_engine.triCount() / 2;
        g_job_c1.cmd = WorkerCmd::CullTris;
        g_job_c1.v_start = t_mid;
        g_job_c1.v_end = g_engine.triCount();
        xTaskNotifyGive(g_worker_task);
        g_engine.cullTrianglesRange(0, 0, t_mid);
        ulTaskNotifyTake(pdTRUE, portMAX_DELAY);
        g_engine.finishBinning(g_rstats);

        ov.show_hud = g_show_hud;
        ov.show_banner = (now_s < g_banner_until_s);
        std::strncpy(ov.banner_text, g_banner_txt, sizeof(ov.banner_text) - 1);
        ov.banner_text[sizeof(ov.banner_text) - 1] = '\0';

        // Core 0 & Core 1: split every circular strip into 2 exact sub-strips & stream to CO5300 QSPI DMA!
        uint32_t wait_te_us = 0, wait_slot_us = 0;
        uint32_t bg_us_c0 = 0, tri_us_c0 = 0;
        const int64_t t_ren0 = esp_timer_get_time();
        g_disp.beginFrame(false, wait_te_us);

        const int split_x = g_engine.splitX();
        for (int i = 0; i < raw_hw::kNumStrips; ++i) {
            const raw_hw::StripGeom& sg = g_disp.strip(i);
            const int slot = g_disp.nextSlot();
            uint16_t* px = g_disp.acquireSlot(slot, wait_slot_us);

            // Split dynamically at mesh screen-X centroid -> 50/50 load balance across ALL 360 deg angles!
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
            g_job_c1.ov = ov;

            xTaskNotifyGive(g_worker_task);
            g_engine.renderSubStrip(0, i * 2, sg.x0, sg.y0, w0, sg.h, sg.w, px, ov, &bg_us_c0, &tri_us_c0);
            ulTaskNotifyTake(pdTRUE, portMAX_DELAY);
            g_disp.submitStrip(slot, i);
        }

        g_rstats.bg_us = bg_us_c0;
        g_rstats.tri_us = tri_us_c0;
        g_last_wait_us = wait_slot_us;
        g_last_render_us = static_cast<uint32_t>(esp_timer_get_time() - t_ren0);

        // Update FPS twice per second.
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
