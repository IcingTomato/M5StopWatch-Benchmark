#include "clay_engine.h"
#include "co5300_raw.h"
#include "dog_mesh.h"

#include <esp_attr.h>
#include <esp_heap_caps.h>
#include <esp_log.h>
#include <esp_timer.h>
#include <algorithm>
#include <cmath>
#include <cstring>

namespace clay3d {

namespace {

constexpr const char* kTag = "CLAY3D";
constexpr int kScreenW = raw_hw::kScreenW; // 468
constexpr int kScreenH = raw_hw::kScreenH; // 466
constexpr int kStripH = raw_hw::kStripH;   // 34
constexpr int kNumStrips = raw_hw::kNumStrips; // 14
constexpr int kMaxBinEntries = 4608;
constexpr int kMatSize = 32;
constexpr int kAoLevels = 8;

struct Vec3 { float x, y, z; };

static inline float clampf(float v, float lo, float hi) { return v < lo ? lo : (v > hi ? hi : v); }
static inline int clampi(int v, int lo, int hi) { return v < lo ? lo : (v > hi ? hi : v); }

// Fast exact inline ceil(v - 0.5f) for v in [-1000..+1000] (zero libm ceilf() call!)
static inline int fast_ceil_m05(float v) {
    return static_cast<int>(v + 1024.4999f) - 1024;
}

static inline Vec3 norm3(Vec3 v) {
    const float l2 = v.x * v.x + v.y * v.y + v.z * v.z;
    if (l2 < 1e-12f) return {0.0f, 0.0f, 1.0f};
    const float inv = 1.0f / std::sqrt(l2);
    return {v.x * inv, v.y * inv, v.z * inv};
}
static inline float dot3(Vec3 a, Vec3 b) { return a.x * b.x + a.y * b.y + a.z * b.z; }

static inline uint16_t pack565(int r, int g, int b) {
    r = clampi(r, 0, 255);
    g = clampi(g, 0, 255);
    b = clampi(b, 0, 255);
    return static_cast<uint16_t>(((r & 0xF8) << 8) | ((g & 0xFC) << 3) | (b >> 3));
}

static inline uint16_t bswap16(uint16_t c) {
    return static_cast<uint16_t>((c >> 8) | (c << 8));
}

struct Glyph5x7 { char ch; uint8_t col[5]; };

constexpr Glyph5x7 kFont5x7[] = {
    {' ', {0x00,0x00,0x00,0x00,0x00}},
    {'.', {0x00,0x60,0x60,0x00,0x00}},
    {'-', {0x08,0x08,0x08,0x08,0x08}},
    {'/', {0x20,0x10,0x08,0x04,0x02}},
    {'|', {0x00,0x00,0x7F,0x00,0x00}},
    {'0', {0x3E,0x51,0x49,0x45,0x3E}},
    {'1', {0x00,0x42,0x7F,0x40,0x00}},
    {'2', {0x42,0x61,0x51,0x49,0x46}},
    {'3', {0x21,0x41,0x45,0x4B,0x31}},
    {'4', {0x18,0x14,0x12,0x7F,0x10}},
    {'5', {0x27,0x45,0x45,0x45,0x39}},
    {'6', {0x3C,0x4A,0x49,0x49,0x30}},
    {'7', {0x01,0x71,0x09,0x05,0x03}},
    {'8', {0x36,0x49,0x49,0x49,0x36}},
    {'9', {0x06,0x49,0x49,0x29,0x1E}},
    {'A', {0x7E,0x11,0x11,0x11,0x7E}},
    {'B', {0x7F,0x49,0x49,0x49,0x36}},
    {'C', {0x3E,0x41,0x41,0x41,0x22}},
    {'D', {0x7F,0x41,0x41,0x22,0x1C}},
    {'E', {0x7F,0x49,0x49,0x49,0x41}},
    {'F', {0x7F,0x09,0x09,0x09,0x01}},
    {'G', {0x3E,0x41,0x49,0x49,0x7A}},
    {'H', {0x7F,0x08,0x08,0x08,0x7F}},
    {'I', {0x00,0x41,0x7F,0x41,0x00}},
    {'L', {0x7F,0x40,0x40,0x40,0x40}},
    {'M', {0x7F,0x02,0x0C,0x02,0x7F}},
    {'N', {0x7F,0x04,0x08,0x10,0x7F}},
    {'O', {0x3E,0x41,0x41,0x41,0x3E}},
    {'P', {0x7F,0x09,0x09,0x09,0x06}},
    {'R', {0x7F,0x09,0x19,0x29,0x46}},
    {'S', {0x46,0x49,0x49,0x49,0x31}},
    {'T', {0x01,0x01,0x7F,0x01,0x01}},
    {'U', {0x3F,0x40,0x40,0x40,0x3F}},
    {'W', {0x3F,0x40,0x38,0x40,0x3F}},
    {'Y', {0x07,0x08,0x70,0x08,0x07}},
    {'Z', {0x61,0x51,0x49,0x45,0x43}},
};

const uint8_t* find_glyph(char c) {
    if (c >= 'a' && c <= 'z') c = static_cast<char>(c - 'a' + 'A');
    for (const auto& g : kFont5x7) {
        if (g.ch == c) return g.col;
    }
    return kFont5x7[0].col;
}

constexpr uint16_t kHeartMask[8] = {
    0b011000110, 0b111101111, 0b111111111, 0b111111111,
    0b011111110, 0b001111100, 0b000111000, 0b000010000,
};

// Ultra-fast 8-pixel 32-bit radial studio vignette span fill [lx_start .. lx_end)
static inline void IRAM_ATTR fillStudioSpan(uint16_t* row, int x0, int lx_start, int lx_end, int dy2,
                                            const uint16_t* bg_lut, const uint32_t* bg_lut32) {
    int lx = lx_start;
    if (lx >= lx_end) return;
    int dx_c = (x0 + lx) - (kScreenW / 2);
    if ((reinterpret_cast<uintptr_t>(row + lx) & 2u) && lx < lx_end) {
        const int idx = (dx_c * dx_c + dy2) >> 11;
        row[lx++] = bg_lut[idx < 63 ? idx : 63];
        ++dx_c;
    }
    int dx_mid = dx_c + 4;
    int r2_acc = dx_mid * dx_mid + dy2;
    int r2_step = (dx_mid << 4) + 64; // (dx+8)^2 - dx^2 = 16*dx + 64
    for (; lx + 8 <= lx_end; lx += 8) {
        const int idx = r2_acc >> 11;
        const uint32_t c32 = bg_lut32[idx < 63 ? idx : 63];
        uint32_t* p32 = reinterpret_cast<uint32_t*>(row + lx);
        p32[0] = c32;
        p32[1] = c32;
        p32[2] = c32;
        p32[3] = c32;
        r2_acc += r2_step;
        r2_step += 128;
    }
    dx_c = (x0 + lx) - (kScreenW / 2);
    for (; lx < lx_end; ++lx, ++dx_c) {
        const int idx = (dx_c * dx_c + dy2) >> 11;
        row[lx] = bg_lut[idx < 63 ? idx : 63];
    }
}

} // namespace

int ClayEngine::vertCount() const { return dog_mesh::kVertCount; }
int ClayEngine::triCount() const { return dog_mesh::kTriCount; }

bool ClayEngine::init() {
    auto alloc_int = [](size_t bytes) -> void* {
        void* p = heap_caps_aligned_alloc(16, bytes, MALLOC_CAP_INTERNAL | MALLOC_CAP_8BIT);
        if (!p) p = heap_caps_aligned_alloc(16, bytes, MALLOC_CAP_SPIRAM | MALLOC_CAP_8BIT);
        return p;
    };

    const size_t mc1_bytes = kMatSize * kMatSize * sizeof(uint16_t);
    const size_t mc8_bytes = kAoLevels * mc1_bytes;
    mat_yellow_ = static_cast<uint16_t*>(alloc_int(mc8_bytes));
    mat_cream_  = static_cast<uint16_t*>(alloc_int(mc8_bytes));
    mat_nose_   = static_cast<uint16_t*>(alloc_int(mc1_bytes));
    mat_eye_    = static_cast<uint16_t*>(alloc_int(mc1_bytes));
    mat_pupil_  = static_cast<uint16_t*>(alloc_int(mc1_bytes));

    for (int i = 0; i < 2; ++i) {
        // Dynamic L/R split in [196..272]: max half width = 272 px x 34 px (18.5 KB!)
        zbuf_[i] = static_cast<uint16_t*>(alloc_int(272 * kStripH * sizeof(uint16_t)));
        const int half_cap = (dog_mesh::kTriCount / 2) + 64;
        cull_[i].tri = static_cast<uint16_t*>(alloc_int(half_cap * sizeof(uint16_t)));
        cull_[i].s0  = static_cast<uint8_t*>(alloc_int(half_cap));
        cull_[i].s1  = static_cast<uint8_t*>(alloc_int(half_cap));
    }
    sverts_ = static_cast<ScreenVert*>(alloc_int(dog_mesh::kVertCount * sizeof(ScreenVert)));
    bin_tri_ = static_cast<uint16_t*>(alloc_int(kMaxBinEntries * sizeof(uint16_t)));

    // Keep BOTH mesh vertices AND triangle indices 100% resident in Internal SRAM!
    const size_t v_bytes = sizeof(dog_mesh::kVerts);
    const size_t t_bytes = sizeof(dog_mesh::kTris);
    sram_tris_  = heap_caps_aligned_alloc(16, t_bytes, MALLOC_CAP_INTERNAL | MALLOC_CAP_8BIT);
    sram_verts_ = heap_caps_aligned_alloc(16, v_bytes, MALLOC_CAP_INTERNAL | MALLOC_CAP_8BIT);
    if (sram_tris_)  std::memcpy(sram_tris_, dog_mesh::kTris, t_bytes);
    if (sram_verts_) std::memcpy(sram_verts_, dog_mesh::kVerts, v_bytes);

    if (!mat_yellow_ || !mat_cream_ || !mat_nose_ || !mat_eye_ || !mat_pupil_ ||
        !zbuf_[0] || !zbuf_[1] || !sverts_ || !bin_tri_ ||
        !cull_[0].tri || !cull_[1].tri) {
        ESP_LOGE(kTag, "Memory allocation failed");
        return false;
    }

    for (int i = 0; i < kNumStrips; ++i) {
        const int y0 = i * kStripH;
        const int h = std::min(kStripH, kScreenH - y0);
        for (int y = y0; y < y0 + h && y < kScreenH; ++y) y_to_sub_[y] = static_cast<uint8_t>(i);
    }

    buildMatcaps();
    ESP_LOGI(kTag, "TurboV4-ULTRA ClayEngine ready: %d verts, %d tris, L/R-sym tiles, sram=%d/%d, free_int=%u KB",
             dog_mesh::kVertCount, dog_mesh::kTriCount,
             sram_verts_ ? 1 : 0, sram_tris_ ? 1 : 0,
             static_cast<unsigned>(heap_caps_get_free_size(MALLOC_CAP_INTERNAL) / 1024));
    return true;
}

void ClayEngine::buildMatcaps() {
    const Vec3 keyDir = norm3({-0.38f, 0.62f, 0.68f});
    const Vec3 fillDir = norm3({0.65f, -0.10f, 0.55f});
    const Vec3 viewDir = {0.0f, 0.0f, 1.0f};
    const Vec3 hKey = norm3({keyDir.x + viewDir.x, keyDir.y + viewDir.y, keyDir.z + viewDir.z});

    for (int i = 0; i < 64; ++i) {
        const int v = std::min(22, i);
        const uint16_t c = bswap16(pack565(253 - v, 252 - v, 250 - (v * 9) / 10));
        studio_bg_be_[i] = c;
        studio_bg_be32_[i] = static_cast<uint32_t>(c) | (static_cast<uint32_t>(c) << 16);

        const float k = static_cast<float>(i) * (1.0f / 63.0f);
        const float sh = k * k * 0.24f;
        const int sr = static_cast<int>(246.0f * (1.0f - sh * 0.78f));
        const int sg = static_cast<int>(245.0f * (1.0f - sh * 0.86f));
        const int sb = static_cast<int>(243.0f * (1.0f - sh * 1.00f));
        studio_sh_be_[i] = bswap16(pack565(sr, sg, sb));
    }

    for (int vy = 0; vy < kMatSize; ++vy) {
        const float ny = 1.0f - (vy + 0.5f) * (2.0f / kMatSize);
        for (int vx = 0; vx < kMatSize; ++vx) {
            const float nx = (vx + 0.5f) * (2.0f / kMatSize) - 1.0f;
            float r2 = nx * nx + ny * ny;
            float nz = (r2 < 0.999f) ? std::sqrt(1.0f - r2) : 0.0f;
            Vec3 n = norm3({nx, ny, nz});

            float hl = clampf(dot3(n, keyDir) * 0.52f + 0.54f, 0.0f, 1.0f);
            hl = hl * hl * 0.85f + hl * 0.15f;
            const float fill = clampf(dot3(n, fillDir) * 0.5f + 0.5f, 0.0f, 1.0f);
            const float fres = std::pow(clampf(1.0f - std::max(0.0f, n.z), 0.0f, 1.0f), 2.3f);
            const float spec = std::pow(std::max(0.0f, dot3(n, hKey)), 10.0f);
            const int idx = vy * kMatSize + vx;

            const float lr = clampf(0.86f + 0.15f * hl + 0.10f * fres, 0.0f, 1.18f);
            const float lg = clampf(0.72f + 0.30f * hl + 0.05f * fill + 0.08f * fres, 0.0f, 1.18f);
            const float lb = clampf(0.54f + 0.48f * hl + 0.08f * fres, 0.0f, 1.18f);

            for (int al = 0; al < kAoLevels; ++al) {
                const float a = 0.48f + (static_cast<float>(al) / (kAoLevels - 1)) * 0.52f;
                const float aoR = 0.74f + 0.26f * a;
                const float aoG = 0.62f + 0.38f * a;
                const float aoB = 0.52f + 0.48f * a;
                mat_yellow_[(al << 10) | idx] = bswap16(pack565(
                    static_cast<int>(255.0f * aoR * lr + 0.5f),
                    static_cast<int>(210.0f * aoG * lg + 0.5f),
                    static_cast<int>(16.0f  * aoB * lb + 0.5f)));

                const float cR = 0.80f + 0.20f * a;
                const float cG = 0.74f + 0.26f * a;
                const float cB = 0.64f + 0.36f * a;
                mat_cream_[(al << 10) | idx] = bswap16(pack565(
                    static_cast<int>(255.0f * cR * lr + 0.5f),
                    static_cast<int>(244.0f * cG * lg + 0.5f),
                    static_cast<int>(164.0f * cB * lb + 0.5f)));
            }
            mat_nose_[idx] = bswap16(pack565(
                static_cast<int>(16.0f + 22.0f * hl + spec * 14.0f + 14.0f * fres),
                static_cast<int>(11.0f + 15.0f * hl + spec * 14.0f + 10.0f * fres),
                static_cast<int>(10.0f + 14.0f * hl + spec * 14.0f + 10.0f * fres)));
            mat_eye_[idx] = bswap16(pack565(
                static_cast<int>(234.0f + 21.0f * hl),
                static_cast<int>(232.0f + 23.0f * hl),
                static_cast<int>(230.0f + 25.0f * hl)));
            mat_pupil_[idx] = bswap16(pack565(
                static_cast<int>(15.0f + 16.0f * hl),
                static_cast<int>(14.0f + 14.0f * hl),
                static_cast<int>(15.0f + 15.0f * hl)));
        }
    }
}

void ClayEngine::beginPrepare(const AnimState& anim) {
    xf_.t_start_us = esp_timer_get_time();
    cur_bg_ = anim.backdrop;

    const float t = anim.time_s;
    const float breathe = std::sin(t * 2.5f);
    float scaleXZ = 1.0f + 0.018f * breathe;
    float scaleY  = 1.0f - 0.015f * breathe;
    float jumpY   = 0.0f;
    if (anim.pet_pulse > 0.001f) {
        const float p = 1.0f - anim.pet_pulse;
        const float hop = std::sin(p * 3.14159265f);
        jumpY = hop * hop * 0.14f;
        const float sq = std::sin(p * 12.566f) * anim.pet_pulse;
        scaleY  += sq * 0.09f;
        scaleXZ -= sq * 0.07f;
    }

    const float ear_wob = std::sin(t * 3.0f) * 0.022f + clampf(anim.gyro_vel * 0.05f, -0.07f, 0.07f)
                        + std::sin(t * 16.0f) * anim.pet_pulse * 0.05f;
    const float tail_wag = std::sin(t * (anim.pet_pulse > 0.1f ? 16.0f : 5.2f))
                         * (anim.pet_pulse > 0.1f ? 0.12f : 0.06f);

    const float yaw = anim.yaw_rad + anim.gyro_yaw * 0.42f;
    const float pitch = clampf(anim.pitch_rad + anim.gyro_pitch * 0.28f, -0.65f, 0.85f);
    const float cy = std::cos(yaw), sy = std::sin(yaw);
    const float cp = std::cos(pitch), sp = std::sin(pitch);

    const float cam_dist = 3.28f;
    const float focal = 510.0f;
    const float obj_cy = 0.82f;
    const float y_off = 0.02f * (1.0f - scaleY) + jumpY - obj_cy;

    const float ps = dog_mesh::kPosScale;
    const float sxz = ps * scaleXZ;
    const float sy_s = ps * scaleY;

    xf_.m00 = focal * (cy * sxz);
    xf_.m01 = 0.0f;
    xf_.m02 = focal * (sy * sxz);
    xf_.tx  = 0.0f;

    xf_.m10 = -focal * (-sy * sp * sxz);
    xf_.m11 = -focal * (cp * sy_s);
    xf_.m12 = -focal * (-cy * sp * sxz);
    xf_.ty  = -focal * (cp * y_off);

    xf_.m20 =  cp * sy * sxz;
    xf_.m21 = -sp * sy_s;
    xf_.m22 = -cp * cy * sxz;
    xf_.tz  = cam_dist - sp * y_off;

    const float ns = 15.0f / 127.0f;
    xf_.n00 =  cy * ns;
    xf_.n01 =  0.0f;
    xf_.n02 =  sy * ns;
    xf_.n10 = -sy * sp * ns;
    xf_.n11 = -cp * ns;
    xf_.n12 =  cy * sp * ns;

    xf_.cy = cy; xf_.sy = sy; xf_.cp = cp; xf_.sp = sp;
    xf_.scaleXZ = scaleXZ; xf_.scaleY = scaleY; xf_.jumpY = jumpY;
    xf_.ear_wob = ear_wob; xf_.tail_wag = tail_wag;

    {
        const float qy = 0.02f - obj_cy;
        const float vy = qy * cp;
        const float vz = qy * sp;
        const float invZ = 1.0f / (cam_dist - vz);
        shadow_cx_ = kScreenW / 2;
        shadow_cy_ = static_cast<int>(kScreenH * 0.515f - vy * focal * invZ);
        const float hopScale = 1.0f - jumpY * 1.4f;
        shadow_rx_ = std::max(36, static_cast<int>(126.0f * hopScale));
        shadow_ry_ = std::max(14, static_cast<int>((22.0f + std::fabs(sp) * 56.0f) * hopScale));
        shadow_strength_ = clampf(0.24f * hopScale, 0.08f, 0.26f);
    }
}

void IRAM_ATTR ClayEngine::transformVertsRange(int start_idx, int end_idx) {
    const FrameXform xf = xf_;
    const float cx = kScreenW * 0.5f;
    const float cy_scr = kScreenH * 0.515f;
    const float tail_abs = std::fabs(xf.tail_wag) * 0.25f;
    const dog_mesh::PackedVert* const kv = sram_verts_
        ? static_cast<const dog_mesh::PackedVert*>(sram_verts_) : dog_mesh::kVerts;
    ScreenVert* const sv_arr = sverts_;

    for (int i = start_idx; i < end_idx; ++i) {
        const dog_mesh::PackedVert v = kv[i];
        float z_cam, scr_x, scr_y;

        if (__builtin_expect(v.part == 0, 1)) {
            const float x = static_cast<float>(v.x);
            const float y = static_cast<float>(v.y);
            const float z = static_cast<float>(v.z);
            z_cam = xf.m20 * x + xf.m21 * y + xf.m22 * z + xf.tz;
            const float invZ = 1.0f / z_cam;
            scr_x = cx + (xf.m00 * x + xf.m02 * z) * invZ;
            scr_y = cy_scr + (xf.m10 * x + xf.m11 * y + xf.m12 * z + xf.ty) * invZ;
        } else {
            float px = v.x * dog_mesh::kPosScale;
            float py = v.y * dog_mesh::kPosScale;
            float pz = v.z * dog_mesh::kPosScale;
            if (v.part == 4) {
                float w = clampf((-0.25f - pz) * 1.9f, 0.0f, 1.0f);
                w *= w;
                px += xf.tail_wag * w;
                py += tail_abs * w;
            } else {
                float w = clampf((py - 1.295f) * 3.0f, 0.0f, 1.0f);
                w *= w;
                px += ((v.part == 2) ? -xf.ear_wob : xf.ear_wob) * w;
                pz += xf.ear_wob * 0.35f * w;
            }
            const float qx = px * xf.scaleXZ;
            const float qy = 0.02f + (py - 0.02f) * xf.scaleY + xf.jumpY - 0.82f;
            const float qz = pz * xf.scaleXZ;
            const float r1x = qx * xf.cy + qz * xf.sy;
            const float r1z = -qx * xf.sy + qz * xf.cy;
            const float vy = qy * xf.cp - r1z * xf.sp;
            const float vz = qy * xf.sp + r1z * xf.cp;
            z_cam = 3.28f - vz;
            const float invZ = 510.0f / z_cam;
            scr_x = cx + r1x * invZ;
            scr_y = cy_scr - vy * invZ;
        }

        const float nx = static_cast<float>(v.nx);
        const float ny = static_cast<float>(v.ny);
        const float nz = static_cast<float>(v.nz);
        const int mu = clampi(static_cast<int>(15.5f + xf.n00 * nx + xf.n02 * nz), 0, 30);
        const int mv = clampi(static_cast<int>(15.5f + xf.n10 * nx + xf.n11 * ny + xf.n12 * nz), 0, 30);
        const float zn = clampf((z_cam - 1.5f) * (30000.0f / 4.0f), 0.0f, 30000.0f);

        ScreenVert& sv = sv_arr[i];
        sv.sx = scr_x;
        sv.sy = scr_y;
        sv.z16 = static_cast<uint16_t>(zn);
        sv.mu = static_cast<uint8_t>(mu);
        sv.mv = static_cast<uint8_t>(mv);
        sv.ao = v.ao;
        sv.mat = v.mat;
    }
}

void IRAM_ATTR ClayEngine::computeDynamicSplitX() {
    // Subsample every 4th vertex (~300 adds, <3 us!) to track the exact screen-X centroid across 360 deg spin!
    const ScreenVert* const sv = sverts_;
    float sum_x = 0.0f;
    int cnt = 0;
    for (int i = 0; i < dog_mesh::kVertCount; i += 4) {
        sum_x += sv[i].sx;
        ++cnt;
    }
    const int cx = (cnt > 0) ? static_cast<int>(sum_x / static_cast<float>(cnt) + 0.5f) : (kScreenW / 2);
    split_x_ = clampi(cx, 196, 272) & ~1;
}

void IRAM_ATTR ClayEngine::cullTrianglesRange(int worker_id, int start_tri, int end_tri) {
    CullBuf& cb = cull_[worker_id & 1];
    std::memset(cb.cnt, 0, sizeof(cb.cnt));
    for (int s = 0; s < kNumSubStrips; ++s) {
        cb.min_x[s] = kScreenW;
        cb.max_x[s] = -1;
    }

    const int sx_mid = split_x_;
    const ScreenVert* const sv = sverts_;
    const dog_mesh::TriIdx* const kt = sram_tris_
        ? static_cast<const dog_mesh::TriIdx*>(sram_tris_) : dog_mesh::kTris;
    const uint8_t* const y2s = y_to_sub_;
    uint16_t* const out_tri = cb.tri;
    uint8_t* const out_s0 = cb.s0;
    uint8_t* const out_s1 = cb.s1;
    int n_vis = 0;

    for (int ti = start_tri; ti < end_tri; ++ti) {
        const dog_mesh::TriIdx t = kt[ti];
        const ScreenVert& v0 = sv[t.a];
        const ScreenVert& v1 = sv[t.b];
        const ScreenVert& v2 = sv[t.c];

        const float area = (v2.sx - v0.sx) * (v1.sy - v0.sy)
                         - (v2.sy - v0.sy) * (v1.sx - v0.sx);
        if (area <= 0.12f) continue;

        float fmin_y = v0.sy, fmax_y = v0.sy;
        if (v1.sy < fmin_y) fmin_y = v1.sy; else if (v1.sy > fmax_y) fmax_y = v1.sy;
        if (v2.sy < fmin_y) fmin_y = v2.sy; else if (v2.sy > fmax_y) fmax_y = v2.sy;
        int min_y = static_cast<int>(fmin_y);
        int max_y = static_cast<int>(fmax_y);
        if (max_y < 0 || min_y >= kScreenH) continue;
        if (min_y < 0) min_y = 0;
        if (max_y >= kScreenH) max_y = kScreenH - 1;

        float fmin_x = v0.sx, fmax_x = v0.sx;
        if (v1.sx < fmin_x) fmin_x = v1.sx; else if (v1.sx > fmax_x) fmax_x = v1.sx;
        if (v2.sx < fmin_x) fmin_x = v2.sx; else if (v2.sx > fmax_x) fmax_x = v2.sx;
        const int16_t min_x = static_cast<int16_t>(clampi(static_cast<int>(fmin_x) - 1, 0, kScreenW - 1));
        const int16_t max_x = static_cast<int16_t>(clampi(static_cast<int>(fmax_x) + 1, 0, kScreenW - 1));

        // Tile layout: 14 strips x 2 dynamic L/R halves at split_x_ -> 50/50 load balance at EVERY 360 deg angle!
        const uint8_t strip0 = y2s[min_y];
        const uint8_t strip1 = y2s[max_y];
        const uint8_t lr_mask = static_cast<uint8_t>((min_x < sx_mid ? 1u : 0u) |
                                                     (max_x >= sx_mid ? 2u : 0u));
        out_tri[n_vis] = static_cast<uint16_t>(ti);
        out_s0[n_vis] = static_cast<uint8_t>((strip0 << 2) | lr_mask);
        out_s1[n_vis] = strip1;
        ++n_vis;
        if (lr_mask & 1u) {
            const int16_t r_lim = std::min<int16_t>(max_x, static_cast<int16_t>(sx_mid - 1));
            for (int s = strip0; s <= strip1; ++s) {
                const int tid = s * 2;
                ++cb.cnt[tid];
                if (min_x < cb.min_x[tid]) cb.min_x[tid] = min_x;
                if (r_lim > cb.max_x[tid]) cb.max_x[tid] = r_lim;
            }
        }
        if (lr_mask & 2u) {
            const int16_t l_lim = std::max<int16_t>(min_x, static_cast<int16_t>(sx_mid));
            for (int s = strip0; s <= strip1; ++s) {
                const int tid = s * 2 + 1;
                ++cb.cnt[tid];
                if (l_lim < cb.min_x[tid]) cb.min_x[tid] = l_lim;
                if (max_x > cb.max_x[tid]) cb.max_x[tid] = max_x;
            }
        }
    }
    cb.n_vis = n_vis;
}

void IRAM_ATTR ClayEngine::finishBinning(RenderStats& out_stats) {
    int total = 0;
    int write_pos[kNumSubStrips];
    for (int s = 0; s < kNumSubStrips; ++s) {
        bin_offset_[s] = total;
        write_pos[s] = total;
        total += cull_[0].cnt[s] + cull_[1].cnt[s];
        sub_min_x_[s] = std::min(cull_[0].min_x[s], cull_[1].min_x[s]);
        sub_max_x_[s] = std::max(cull_[0].max_x[s], cull_[1].max_x[s]);
    }
    bin_offset_[kNumSubStrips] = total;

    uint16_t* const bt = bin_tri_;
    for (int w = 0; w < 2; ++w) {
        const CullBuf& cb = cull_[w];
        for (int i = 0; i < cb.n_vis; ++i) {
            const uint16_t ti = cb.tri[i];
            const int strip0 = cb.s0[i] >> 2;
            const int lr_mask = cb.s0[i] & 3;
            const int strip1 = cb.s1[i];
            if (lr_mask & 1) {
                for (int s = strip0; s <= strip1; ++s) {
                    const int tid = s * 2;
                    if (write_pos[tid] < kMaxBinEntries) bt[write_pos[tid]++] = ti;
                }
            }
            if (lr_mask & 2) {
                for (int s = strip0; s <= strip1; ++s) {
                    const int tid = s * 2 + 1;
                    if (write_pos[tid] < kMaxBinEntries) bt[write_pos[tid]++] = ti;
                }
            }
        }
    }

    out_stats.visible_tris = cull_[0].n_vis + cull_[1].n_vis;
    out_stats.binned_entries = total;
    out_stats.prep_us = static_cast<uint32_t>(esp_timer_get_time() - xf_.t_start_us);
}

// True IRAM_ATTR static inline span-half rasterizer (NO C++ lambda -> ZERO Flash calls, ZERO capture spills!)
static inline void IRAM_ATTR rasterSpanHalf(
    int ys, int ye, int x0, int y0, int x1_lim, int w, int dst_stride, int ref_x,
    float xL_start, float dxL, float xR_start, float dxR,
    float va_sx, float va_sy, float va_z, float va_u, float va_v,
    float dz_dx_f, float dz_dy_f, float du_dx_f, float du_dy_f, float dv_dx_f, float dv_dy_f,
    int32_t dz_dx, int32_t dz_dy, int32_t du_dx, int32_t du_dy, int32_t dv_dx, int32_t dv_dy,
    bool interp_ao, bool dither_on, float ao_a, float dao_dx_f, float dao_dy_f, int32_t dao_dx, int32_t dao_dy,
    const uint16_t* mc, uint16_t* zb, uint16_t* dst_be)
{
    int32_t xLf = static_cast<int32_t>(xL_start * 65536.0f);
    int32_t xRf = static_cast<int32_t>(xR_start * 65536.0f);
    const int32_t dxLf = static_cast<int32_t>(dxL * 65536.0f);
    const int32_t dxRf = static_cast<int32_t>(dxR * 65536.0f);

    const float rx_rel = (static_cast<float>(ref_x) + 0.5f) - va_sx;
    const float ry_rel = (static_cast<float>(ys) + 0.5f) - va_sy;
    int32_t z_row = static_cast<int32_t>((va_z + dz_dx_f * rx_rel + dz_dy_f * ry_rel) * 16384.0f);
    int32_t u_row = static_cast<int32_t>((va_u + du_dx_f * rx_rel + du_dy_f * ry_rel) * 65536.0f);
    int32_t v_row = static_cast<int32_t>((va_v + dv_dx_f * rx_rel + dv_dy_f * ry_rel) * 65536.0f);

    if (!interp_ao) {
        if (!dither_on) {
            for (int y = ys; y <= ye; ++y) {
                int sx0 = (xLf + 0x7FFF) >> 16;
                int sx1 = ((xRf + 0x7FFF) >> 16) - 1;
                xLf += dxLf; xRf += dxRf;
                if (sx0 < x0) sx0 = x0;
                if (sx1 > x1_lim) sx1 = x1_lim;
                if (sx0 <= sx1) {
                    const int dx = sx0 - ref_x;
                    int32_t zf = z_row + dx * dz_dx;
                    int32_t uf = u_row + dx * du_dx;
                    int32_t vf = v_row + dx * dv_dx;
                    const int ly = y - y0;
                    const int lx0 = sx0 - x0;
                    uint16_t* zp = zb + ly * w + lx0;
                    uint16_t* cp = dst_be + ly * dst_stride + lx0;
                    for (int n = sx1 - sx0 + 1; n > 0; --n, ++zp, ++cp) {
                        const uint16_t z = static_cast<uint16_t>(zf >> 14);
                        if (z < *zp) {
                            *zp = z;
                            const int u = clampi(uf >> 16, 0, kMatSize - 1);
                            const int v = clampi(vf >> 16, 0, kMatSize - 1);
                            *cp = mc[(v << 5) | u];
                        }
                        zf += dz_dx; uf += du_dx; vf += dv_dx;
                    }
                }
                z_row += dz_dy; u_row += du_dy; v_row += dv_dy;
            }
        } else {
            for (int y = ys; y <= ye; ++y) {
                int sx0 = (xLf + 0x7FFF) >> 16;
                int sx1 = ((xRf + 0x7FFF) >> 16) - 1;
                xLf += dxLf; xRf += dxRf;
                if (sx0 < x0) sx0 = x0;
                if (sx1 > x1_lim) sx1 = x1_lim;
                if (sx0 <= sx1) {
                    const int dx = sx0 - ref_x;
                    int32_t zf = z_row + dx * dz_dx;
                    int32_t uf = u_row + dx * du_dx;
                    int32_t vf = v_row + dx * dv_dx;
                    const int ly = y - y0;
                    const int lx0 = sx0 - x0;
                    uint16_t* zp = zb + ly * w + lx0;
                    uint16_t* cp = dst_be + ly * dst_stride + lx0;
                    int32_t d = ((sx0 ^ y) & 1) ? 0x8000 : 0;
                    for (int n = sx1 - sx0 + 1; n > 0; --n, ++zp, ++cp) {
                        const uint16_t z = static_cast<uint16_t>(zf >> 14);
                        if (z < *zp) {
                            *zp = z;
                            const int u = clampi((uf + d) >> 16, 0, kMatSize - 1);
                            const int v = clampi((vf + d) >> 16, 0, kMatSize - 1);
                            *cp = mc[(v << 5) | u];
                        }
                        d ^= 0x8000;
                        zf += dz_dx; uf += du_dx; vf += dv_dx;
                    }
                }
                z_row += dz_dy; u_row += du_dy; v_row += dv_dy;
            }
        }
    } else {
        int32_t a_row = static_cast<int32_t>((ao_a + dao_dx_f * rx_rel + dao_dy_f * ry_rel) * 65536.0f);
        for (int y = ys; y <= ye; ++y) {
            int sx0 = (xLf + 0x7FFF) >> 16;
            int sx1 = ((xRf + 0x7FFF) >> 16) - 1;
            xLf += dxLf; xRf += dxRf;
            if (sx0 < x0) sx0 = x0;
            if (sx1 > x1_lim) sx1 = x1_lim;
            if (sx0 <= sx1) {
                const int dx = sx0 - ref_x;
                int32_t zf  = z_row + dx * dz_dx;
                int32_t uf  = u_row + dx * du_dx;
                int32_t vf  = v_row + dx * dv_dx;
                int32_t aof = a_row + dx * dao_dx;
                const int ly = y - y0;
                const int lx0 = sx0 - x0;
                uint16_t* zp = zb + ly * w + lx0;
                uint16_t* cp = dst_be + ly * dst_stride + lx0;
                int32_t d = ((sx0 ^ y) & 1) ? 0x8000 : 0;
                for (int n = sx1 - sx0 + 1; n > 0; --n, ++zp, ++cp) {
                    const uint16_t z = static_cast<uint16_t>(zf >> 14);
                    if (z < *zp) {
                        *zp = z;
                        const int a = clampi((aof + d) >> 16, 0, kAoLevels - 1);
                        const int u = clampi((uf  + d) >> 16, 0, kMatSize - 1);
                        const int v = clampi((vf  + d) >> 16, 0, kMatSize - 1);
                        *cp = mc[(a << 10) | (v << 5) | u];
                    }
                    d ^= 0x8000;
                    zf += dz_dx; uf += du_dx; vf += dv_dx; aof += dao_dx;
                }
            }
            z_row += dz_dy; u_row += du_dy; v_row += dv_dy; a_row += dao_dy;
        }
    }
}

void IRAM_ATTR ClayEngine::renderSubStrip(int core_id, int tile_idx, int x0, int y0, int w, int h,
                                          int dst_stride, uint16_t* dst_be, const FrameOverlay& ov,
                                          uint32_t* out_bg_us, uint32_t* out_tri_us) const {
    if (w <= 0 || h <= 0) return;
    const int64_t t_bg0 = esp_timer_get_time();
    uint16_t* const zb = zbuf_[core_id & 1];

    // 1. Clipped Z-buffer clear + 8-pixel 32-bit burst backdrop fill with pre-clipped shadow span!
    const int b_start = bin_offset_[tile_idx];
    const int b_end = std::min(bin_offset_[tile_idx + 1], kMaxBinEntries);
    if (b_start < b_end) {
        const int z_lx0 = clampi(static_cast<int>(sub_min_x_[tile_idx]) - x0, 0, w - 1);
        const int z_lx1 = clampi(static_cast<int>(sub_max_x_[tile_idx]) - x0, 0, w - 1);
        if (z_lx0 <= z_lx1) {
            const size_t span_bytes = static_cast<size_t>(z_lx1 - z_lx0 + 1) * sizeof(uint16_t);
            for (int ly = 0; ly < h; ++ly) {
                std::memset(zb + ly * w + z_lx0, 0xFF, span_bytes);
            }
        }
    }

    const int scx = shadow_cx_;
    const int scy = shadow_cy_;
    const int inv_rx2 = (1 << 20) / std::max(1, shadow_rx_ * shadow_rx_);
    const int inv_ry2 = (1 << 20) / std::max(1, shadow_ry_ * shadow_ry_);
    const int sh_max = static_cast<int>(shadow_strength_ * 256.0f);
    const uint16_t* const bg_lut = studio_bg_be_;
    const uint32_t* const bg_lut32 = studio_bg_be32_;
    const uint16_t* const sh_lut = studio_sh_be_;

    for (int ly = 0; ly < h; ++ly) {
        const int sy = y0 + ly;
        const int dy_c = sy - (kScreenH / 2);
        const int dy2 = dy_c * dy_c;
        const int dy_s = sy - scy;
        const int sy_term = dy_s * dy_s * inv_ry2;
        const bool maybe_shadow = (sy_term < (1 << 20));
        uint16_t* const row = dst_be + ly * dst_stride;

        if (cur_bg_ == Backdrop::OledSpotlight) {
            if (!maybe_shadow) {
                std::memset(row, 0, static_cast<size_t>(w) * sizeof(uint16_t));
            } else {
                const float rem = 1.0f - static_cast<float>(sy_term) * (1.0f / 1048576.0f);
                const int hw = static_cast<int>(std::sqrt(std::max(0.0f, rem)) * shadow_rx_) + 1;
                const int s0 = clampi((scx - hw) - x0, 0, w);
                const int s1 = clampi((scx + hw) - x0, 0, w);
                if (s0 > 0) std::memset(row, 0, static_cast<size_t>(s0) * sizeof(uint16_t));
                if (s1 < w) std::memset(row + s1, 0, static_cast<size_t>(w - s1) * sizeof(uint16_t));
                for (int lx = s0; lx < s1; ++lx) {
                    const int dx_s = (x0 + lx) - scx;
                    const int d2 = (dx_s * dx_s * inv_rx2 + sy_term) >> 12;
                    if (d2 >= 256) {
                        row[lx] = 0x0000;
                    } else {
                        const int g = 256 - d2;
                        const int glow = (g * g) >> 11;
                        row[lx] = bswap16(pack565(glow * 2, (glow * 3) >> 1, glow >> 1));
                    }
                }
            }
        } else if (cur_bg_ == Backdrop::StudioBright) {
            if (!maybe_shadow) {
                fillStudioSpan(row, x0, 0, w, dy2, bg_lut, bg_lut32);
            } else {
                // Only compute shadow inside exact ellipse horizontal span; burst-fill left & right flanks!
                const float rem = 1.0f - static_cast<float>(sy_term) * (1.0f / 1048576.0f);
                const int hw = static_cast<int>(std::sqrt(std::max(0.0f, rem)) * shadow_rx_) + 1;
                const int s0 = clampi((scx - hw) - x0, 0, w);
                const int s1 = clampi((scx + hw) - x0, 0, w);
                fillStudioSpan(row, x0, 0, s0, dy2, bg_lut, bg_lut32);
                fillStudioSpan(row, x0, s1, w, dy2, bg_lut, bg_lut32);
                for (int lx = s0; lx < s1; ++lx) {
                    const int dx_s = (x0 + lx) - scx;
                    const int d2 = (dx_s * dx_s * inv_rx2 + sy_term) >> 12;
                    if (d2 >= 256) {
                        const int dx_c = (x0 + lx) - (kScreenW / 2);
                        const int idx = (dx_c * dx_c + dy2) >> 11;
                        row[lx] = bg_lut[idx < 63 ? idx : 63];
                    } else {
                        row[lx] = sh_lut[(255 - d2) >> 2];
                    }
                }
            }
        } else {
            const bool is_floor = (sy >= scy - 26);
            if (!is_floor) {
                const int grad = sy >> 3;
                const uint16_t c0 = bswap16(pack565(252 - (grad >> 1), 246 - (grad >> 2), 228));
                const uint16_t c1 = bswap16(pack565(236 - (grad >> 1), 245 - (grad >> 2), 255));
                for (int lx = 0; lx < w; ++lx) row[lx] = (((x0 + lx) >> 4) & 1) ? c1 : c0;
            } else {
                const int fy = (sy - (scy - 26)) >> 2;
                const int br = 244 - std::min(24, fy);
                const int bg = 214 - std::min(28, fy);
                const int bb = 164 - std::min(30, fy);
                const uint16_t flat = bswap16(pack565(br, bg, bb));
                const uint32_t flat32 = static_cast<uint32_t>(flat) | (static_cast<uint32_t>(flat) << 16);
                if (!maybe_shadow) {
                    int lx = 0;
                    if ((reinterpret_cast<uintptr_t>(row) & 2u) && lx < w) row[lx++] = flat;
                    for (; lx + 2 <= w; lx += 2) *reinterpret_cast<uint32_t*>(row + lx) = flat32;
                    if (lx < w) row[lx] = flat;
                } else {
                    for (int lx = 0; lx < w; ++lx) {
                        const int dx_s = (x0 + lx) - scx;
                        const int d2 = (dx_s * dx_s * inv_rx2 + sy_term) >> 12;
                        if (d2 >= 256) {
                            row[lx] = flat;
                        } else {
                            const int k = 256 - d2;
                            const int sh = (k * k * sh_max) >> 16;
                            row[lx] = bswap16(pack565(br - ((br * sh * 3) >> 10),
                                                      bg - ((bg * sh * 7) >> 11),
                                                      bb - ((bb * sh) >> 8)));
                        }
                    }
                }
            }
        }
    }

    const int64_t t_tri0 = esp_timer_get_time();
    if (out_bg_us) *out_bg_us += static_cast<uint32_t>(t_tri0 - t_bg0);

    // 2. Integer-Stepped Scanline-Span Rasterizer + 1-Cycle Register XOR Dither!
    const int x1_lim = x0 + w - 1;
    const int y1_lim = y0 + h - 1;

    const ScreenVert* const sv = sverts_;
    const dog_mesh::TriIdx* const kt = sram_tris_
        ? static_cast<const dog_mesh::TriIdx*>(sram_tris_) : dog_mesh::kTris;
    const uint16_t* const mc_yel = mat_yellow_;
    const uint16_t* const mc_crm = mat_cream_;
    const uint16_t* const mc_nos = mat_nose_;
    const uint16_t* const mc_eye = mat_eye_;
    const uint16_t* const mc_pup = mat_pupil_;

    for (int bi = b_start; bi < b_end; ++bi) {
        const dog_mesh::TriIdx tri = kt[bin_tri_[bi]];
        const ScreenVert& va = sv[tri.a];
        const ScreenVert& vb = sv[tri.b];
        const ScreenVert& vc = sv[tri.c];

        const ScreenVert* p0 = &va;
        const ScreenVert* p1 = &vb;
        const ScreenVert* p2 = &vc;
        if (p0->sy > p1->sy) std::swap(p0, p1);
        if (p1->sy > p2->sy) std::swap(p1, p2);
        if (p0->sy > p1->sy) std::swap(p0, p1);

        const float dy02 = p2->sy - p0->sy;
        if (dy02 < 1e-4f) continue;

        float min_xf = va.sx, max_xf = va.sx;
        if (vb.sx < min_xf) min_xf = vb.sx; else if (vb.sx > max_xf) max_xf = vb.sx;
        if (vc.sx < min_xf) min_xf = vc.sx; else if (vc.sx > max_xf) max_xf = vc.sx;
        if (max_xf < static_cast<float>(x0) || min_xf > static_cast<float>(x1_lim + 1)) continue;

        const float area = (vc.sx - va.sx) * (vb.sy - va.sy)
                         - (vc.sy - va.sy) * (vb.sx - va.sx);
        if (area <= 0.12f) continue;
        const float invA = 1.0f / area;

        const float dw1_dx = (va.sy - vc.sy) * invA;
        const float dw1_dy = (vc.sx - va.sx) * invA;
        const float dw2_dx = (vb.sy - va.sy) * invA;
        const float dw2_dy = (va.sx - vb.sx) * invA;

        const float dz1 = static_cast<float>(vb.z16) - static_cast<float>(va.z16);
        const float dz2 = static_cast<float>(vc.z16) - static_cast<float>(va.z16);
        const float dz_dx_f = dz1 * dw1_dx + dz2 * dw2_dx;
        const float dz_dy_f = dz1 * dw1_dy + dz2 * dw2_dy;

        const float du1 = static_cast<float>(vb.mu) - static_cast<float>(va.mu);
        const float du2 = static_cast<float>(vc.mu) - static_cast<float>(va.mu);
        const float du_dx_f = du1 * dw1_dx + du2 * dw2_dx;
        const float du_dy_f = du1 * dw1_dy + du2 * dw2_dy;

        const float dv1 = static_cast<float>(vb.mv) - static_cast<float>(va.mv);
        const float dv2 = static_cast<float>(vc.mv) - static_cast<float>(va.mv);
        const float dv_dx_f = dv1 * dw1_dx + dv2 * dw2_dx;
        const float dv_dy_f = dv1 * dw1_dy + dv2 * dw2_dy;

        const int32_t dz_dx = static_cast<int32_t>(dz_dx_f * 16384.0f);
        const int32_t dz_dy = static_cast<int32_t>(dz_dy_f * 16384.0f);
        const int32_t du_dx = static_cast<int32_t>(du_dx_f * 65536.0f);
        const int32_t du_dy = static_cast<int32_t>(du_dy_f * 65536.0f);
        const int32_t dv_dx = static_cast<int32_t>(dv_dx_f * 65536.0f);
        const int32_t dv_dy = static_cast<int32_t>(dv_dy_f * 65536.0f);

        const uint8_t mat = va.mat;
        const uint16_t* mc = (mat == 0) ? mc_yel :
                             (mat == 4) ? mc_crm :
                             (mat == 1) ? mc_nos :
                             (mat == 2) ? mc_eye : mc_pup;

        // 85%+ of body/belly triangles use single AO slice (zero per-pixel AO interpolation!)
        bool interp_ao = false;
        float dao_dx_f = 0.0f, dao_dy_f = 0.0f, ao_a = 0.0f;
        int32_t dao_dx = 0, dao_dy = 0;
        if (mat == 0 || mat == 4) {
            const uint8_t mn_ao = std::min({va.ao, vb.ao, vc.ao});
            const uint8_t mx_ao = std::max({va.ao, vb.ao, vc.ao});
            if (mx_ao - mn_ao <= 34) {
                const int al = clampi(((static_cast<int>(va.ao) + vb.ao + vc.ao) * 7 + 382) / (3 * 255), 0, kAoLevels - 1);
                mc += (al << 10);
            } else {
                interp_ao = true;
                constexpr float kAoScale = 6.98f / 255.0f;
                ao_a = static_cast<float>(va.ao) * kAoScale;
                const float da1 = (static_cast<float>(vb.ao) - static_cast<float>(va.ao)) * kAoScale;
                const float da2 = (static_cast<float>(vc.ao) - static_cast<float>(va.ao)) * kAoScale;
                dao_dx_f = da1 * dw1_dx + da2 * dw2_dx;
                dao_dy_f = da1 * dw1_dy + da2 * dw2_dy;
                dao_dx = static_cast<int32_t>(dao_dx_f * 65536.0f);
                dao_dy = static_cast<int32_t>(dao_dy_f * 65536.0f);
            }
        }

        const float dx02 = (p2->sx - p0->sx) / dy02;
        const float x_mid = p0->sx + (p1->sy - p0->sy) * dx02;
        const bool long_is_left = (x_mid < p1->sx);

        const int y_top_s = std::max(y0, fast_ceil_m05(p0->sy));
        const int y_mid_i = fast_ceil_m05(p1->sy);
        const int y_bot_e = std::min(y1_lim, fast_ceil_m05(p2->sy) - 1);
        const int ref_x = std::max(x0, static_cast<int>(min_xf));

        const bool dither_on = (mat == 0 || mat == 4);
        const int y_top_e = std::min(y1_lim, y_mid_i - 1);
        const float dy01 = p1->sy - p0->sy;
        if (y_top_s <= y_top_e && dy01 > 1e-5f) {
            const float dx01 = (p1->sx - p0->sx) / dy01;
            const float dy_s = (static_cast<float>(y_top_s) + 0.5f) - p0->sy;
            const float xA = p0->sx + dy_s * dx02;
            const float xB = p0->sx + dy_s * dx01;
            rasterSpanHalf(y_top_s, y_top_e, x0, y0, x1_lim, w, dst_stride, ref_x,
                           long_is_left ? xA : xB, long_is_left ? dx02 : dx01,
                           long_is_left ? xB : xA, long_is_left ? dx01 : dx02,
                           va.sx, va.sy, static_cast<float>(va.z16), static_cast<float>(va.mu), static_cast<float>(va.mv),
                           dz_dx_f, dz_dy_f, du_dx_f, du_dy_f, dv_dx_f, dv_dy_f,
                           dz_dx, dz_dy, du_dx, du_dy, dv_dx, dv_dy,
                           interp_ao, dither_on, ao_a, dao_dx_f, dao_dy_f, dao_dx, dao_dy,
                           mc, zb, dst_be);
        }

        const int y_bot_s = std::max(y0, y_mid_i);
        const float dy12 = p2->sy - p1->sy;
        if (y_bot_s <= y_bot_e && dy12 > 1e-5f) {
            const float dx12 = (p2->sx - p1->sx) / dy12;
            const float y_c = static_cast<float>(y_bot_s) + 0.5f;
            const float xA = p0->sx + (y_c - p0->sy) * dx02;
            const float xB = p1->sx + (y_c - p1->sy) * dx12;
            rasterSpanHalf(y_bot_s, y_bot_e, x0, y0, x1_lim, w, dst_stride, ref_x,
                           long_is_left ? xA : xB, long_is_left ? dx02 : dx12,
                           long_is_left ? xB : xA, long_is_left ? dx12 : dx02,
                           va.sx, va.sy, static_cast<float>(va.z16), static_cast<float>(va.mu), static_cast<float>(va.mv),
                           dz_dx_f, dz_dy_f, du_dx_f, du_dy_f, dv_dx_f, dv_dy_f,
                           dz_dx, dz_dy, du_dx, du_dy, dv_dx, dv_dy,
                           interp_ao, dither_on, ao_a, dao_dx_f, dao_dy_f, dao_dx, dao_dy,
                           mc, zb, dst_be);
        }
    }

    if (out_tri_us) *out_tri_us += static_cast<uint32_t>(esp_timer_get_time() - t_tri0);

    // Note: pass dst_stride to overlay helpers so L/R halves write to exact strip stride!
    if (ov.hearts && ov.heart_count > 0) {
        for (int i = 0; i < ov.heart_count; ++i) {
            if (ov.hearts[i].life > 0.0f) {
                const float hx = ov.hearts[i].x, hy = ov.hearts[i].y, life = ov.hearts[i].life;
                const int s = (life > 0.7f) ? 3 : 2;
                const int x_st = static_cast<int>(hx) - (9 * s) / 2;
                const int y_st = static_cast<int>(hy) - (8 * s) / 2;
                if (y_st + 8 * s < y0 || y_st >= y0 + h) continue;
                const uint16_t pink_be = bswap16(pack565(255, 92, 138));
                const uint16_t hi_be = bswap16(pack565(255, 200, 218));
                const uint16_t edge_be = bswap16(pack565(170, 36, 76));
                for (int r = 0; r < 8; ++r) {
                    const uint16_t rowm = kHeartMask[r];
                    for (int c = 0; c < 9; ++c) {
                        if (!(rowm & (1u << (8 - c)))) continue;
                        uint16_t col = pink_be;
                        if ((r == 1 && (c == 2 || c == 6)) || (r == 2 && c == 1)) col = hi_be;
                        else if (r == 7 || r == 0) col = edge_be;
                        for (int sy = 0; sy < s; ++sy) {
                            const int ly = y_st + r * s + sy - y0;
                            if (static_cast<unsigned>(ly) >= static_cast<unsigned>(h)) continue;
                            for (int sx = 0; sx < s; ++sx) {
                                const int lx = x_st + c * s + sx - x0;
                                if (static_cast<unsigned>(lx) < static_cast<unsigned>(w)) dst_be[ly * dst_stride + lx] = col;
                            }
                        }
                    }
                }
            }
        }
    }

    const bool dark_bg = (cur_bg_ == Backdrop::OledSpotlight);
    const uint16_t fg_be = dark_bg ? bswap16(pack565(255, 240, 180)) : bswap16(pack565(255, 255, 255));
    const uint16_t ol_be = dark_bg ? bswap16(pack565(20, 14, 10)) : bswap16(pack565(68, 44, 24));
    auto drawTxt = [&](int screen_y, const char* txt) {
        if (!txt || !txt[0]) return;
        constexpr int scale = 2;
        if (screen_y + 7 * scale + 2 < y0 || screen_y - 2 >= y0 + h) return;
        const int len = static_cast<int>(std::strlen(txt));
        const int start_x = (kScreenW - (len * 6 * scale - scale)) / 2;
        for (int pass = 0; pass < 2; ++pass) {
            const uint16_t col = (pass == 0) ? ol_be : fg_be;
            for (int ci = 0; ci < len; ++ci) {
                const uint8_t* cols = find_glyph(txt[ci]);
                const int gx = start_x + ci * 6 * scale;
                for (int c = 0; c < 5; ++c) {
                    const uint8_t bits = cols[c];
                    if (!bits) continue;
                    for (int r = 0; r < 7; ++r) {
                        if (!(bits & (1u << r))) continue;
                        const int px = gx + c * scale;
                        const int py = screen_y + r * scale;
                        const int o0 = (pass == 0) ? -1 : 0;
                        const int o1 = (pass == 0) ? scale : (scale - 1);
                        for (int oy = o0; oy <= o1; ++oy) {
                            const int ly = py + oy - y0;
                            if (static_cast<unsigned>(ly) >= static_cast<unsigned>(h)) continue;
                            for (int ox = o0; ox <= o1; ++ox) {
                                const int lx = px + ox - x0;
                                if (static_cast<unsigned>(lx) < static_cast<unsigned>(w)) dst_be[ly * dst_stride + lx] = col;
                            }
                        }
                    }
                }
            }
        }
    };
    if (ov.show_banner && ov.banner_text[0]) drawTxt(38, ov.banner_text);
    if (ov.show_hud && ov.fps_text[0]) drawTxt(412, ov.fps_text);
}

} // namespace clay3d
