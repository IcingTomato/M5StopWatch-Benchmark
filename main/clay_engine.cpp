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
    {':', {0x00,0x36,0x36,0x00,0x00}},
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
    {'K', {0x7F,0x08,0x14,0x22,0x41}},
    {'L', {0x7F,0x40,0x40,0x40,0x40}},
    {'M', {0x7F,0x02,0x0C,0x02,0x7F}},
    {'N', {0x7F,0x04,0x08,0x10,0x7F}},
    {'O', {0x3E,0x41,0x41,0x41,0x3E}},
    {'P', {0x7F,0x09,0x09,0x09,0x06}},
    {'R', {0x7F,0x09,0x19,0x29,0x46}},
    {'S', {0x46,0x49,0x49,0x49,0x31}},
    {'T', {0x01,0x01,0x7F,0x01,0x01}},
    {'U', {0x3F,0x40,0x40,0x40,0x3F}},
    {'V', {0x1F,0x20,0x40,0x20,0x1F}},
    {'W', {0x3F,0x40,0x38,0x40,0x3F}},
    {'X', {0x63,0x14,0x08,0x14,0x63}},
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

// Ultra-lean constant-slope 1D Gouraud span rasterizer (ONLY z + lit -> ~10 cycles/px, 100% IRAM!)
static inline void IRAM_ATTR rasterGouraudHalf(
    int ys, int ye, int x0, int y0, int x1_lim, int w, int dst_stride, int ref_x,
    float xL_start, float dxL, float xR_start, float dxR,
    float va_sx, float va_sy, float va_z, float va_l,
    float dz_dx_f, float dz_dy_f, float dl_dx_f, float dl_dy_f,
    int32_t dz_dx, int32_t dz_dy, int32_t dl_dx, int32_t dl_dy,
    const uint16_t* pal, uint16_t* zb, uint16_t* dst_be)
{
    int32_t xLf = static_cast<int32_t>(xL_start * 65536.0f);
    int32_t xRf = static_cast<int32_t>(xR_start * 65536.0f);
    const int32_t dxLf = static_cast<int32_t>(dxL * 65536.0f);
    const int32_t dxRf = static_cast<int32_t>(dxR * 65536.0f);

    const float rx_rel = (static_cast<float>(ref_x) + 0.5f) - va_sx;
    const float ry_rel = (static_cast<float>(ys) + 0.5f) - va_sy;
    int32_t z_row = static_cast<int32_t>((va_z + dz_dx_f * rx_rel + dz_dy_f * ry_rel) * 16384.0f);
    int32_t l_row = static_cast<int32_t>((va_l + dl_dx_f * rx_rel + dl_dy_f * ry_rel) * 65536.0f);

    for (int y = ys; y <= ye; ++y) {
        int sx0 = (xLf + 0x7FFF) >> 16;
        int sx1 = ((xRf + 0x7FFF) >> 16) - 1;
        xLf += dxLf;
        xRf += dxRf;
        if (sx0 < x0) sx0 = x0;
        if (sx1 > x1_lim) sx1 = x1_lim;

        if (sx0 <= sx1) {
            const int dx = sx0 - ref_x;
            int32_t zf = z_row + dx * dz_dx;
            int32_t lf = l_row + dx * dl_dx;
            const int ly = y - y0;
            const int lx0 = sx0 - x0;
            uint16_t* zp = zb + ly * w + lx0;
            uint16_t* cp = dst_be + ly * dst_stride + lx0;
            for (int n = sx1 - sx0 + 1; n > 0; --n, ++zp, ++cp) {
                const uint16_t z = static_cast<uint16_t>(zf >> 14);
                if (z < *zp) {
                    *zp = z;
                    *cp = pal[clampi(lf >> 16, 0, 255)];
                }
                zf += dz_dx;
                lf += dl_dx;
            }
        }
        z_row += dz_dy;
        l_row += dl_dy;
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

    for (int i = 0; i < 2; ++i) {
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

    if (!zbuf_[0] || !zbuf_[1] || !sverts_ || !bin_tri_ || !cull_[0].tri || !cull_[1].tri) {
        ESP_LOGE(kTag, "Memory allocation failed");
        return false;
    }

    for (int i = 0; i < kNumStrips; ++i) {
        const int y0 = i * kStripH;
        const int h = std::min(kStripH, kScreenH - y0);
        for (int y = y0; y < y0 + h && y < kScreenH; ++y) y_to_sub_[y] = static_cast<uint8_t>(i);
    }

    buildPalettes();
    ESP_LOGI(kTag, "TurboV5-GOURAUD Benchmark ready: %d verts, %d tris, 2.5KB LUTs, sram=%d/%d, free_int=%u KB",
             dog_mesh::kVertCount, dog_mesh::kTriCount,
             sram_verts_ ? 1 : 0, sram_tris_ ? 1 : 0,
             static_cast<unsigned>(heap_caps_get_free_size(MALLOC_CAP_INTERNAL) / 1024));
    return true;
}

void ClayEngine::buildPalettes() {
    // Smooth 256-level warm-subsurface velvet Gouraud ramps matching our approved studio colors!
    for (int i = 0; i < 256; ++i) {
        const float t = static_cast<float>(i) * (1.0f / 255.0f);
        // 0: Golden Yellow (deep warm orange-gold shadow -> vivid golden yellow -> sunny velvet rim!)
        {
            const float r = clampf(155.0f + 115.0f * std::pow(t, 0.55f), 0.0f, 255.0f);
            const float g = clampf(82.0f  + 156.0f * std::pow(t, 0.88f), 0.0f, 255.0f);
            const float b = clampf(4.0f   + 36.0f  * (t * t),            0.0f, 255.0f);
            pal_[0][i] = bswap16(pack565(static_cast<int>(r + 0.5f), static_cast<int>(g + 0.5f), static_cast<int>(b + 0.5f)));
        }
        // 1: Velvet Matte Black Nose
        {
            const float r = clampf(12.0f + 42.0f * t, 0.0f, 255.0f);
            const float g = clampf(9.0f  + 30.0f * t, 0.0f, 255.0f);
            const float b = clampf(8.0f  + 28.0f * t, 0.0f, 255.0f);
            pal_[1][i] = bswap16(pack565(static_cast<int>(r + 0.5f), static_cast<int>(g + 0.5f), static_cast<int>(b + 0.5f)));
        }
        // 2: Crisp Pure White 3D Eye Dome
        {
            const float r = clampf(198.0f + 57.0f * t, 0.0f, 255.0f);
            const float g = clampf(196.0f + 59.0f * t, 0.0f, 255.0f);
            const float b = clampf(196.0f + 59.0f * t, 0.0f, 255.0f);
            pal_[2][i] = bswap16(pack565(static_cast<int>(r + 0.5f), static_cast<int>(g + 0.5f), static_cast<int>(b + 0.5f)));
        }
        // 3: Pure Solid Matte Black Pupil (ZERO white catchlight!)
        {
            const float r = clampf(12.0f + 16.0f * t, 0.0f, 255.0f);
            const float g = clampf(11.0f + 15.0f * t, 0.0f, 255.0f);
            const float b = clampf(12.0f + 16.0f * t, 0.0f, 255.0f);
            pal_[3][i] = bswap16(pack565(static_cast<int>(r + 0.5f), static_cast<int>(g + 0.5f), static_cast<int>(b + 0.5f)));
        }
        // 4: Warm Buttercream Belly Oval
        {
            const float r = clampf(184.0f + 74.0f  * std::pow(t, 0.60f), 0.0f, 255.0f);
            const float g = clampf(152.0f + 102.0f * std::pow(t, 0.80f), 0.0f, 255.0f);
            const float b = clampf(72.0f  + 118.0f * std::pow(t, 1.05f), 0.0f, 255.0f);
            pal_[4][i] = bswap16(pack565(static_cast<int>(r + 0.5f), static_cast<int>(g + 0.5f), static_cast<int>(b + 0.5f)));
        }
    }
}

void ClayEngine::beginPrepare(const AnimState& anim) {
    xf_.t_start_us = esp_timer_get_time();

    const float yaw = anim.yaw_rad;
    const float pitch = clampf(anim.pitch_rad, -0.70f, 0.85f);
    const float cy = std::cos(yaw), sy = std::sin(yaw);
    const float cp = std::cos(pitch), sp = std::sin(pitch);

    const float cam_dist = 3.24f;
    const float focal = 518.0f;
    const float obj_cy = 0.82f;
    const float ps = dog_mesh::kPosScale;

    // Pre-combine rotation + scale + focal for rigid benchmark model (ZERO branches per vertex!)
    xf_.m00 = focal * (cy * ps);
    xf_.m01 = 0.0f;
    xf_.m02 = focal * (sy * ps);

    xf_.m10 = -focal * (-sy * sp * ps);
    xf_.m11 = -focal * (cp * ps);
    xf_.m12 = -focal * (-cy * sp * ps);
    xf_.ty  =  focal * (cp * obj_cy);

    xf_.m20 =  cp * sy * ps;
    xf_.m21 = -sp * ps;
    xf_.m22 = -cp * cy * ps;
    xf_.tz  =  cam_dist + sp * obj_cy;

    // Inverse-rotate view-space key, fill, and view vectors into object space ONCE per frame!
    // (Saves rotating every normal -> just 2 dot products in object space!)
    auto invRot = [&](Vec3 v) -> Vec3 {
        // Inverse of pitch (cp, sp) then yaw (cy, sy):
        const float r1x = v.x;
        const float r1y = v.y * cp + v.z * sp;
        const float r1z = -v.y * sp + v.z * cp;
        return {r1x * cy - r1z * sy, r1y, r1x * sy + r1z * cy};
    };
    const Vec3 keyO  = invRot(norm3({-0.38f, 0.62f, 0.68f}));
    const Vec3 fillO = invRot(norm3({ 0.65f, -0.10f, 0.55f}));
    const Vec3 viewO = invRot({0.0f, 0.0f, 1.0f});

    const float ns = 1.0f / 127.0f;
    xf_.lk_x = keyO.x  * ns; xf_.lk_y = keyO.y  * ns; xf_.lk_z = keyO.z  * ns;
    xf_.lf_x = fillO.x * ns; xf_.lf_y = fillO.y * ns; xf_.lf_z = fillO.z * ns;
    xf_.lv_x = viewO.x * ns; xf_.lv_y = viewO.y * ns; xf_.lv_z = viewO.z * ns;
}

void IRAM_ATTR ClayEngine::transformVertsRange(int start_idx, int end_idx) {
    const FrameXform xf = xf_;
    const float cx = kScreenW * 0.5f;
    const float cy_scr = kScreenH * 0.515f;
    const dog_mesh::PackedVert* const kv = sram_verts_
        ? static_cast<const dog_mesh::PackedVert*>(sram_verts_) : dog_mesh::kVerts;
    ScreenVert* const sv_arr = sverts_;

    for (int i = start_idx; i < end_idx; ++i) {
        const dog_mesh::PackedVert v = kv[i];
        const float x = static_cast<float>(v.x);
        const float y = static_cast<float>(v.y);
        const float z = static_cast<float>(v.z);

        const float z_cam = xf.m20 * x + xf.m21 * y + xf.m22 * z + xf.tz;
        const float invZ = 1.0f / z_cam;
        const float scr_x = cx + (xf.m00 * x + xf.m02 * z) * invZ;
        const float scr_y = cy_scr + (xf.m10 * x + xf.m11 * y + xf.m12 * z + xf.ty) * invZ;

        // Object-space studio lighting + velvet Fresnel rim + baked cavity AO (no normal rotation needed!)
        const float nx = static_cast<float>(v.nx);
        const float ny = static_cast<float>(v.ny);
        const float nz = static_cast<float>(v.nz);
        const float ndl = clampf((nx * xf.lk_x + ny * xf.lk_y + nz * xf.lk_z) * 0.52f + 0.52f, 0.0f, 1.0f);
        const float fill = clampf((nx * xf.lf_x + ny * xf.lf_y + nz * xf.lf_z) * 0.5f + 0.5f, 0.0f, 1.0f);
        const float ndv = clampf(nx * xf.lv_x + ny * xf.lv_y + nz * xf.lv_z, 0.0f, 1.0f);
        const float rim = (1.0f - ndv) * (1.0f - ndv);

        // Combine key + soft fill + velvety rim + baked studio AO [0.58..1.0] into smooth 0..255 index!
        const float ao = 0.58f + static_cast<float>(v.ao) * (0.42f / 255.0f);
        float lum = (ndl * ndl * 0.62f + ndl * 0.24f + fill * 0.08f + rim * 0.16f) * ao;
        const int lit = clampi(static_cast<int>(lum * 255.0f + 0.5f), 0, 255);
        const float zn = clampf((z_cam - 1.5f) * (30000.0f / 4.0f), 0.0f, 30000.0f);

        ScreenVert& sv = sv_arr[i];
        sv.sx = scr_x;
        sv.sy = scr_y;
        sv.z16 = static_cast<uint16_t>(zn);
        sv.lit = static_cast<uint8_t>(lit);
        sv.mat = v.mat;
    }
}

void IRAM_ATTR ClayEngine::computeDynamicSplitX() {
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

void IRAM_ATTR ClayEngine::renderSubStrip(int core_id, int tile_idx, int x0, int y0, int w, int h,
                                          int dst_stride, uint16_t* dst_be, const FrameOverlay& ov,
                                          uint32_t* out_bg_us, uint32_t* out_tri_us) const {
    if (w <= 0 || h <= 0) return;
    const int64_t t_bg0 = esp_timer_get_time();
    uint16_t* const zb = zbuf_[core_id & 1];

    // 1. Clipped Z-clear + pure AMOLED #000000 black memset (zero background math!)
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

    const size_t row_bytes = static_cast<size_t>(w) * sizeof(uint16_t);
    for (int ly = 0; ly < h; ++ly) {
        std::memset(dst_be + ly * dst_stride, 0, row_bytes);
    }

    const int64_t t_tri0 = esp_timer_get_time();
    if (out_bg_us) *out_bg_us += static_cast<uint32_t>(t_tri0 - t_bg0);

    // 2. Constant-Slope 1D Gouraud Scanline Rasterizer (2 interpolants: z + lit!)
    const int x1_lim = x0 + w - 1;
    const int y1_lim = y0 + h - 1;

    const ScreenVert* const sv = sverts_;
    const dog_mesh::TriIdx* const kt = sram_tris_
        ? static_cast<const dog_mesh::TriIdx*>(sram_tris_) : dog_mesh::kTris;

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

        const float dl1 = static_cast<float>(vb.lit) - static_cast<float>(va.lit);
        const float dl2 = static_cast<float>(vc.lit) - static_cast<float>(va.lit);
        const float dl_dx_f = dl1 * dw1_dx + dl2 * dw2_dx;
        const float dl_dy_f = dl1 * dw1_dy + dl2 * dw2_dy;

        const int32_t dz_dx = static_cast<int32_t>(dz_dx_f * 16384.0f);
        const int32_t dz_dy = static_cast<int32_t>(dz_dy_f * 16384.0f);
        const int32_t dl_dx = static_cast<int32_t>(dl_dx_f * 65536.0f);
        const int32_t dl_dy = static_cast<int32_t>(dl_dy_f * 65536.0f);

        const uint16_t* const pal = pal_[va.mat < 5 ? va.mat : 0];

        const float dx02 = (p2->sx - p0->sx) / dy02;
        const float x_mid = p0->sx + (p1->sy - p0->sy) * dx02;
        const bool long_is_left = (x_mid < p1->sx);

        const int y_top_s = std::max(y0, fast_ceil_m05(p0->sy));
        const int y_mid_i = fast_ceil_m05(p1->sy);
        const int y_bot_e = std::min(y1_lim, fast_ceil_m05(p2->sy) - 1);
        const int ref_x = std::max(x0, static_cast<int>(min_xf));

        const int y_top_e = std::min(y1_lim, y_mid_i - 1);
        const float dy01 = p1->sy - p0->sy;
        if (y_top_s <= y_top_e && dy01 > 1e-5f) {
            const float dx01 = (p1->sx - p0->sx) / dy01;
            const float dy_s = (static_cast<float>(y_top_s) + 0.5f) - p0->sy;
            const float xA = p0->sx + dy_s * dx02;
            const float xB = p0->sx + dy_s * dx01;
            rasterGouraudHalf(y_top_s, y_top_e, x0, y0, x1_lim, w, dst_stride, ref_x,
                              long_is_left ? xA : xB, long_is_left ? dx02 : dx01,
                              long_is_left ? xB : xA, long_is_left ? dx01 : dx02,
                              va.sx, va.sy, static_cast<float>(va.z16), static_cast<float>(va.lit),
                              dz_dx_f, dz_dy_f, dl_dx_f, dl_dy_f,
                              dz_dx, dz_dy, dl_dx, dl_dy,
                              pal, zb, dst_be);
        }

        const int y_bot_s = std::max(y0, y_mid_i);
        const float dy12 = p2->sy - p1->sy;
        if (y_bot_s <= y_bot_e && dy12 > 1e-5f) {
            const float dx12 = (p2->sx - p1->sx) / dy12;
            const float y_c = static_cast<float>(y_bot_s) + 0.5f;
            const float xA = p0->sx + (y_c - p0->sy) * dx02;
            const float xB = p1->sx + (y_c - p1->sy) * dx12;
            rasterGouraudHalf(y_bot_s, y_bot_e, x0, y0, x1_lim, w, dst_stride, ref_x,
                              long_is_left ? xA : xB, long_is_left ? dx02 : dx12,
                              long_is_left ? xB : xA, long_is_left ? dx12 : dx02,
                              va.sx, va.sy, static_cast<float>(va.z16), static_cast<float>(va.lit),
                              dz_dx_f, dz_dy_f, dl_dx_f, dl_dy_f,
                              dz_dx, dz_dy, dl_dx, dl_dy,
                              pal, zb, dst_be);
        }
    }

    if (out_tri_us) *out_tri_us += static_cast<uint32_t>(esp_timer_get_time() - t_tri0);

    // 3. Clean M5-Benchmark style HUD (top title + subtitle, bottom bold FPS)
    if (ov.show_hud) {
        auto drawTxt = [&](int screen_y, int scale, const char* txt, uint16_t fg_be) {
            if (!txt || !txt[0]) return;
            if (screen_y + 7 * scale < y0 || screen_y >= y0 + h) return;
            const int len = static_cast<int>(std::strlen(txt));
            const int start_x = (kScreenW - (len * 6 * scale - scale)) / 2;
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
                        for (int oy = 0; oy < scale; ++oy) {
                            const int ly = py + oy - y0;
                            if (static_cast<unsigned>(ly) >= static_cast<unsigned>(h)) continue;
                            for (int ox = 0; ox < scale; ++ox) {
                                const int lx = px + ox - x0;
                                if (static_cast<unsigned>(lx) < static_cast<unsigned>(w)) {
                                    dst_be[ly * dst_stride + lx] = fg_be;
                                }
                            }
                        }
                    }
                }
            }
        };
        const uint16_t gold_be = bswap16(pack565(255, 214, 72));
        const uint16_t dim_be  = bswap16(pack565(148, 156, 170));
        const uint16_t fps_be  = bswap16(pack565(120, 255, 168));
        drawTxt(30, 2, ov.title_text, gold_be);
        drawTxt(50, 1, ov.sub_text, dim_be);
        drawTxt(412, 2, ov.fps_text, fps_be);
    }
}

} // namespace clay3d
