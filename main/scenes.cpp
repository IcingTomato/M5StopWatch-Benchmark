#include "scenes.h"
#include "hud_font.h"

#include <esp_heap_caps.h>
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>

namespace glx {

namespace {

using raw_hw::kScreenH;
using raw_hw::kScreenW;
using raw_hw::rgb565be;

constexpr float kPi      = 3.14159265359f;
constexpr float kDeg2Rad = kPi / 180.0f;
constexpr int kCx        = kScreenW / 2; // 234 (even)
constexpr int kCy        = kScreenH / 2; // 233

// Authentic OpenGL light for Teapot & Cube: pos = { 5.0, 5.0, 10.0, 0.0 } (+Y down in screen space).
constexpr float kLightX =  0.408248f;
constexpr float kLightY = -0.408248f;
constexpr float kLightZ = -0.816497f;

// Key light for GLXGEARS tuned for front-left orbit (roty=+30°): keeps front faces evenly lit
// across the full orbit sway with smooth shading transitions on rotating teeth.
constexpr float kGearLightX = -0.28f;
constexpr float kGearLightY = -0.34f;
constexpr float kGearLightZ = -0.90f;

inline uint32_t pack2(uint16_t c)
{
    return static_cast<uint32_t>(c) | (static_cast<uint32_t>(c) << 16);
}

// Use compiler -ffast-math reciprocal for / (empirically faster & smaller I-cache than hand-rolled Newton on LX7).
inline float fast_rcp(float x)
{
    return 1.0f / x;
}

// Fast 1/span LUT (q16) for Gouraud scanlines — uint32_t so span=1 stores exact 65536 without 16-bit wrap!
static uint32_t g_inv_span_q16[512]{};
// Fast sphere chord LUTs for Boing Ball (eliminates sqrt/atan2/asin/floor per pixel!).
static float    g_boing_cos[256]{};
static float    g_boing_asin[256]{};

inline float fast_rsqrt(float x)
{
    const float xhalf = 0.5f * x;
    uint32_t i;
    std::memcpy(&i, &x, sizeof(i));
    i = 0x5F375A86u - (i >> 1);
    float y;
    std::memcpy(&y, &i, sizeof(y));
    return y * (1.5f - xhalf * y * y);
}

// 2x2 ordered Bayer thresholds (0..3) — high-frequency pattern turns RGB565 into silky 124/252/124-level gradients
// with ZERO per-pixel floating-point math (single table load per pixel!).
static constexpr uint8_t kBayer2[4] = {0, 2, 3, 1};

inline void fill_tri_z_dither2(uint16_t* dst, uint16_t* zbuf, int sx, int sy, int sw, int sh,
                               int x0, int y0, int z0, int x1, int y1, int z1, int x2, int y2, int z2,
                               uint16_t c00, uint16_t c01, uint16_t c10, uint16_t c11)
{
    if (y0 > y1) { std::swap(y0, y1); std::swap(x0, x1); std::swap(z0, z1); }
    if (y1 > y2) { std::swap(y1, y2); std::swap(x1, x2); std::swap(z1, z2); }
    if (y0 > y1) { std::swap(y0, y1); std::swap(x0, x1); std::swap(z0, z1); }
    const int strip_end = sy + sh;
    if (y2 < sy || y0 >= strip_end || y0 == y2) return;

    const int dy02 = y2 - y0;
    const int dy01 = y1 - y0;
    const int area = (x1 - x0) * dy02 - (x2 - x0) * dy01;
    if (area == 0) return;
    const float inv_area = 1.0f / static_cast<float>(area);
    const int32_t dz_dx = static_cast<int32_t>(
        static_cast<float>((z1 - z0) * dy02 - (z2 - z0) * dy01) * 1024.0f * inv_area);
    const bool long_is_left = (area > 0);

    const int32_t inv02 = (dy02 < 512) ? static_cast<int32_t>(g_inv_span_q16[dy02]) : (65536 / dy02);
    const int32_t dx02 = ((x2 - x0) * inv02) >> 4;
    const int32_t dz02 = ((z2 - z0) * inv02) >> 6;
    const int row_start = std::max(y0, sy);
    const int row_end   = std::min(y2, strip_end - 1);
    const int x_max     = sx + sw - 1;

    auto draw_span = [&](int y, int32_t xl_fp, int32_t zl_fp, int32_t xr_fp) {
        int l = xl_fp >> 12, r = xr_fp >> 12;
        if (r < sx || l > x_max || l > r) return;
        int32_t z_cur = zl_fp;
        if (l < sx) { z_cur += dz_dx * (sx - l); l = sx; }
        if (r > x_max) r = x_max;
        const int off = (y - sy) * sw + (l - sx);
        uint16_t* p = dst + off;
        uint16_t* zp = zbuf + off;
        const uint16_t ce = (y & 1) ? c10 : c00;
        const uint16_t co = (y & 1) ? c11 : c01;
        uint16_t cur = (l & 1) ? co : ce;
        uint16_t nxt = (l & 1) ? ce : co;
        for (int x = l; x <= r; ++x) {
            const uint16_t z16 = static_cast<uint16_t>(z_cur >> 10);
            if (z16 < *zp) { *zp = z16; *p = cur; }
            std::swap(cur, nxt);
            ++p; ++zp; z_cur += dz_dx;
        }
    };

    if (dy01 > 0 && row_start < y1) {
        const int32_t inv01 = (dy01 < 512) ? static_cast<int32_t>(g_inv_span_q16[dy01]) : (65536 / dy01);
        const int32_t dx01 = ((x1 - x0) * inv01) >> 4;
        const int32_t dz01 = ((z1 - z0) * inv01) >> 6;
        const int t_end = std::min(y1 - 1, row_end);
        const int skip = row_start - y0;
        int32_t xa = (x0 << 12) + dx02 * skip, za = (z0 << 10) + dz02 * skip;
        int32_t xb = (x0 << 12) + dx01 * skip, zb = (z0 << 10) + dz01 * skip;
        if (long_is_left) {
            for (int y = row_start; y <= t_end; ++y) {
                draw_span(y, xa, za, xb);
                xa += dx02; za += dz02; xb += dx01;
            }
        } else {
            for (int y = row_start; y <= t_end; ++y) {
                draw_span(y, xb, zb, xa);
                xa += dx02; xb += dx01; zb += dz01;
            }
        }
    }
    const int dy12 = y2 - y1;
    if (dy12 > 0 && row_end >= y1) {
        const int32_t inv12 = (dy12 < 512) ? static_cast<int32_t>(g_inv_span_q16[dy12]) : (65536 / dy12);
        const int32_t dx12 = ((x2 - x1) * inv12) >> 4;
        const int32_t dz12 = ((z2 - z1) * inv12) >> 6;
        const int b_start = std::max(y1, sy);
        const int skip_a = b_start - y0, skip_b = b_start - y1;
        int32_t xa = (x0 << 12) + dx02 * skip_a, za = (z0 << 10) + dz02 * skip_a;
        int32_t xb = (x1 << 12) + dx12 * skip_b, zb = (z1 << 10) + dz12 * skip_b;
        if (long_is_left) {
            for (int y = b_start; y <= row_end; ++y) {
                draw_span(y, xa, za, xb);
                xa += dx02; za += dz02; xb += dx12;
            }
        } else {
            for (int y = b_start; y <= row_end; ++y) {
                draw_span(y, xb, zb, xa);
                xa += dx02; xb += dx12; zb += dz12;
            }
        }
    }
}

// Smooth 256-level Gouraud Z-buffered triangle with zero-math 2x2 Bayer LUT (1 load per pixel!).
inline void fill_tri_gouraud_z_dither2(uint16_t* dst, uint16_t* zbuf, int sx, int sy, int sw, int sh,
                                       int x0, int y0, int z0, int s0,
                                       int x1, int y1, int z1, int s1,
                                       int x2, int y2, int z2, int s2,
                                       const uint16_t* gear_lut4x256)
{
    if (y0 > y1) { std::swap(y0, y1); std::swap(x0, x1); std::swap(z0, z1); std::swap(s0, s1); }
    if (y1 > y2) { std::swap(y1, y2); std::swap(x1, x2); std::swap(z1, z2); std::swap(s1, s2); }
    if (y0 > y1) { std::swap(y0, y1); std::swap(x0, x1); std::swap(z0, z1); std::swap(s0, s1); }
    const int strip_end = sy + sh;
    if (y2 < sy || y0 >= strip_end || y0 == y2) return;

    const int dy02 = y2 - y0;
    const int dy01 = y1 - y0;
    const int area = (x1 - x0) * dy02 - (x2 - x0) * dy01;
    if (area == 0) return;
    const float inv_area = 1.0f / static_cast<float>(area);
    const int32_t dz_dx = static_cast<int32_t>(
        static_cast<float>((z1 - z0) * dy02 - (z2 - z0) * dy01) * 1024.0f * inv_area);
    const int32_t ds_dx = static_cast<int32_t>(
        static_cast<float>((s1 - s0) * dy02 - (s2 - s0) * dy01) * 4096.0f * inv_area);
    const bool long_is_left = (area > 0);

    const int32_t inv02 = (dy02 < 512) ? static_cast<int32_t>(g_inv_span_q16[dy02]) : (65536 / dy02);
    const int32_t dx02 = ((x2 - x0) * inv02) >> 4;
    const int32_t dz02 = ((z2 - z0) * inv02) >> 6;
    const int32_t ds02 = ((s2 - s0) * inv02) >> 4;
    const int row_start = std::max(y0, sy);
    const int row_end   = std::min(y2, strip_end - 1);
    const int x_max     = sx + sw - 1;

    auto draw_span = [&](int y, int32_t xl_fp, int32_t zl_fp, int32_t sl_fp, int32_t xr_fp) {
        int l = xl_fp >> 12, r = xr_fp >> 12;
        if (r < sx || l > x_max || l > r) return;
        int32_t z_cur = zl_fp, s_cur = sl_fp;
        if (l < sx) {
            const int clip = sx - l;
            z_cur += dz_dx * clip;
            s_cur += ds_dx * clip;
            l = sx;
        }
        if (r > x_max) r = x_max;
        const int off = (y - sy) * sw + (l - sx);
        uint16_t* p = dst + off;
        uint16_t* zp = zbuf + off;
        const uint16_t* p0 = gear_lut4x256 + ((y & 1) << 9);
        const uint16_t* p1 = p0 + 256;
        for (int x = l; x <= r; ++x) {
            const uint16_t z16 = static_cast<uint16_t>(z_cur >> 10);
            if (z16 < *zp) {
                *zp = z16;
                int idx = s_cur >> 12;
                if (idx < 0) idx = 0; else if (idx > 255) idx = 255;
                *p = (x & 1) ? p1[idx] : p0[idx];
            }
            ++p; ++zp; z_cur += dz_dx; s_cur += ds_dx;
        }
    };

    if (dy01 > 0 && row_start < y1) {
        const int32_t inv01 = (dy01 < 512) ? static_cast<int32_t>(g_inv_span_q16[dy01]) : (65536 / dy01);
        const int32_t dx01 = ((x1 - x0) * inv01) >> 4;
        const int32_t dz01 = ((z1 - z0) * inv01) >> 6;
        const int32_t ds01 = ((s1 - s0) * inv01) >> 4;
        const int t_end = std::min(y1 - 1, row_end);
        const int skip = row_start - y0;
        int32_t xa = (x0 << 12) + dx02 * skip, za = (z0 << 10) + dz02 * skip, sa = (s0 << 12) + ds02 * skip;
        int32_t xb = (x0 << 12) + dx01 * skip, zb = (z0 << 10) + dz01 * skip, sb = (s0 << 12) + ds01 * skip;
        if (long_is_left) {
            for (int y = row_start; y <= t_end; ++y) {
                draw_span(y, xa, za, sa, xb);
                xa += dx02; za += dz02; sa += ds02; xb += dx01;
            }
        } else {
            for (int y = row_start; y <= t_end; ++y) {
                draw_span(y, xb, zb, sb, xa);
                xa += dx02; xb += dx01; zb += dz01; sb += ds01;
            }
        }
    }
    const int dy12 = y2 - y1;
    if (dy12 > 0 && row_end >= y1) {
        const int32_t inv12 = (dy12 < 512) ? static_cast<int32_t>(g_inv_span_q16[dy12]) : (65536 / dy12);
        const int32_t dx12 = ((x2 - x1) * inv12) >> 4;
        const int32_t dz12 = ((z2 - z1) * inv12) >> 6;
        const int32_t ds12 = ((s2 - s1) * inv12) >> 4;
        const int b_start = std::max(y1, sy);
        const int sa_skip = b_start - y0, sb_skip = b_start - y1;
        int32_t xa = (x0 << 12) + dx02 * sa_skip, za = (z0 << 10) + dz02 * sa_skip, sa = (s0 << 12) + ds02 * sa_skip;
        int32_t xb = (x1 << 12) + dx12 * sb_skip, zb = (z1 << 10) + dz12 * sb_skip, sb = (s1 << 12) + ds12 * sb_skip;
        if (long_is_left) {
            for (int y = b_start; y <= row_end; ++y) {
                draw_span(y, xa, za, sa, xb);
                xa += dx02; za += dz02; sa += ds02; xb += dx12;
            }
        } else {
            for (int y = b_start; y <= row_end; ++y) {
                draw_span(y, xb, zb, sb, xa);
                xa += dx02; xb += dx12; zb += dz12; sb += ds12;
            }
        }
    }
}

// True glShadeModel(GL_SMOOTH) Gouraud-shaded Z-buffered triangle rasterizer:
// Constant planar dz_dx / ds_dx & left/right edge hoisted ONCE per triangle (zero per-row divides/64-bit muls/swaps!).
inline void fill_tri_gouraud_z(uint16_t* dst, uint16_t* zbuf, int sx, int sy, int sw, int sh,
                               int x0, int y0, int z0, int s0,
                               int x1, int y1, int z1, int s1,
                               int x2, int y2, int z2, int s2,
                               const uint16_t* pal64)
{
    if (y0 > y1) { std::swap(y0, y1); std::swap(x0, x1); std::swap(z0, z1); std::swap(s0, s1); }
    if (y1 > y2) { std::swap(y1, y2); std::swap(x1, x2); std::swap(z1, z2); std::swap(s1, s2); }
    if (y0 > y1) { std::swap(y0, y1); std::swap(x0, x1); std::swap(z0, z1); std::swap(s0, s1); }
    const int strip_end = sy + sh;
    if (y2 < sy || y0 >= strip_end || y0 == y2) return;

    const int dy02 = y2 - y0;
    const int dy01 = y1 - y0;
    const int area = (x1 - x0) * dy02 - (x2 - x0) * dy01;
    if (area == 0) return;
    const float inv_area = 1.0f / static_cast<float>(area);
    const int32_t dz_dx = static_cast<int32_t>(
        static_cast<float>((z1 - z0) * dy02 - (z2 - z0) * dy01) * 1024.0f * inv_area);
    const int32_t ds_dx = static_cast<int32_t>(
        static_cast<float>((s1 - s0) * dy02 - (s2 - s0) * dy01) * 4096.0f * inv_area);
    const bool long_is_left = (area > 0);

    const int32_t inv02 = (dy02 < 512) ? static_cast<int32_t>(g_inv_span_q16[dy02]) : (65536 / dy02);
    const int32_t dx02 = ((x2 - x0) * inv02) >> 4;
    const int32_t dz02 = ((z2 - z0) * inv02) >> 6;
    const int32_t ds02 = ((s2 - s0) * inv02) >> 4;
    const int row_start = std::max(y0, sy);
    const int row_end   = std::min(y2, strip_end - 1);
    const int x_max     = sx + sw - 1;

    auto draw_span = [&](int y, int32_t xl_fp, int32_t zl_fp, int32_t sl_fp, int32_t xr_fp) {
        int l = xl_fp >> 12, r = xr_fp >> 12;
        if (r < sx || l > x_max || l > r) return;
        int32_t z_cur = zl_fp, s_cur = sl_fp;
        if (l < sx) {
            const int clip = sx - l;
            z_cur += dz_dx * clip;
            s_cur += ds_dx * clip;
            l = sx;
        }
        if (r > x_max) r = x_max;
        const int off = (y - sy) * sw + (l - sx);
        uint16_t* p = dst + off;
        uint16_t* zp = zbuf + off;
        for (int x = l; x <= r; ++x) {
            const uint16_t z16 = static_cast<uint16_t>(z_cur >> 10);
            if (z16 < *zp) {
                *zp = z16;
                int idx = s_cur >> 12;
                if (idx < 0) idx = 0;
                else if (idx > 63) idx = 63;
                *p = pal64[idx];
            }
            ++p; ++zp; z_cur += dz_dx; s_cur += ds_dx;
        }
    };

    if (dy01 > 0 && row_start < y1) {
        const int32_t inv01 = (dy01 < 512) ? static_cast<int32_t>(g_inv_span_q16[dy01]) : (65536 / dy01);
        const int32_t dx01 = ((x1 - x0) * inv01) >> 4;
        const int32_t dz01 = ((z1 - z0) * inv01) >> 6;
        const int32_t ds01 = ((s1 - s0) * inv01) >> 4;
        const int t_end = std::min(y1 - 1, row_end);
        const int skip = row_start - y0;
        int32_t xa = (x0 << 12) + dx02 * skip, za = (z0 << 10) + dz02 * skip, sa = (s0 << 12) + ds02 * skip;
        int32_t xb = (x0 << 12) + dx01 * skip, zb = (z0 << 10) + dz01 * skip, sb = (s0 << 12) + ds01 * skip;
        if (long_is_left) {
            for (int y = row_start; y <= t_end; ++y) {
                draw_span(y, xa, za, sa, xb);
                xa += dx02; za += dz02; sa += ds02; xb += dx01;
            }
        } else {
            for (int y = row_start; y <= t_end; ++y) {
                draw_span(y, xb, zb, sb, xa);
                xa += dx02; xb += dx01; zb += dz01; sb += ds01;
            }
        }
    }
    const int dy12 = y2 - y1;
    if (dy12 > 0 && row_end >= y1) {
        const int32_t inv12 = (dy12 < 512) ? static_cast<int32_t>(g_inv_span_q16[dy12]) : (65536 / dy12);
        const int32_t dx12 = ((x2 - x1) * inv12) >> 4;
        const int32_t dz12 = ((z2 - z1) * inv12) >> 6;
        const int32_t ds12 = ((s2 - s1) * inv12) >> 4;
        const int b_start = std::max(y1, sy);
        const int sa_skip = b_start - y0, sb_skip = b_start - y1;
        int32_t xa = (x0 << 12) + dx02 * sa_skip, za = (z0 << 10) + dz02 * sa_skip, sa = (s0 << 12) + ds02 * sa_skip;
        int32_t xb = (x1 << 12) + dx12 * sb_skip, zb = (z1 << 10) + dz12 * sb_skip, sb = (s1 << 12) + ds12 * sb_skip;
        if (long_is_left) {
            for (int y = b_start; y <= row_end; ++y) {
                draw_span(y, xa, za, sa, xb);
                xa += dx02; za += dz02; sa += ds02; xb += dx12;
            }
        } else {
            for (int y = b_start; y <= row_end; ++y) {
                draw_span(y, xb, zb, sb, xa);
                xa += dx02; xb += dx12; zb += dz12; sb += ds12;
            }
        }
    }
}

// Blazing perspective-correct (u/z, v/z, 1/z) rasterizer reading pre-lit 64x64 face texture:
// Reuses right-edge reciprocal across consecutive 32-px affine chunks (halves FP divides!).
inline void fill_tri_tex_prelit(uint16_t* dst, int sx, int sy, int sw, int sh,
                                int x0, int y0, float w0, float u0, float v0,
                                int x1, int y1, float w1, float u1, float v1,
                                int x2, int y2, float w2, float u2, float v2,
                                const uint16_t* lit_tex64)
{
    if (y0 > y1) { std::swap(y0,y1); std::swap(x0,x1); std::swap(w0,w1); std::swap(u0,u1); std::swap(v0,v1); }
    if (y1 > y2) { std::swap(y1,y2); std::swap(x1,x2); std::swap(w1,w2); std::swap(u1,u2); std::swap(v1,v2); }
    if (y0 > y1) { std::swap(y0,y1); std::swap(x0,x1); std::swap(w0,w1); std::swap(u0,u1); std::swap(v0,v1); }
    const int strip_end = sy + sh;
    if (y2 < sy || y0 >= strip_end || y0 == y2) return;

    const float inv_dy02 = 1.0f / static_cast<float>(y2 - y0);
    const float dx02 = (x2 - x0) * inv_dy02, dw02 = (w2 - w0) * inv_dy02, du02 = (u2 - u0) * inv_dy02, dv02 = (v2 - v0) * inv_dy02;
    const int row_start = std::max(y0, sy), row_end = std::min(y2, strip_end - 1), x_max = sx + sw - 1;

    auto draw_span = [&](int y, float xa, float wa, float ua, float va, float xb, float wb, float ub, float vb) {
        if (xa > xb) { std::swap(xa,xb); std::swap(wa,wb); std::swap(ua,ub); std::swap(va,vb); }
        int l = static_cast<int>(xa), r = static_cast<int>(xb);
        if (r < sx || l > x_max || r <= l) return;

        const float inv_dx = 1.0f / (xb - xa);
        const float dw = (wb - wa) * inv_dx, du = (ub - ua) * inv_dx, dv = (vb - va) * inv_dx;
        if (l < sx) {
            const float clip = static_cast<float>(sx - l);
            wa += dw * clip; ua += du * clip; va += dv * clip; l = sx;
        }
        if (r > x_max) r = x_max;

        uint16_t* p = dst + (y - sy) * sw + (l - sx);
        int x = l;
        const float z_init = fast_rcp(wa);
        float tx_a = ua * z_init, ty_a = va * z_init;
        while (x <= r) {
            const int chunk_end = std::min(r, x + 31);
            const int len = chunk_end - x;
            int32_t u_fp = static_cast<int32_t>(tx_a * 65536.0f);
            int32_t v_fp = static_cast<int32_t>(ty_a * 65536.0f);
            int32_t du_fp = 0, dv_fp = 0;
            float tx_b = tx_a, ty_b = ty_a;
            if (len > 0) {
                const float w_next = wa + dw * (len + 1);
                const float u_next = ua + du * (len + 1);
                const float v_next = va + dv * (len + 1);
                const float z_b = fast_rcp(w_next);
                tx_b = u_next * z_b;
                ty_b = v_next * z_b;
                const float inv_step = static_cast<float>(g_inv_span_q16[len + 1]);
                du_fp = static_cast<int32_t>((tx_b - tx_a) * inv_step);
                dv_fp = static_cast<int32_t>((ty_b - ty_a) * inv_step);
                wa = w_next; ua = u_next; va = v_next;
            }
            for (int px = x; px <= chunk_end; ++px) {
                *p++ = lit_tex64[((v_fp >> 10) & 0xFC0u) | ((u_fp >> 16) & 63u)];
                u_fp += du_fp;
                v_fp += dv_fp;
            }
            tx_a = tx_b; ty_a = ty_b;
            x = chunk_end + 1;
        }
    };

    if (y1 > y0 && row_start < y1) {
        const float inv = 1.0f / static_cast<float>(y1 - y0);
        const float dx01 = (x1 - x0) * inv, dw01 = (w1 - w0) * inv, du01 = (u1 - u0) * inv, dv01 = (v1 - v0) * inv;
        const int t_end = std::min(y1 - 1, row_end);
        const float skip = static_cast<float>(row_start - y0);
        float xa = x0 + dx02 * skip, wa = w0 + dw02 * skip, ua = u0 + du02 * skip, va = v0 + dv02 * skip;
        float xb = x0 + dx01 * skip, wb = w0 + dw01 * skip, ub = u0 + du01 * skip, vb = v0 + dv01 * skip;
        for (int y = row_start; y <= t_end; ++y) {
            draw_span(y, xa, wa, ua, va, xb, wb, ub, vb);
            xa += dx02; wa += dw02; ua += du02; va += dv02;
            xb += dx01; wb += dw01; ub += du01; vb += dv01;
        }
    }
    if (y2 > y1 && row_end >= y1) {
        const float inv = 1.0f / static_cast<float>(y2 - y1);
        const float dx12 = (x2 - x1) * inv, dw12 = (w2 - w1) * inv, du12 = (u2 - u1) * inv, dv12 = (v2 - v1) * inv;
        const int b_start = std::max(y1, sy);
        const float sk_a = static_cast<float>(b_start - y0), sk_b = static_cast<float>(b_start - y1);
        float xa = x0 + dx02 * sk_a, wa = w0 + dw02 * sk_a, ua = u0 + du02 * sk_a, va = v0 + dv02 * sk_a;
        float xb = x1 + dx12 * sk_b, wb = w1 + dw12 * sk_b, ub = u1 + du12 * sk_b, vb = v1 + dv12 * sk_b;
        for (int y = b_start; y <= row_end; ++y) {
            draw_span(y, xa, wa, ua, va, xb, wb, ub, vb);
            xa += dx02; wa += dw02; ua += du02; va += dv02;
            xb += dx12; wb += dw12; ub += du12; vb += dv12;
        }
    }
}

// Blazing perspective-free studio MatCap chrome rasterizer (constant planar dz/dx, du/dx, dv/dx hoisted!).
inline void fill_tri_matcap_z(uint16_t* dst, uint16_t* zbuf, int sx, int sy, int sw, int sh,
                              int x0, int y0, int z0, int u0, int v0,
                              int x1, int y1, int z1, int u1, int v1,
                              int x2, int y2, int z2, int u2, int v2,
                              const uint16_t* matcap64)
{
    if (y0 > y1) { std::swap(y0,y1); std::swap(x0,x1); std::swap(z0,z1); std::swap(u0,u1); std::swap(v0,v1); }
    if (y1 > y2) { std::swap(y1,y2); std::swap(x1,x2); std::swap(z1,z2); std::swap(u1,u2); std::swap(v1,v2); }
    if (y0 > y1) { std::swap(y0,y1); std::swap(x0,x1); std::swap(z0,z1); std::swap(u0,u1); std::swap(v0,v1); }
    const int strip_end = sy + sh;
    if (y2 < sy || y0 >= strip_end || y0 == y2) return;

    const int dy02 = y2 - y0, dy01 = y1 - y0;
    const int area = (x1 - x0) * dy02 - (x2 - x0) * dy01;
    if (area == 0) return;
    const float inv_area = 1.0f / static_cast<float>(area);
    const int32_t dz_dx = static_cast<int32_t>(static_cast<float>((z1 - z0) * dy02 - (z2 - z0) * dy01) * 1024.0f * inv_area);
    const int32_t du_dx = static_cast<int32_t>(static_cast<float>((u1 - u0) * dy02 - (u2 - u0) * dy01) * 4096.0f * inv_area);
    const int32_t dv_dx = static_cast<int32_t>(static_cast<float>((v1 - v0) * dy02 - (v2 - v0) * dy01) * 4096.0f * inv_area);
    const bool long_is_left = (area > 0);

    const int32_t inv02 = (dy02 < 512) ? static_cast<int32_t>(g_inv_span_q16[dy02]) : (65536 / dy02);
    const int32_t dx02 = ((x2 - x0) * inv02) >> 4;
    const int32_t dz02 = ((z2 - z0) * inv02) >> 6;
    const int32_t du02 = ((u2 - u0) * inv02) >> 4;
    const int32_t dv02 = ((v2 - v0) * inv02) >> 4;
    const int row_start = std::max(y0, sy), row_end = std::min(y2, strip_end - 1), x_max = sx + sw - 1;

    auto draw_span = [&](int y, int32_t xl, int32_t zl, int32_t ul, int32_t vl, int32_t xr) {
        int l = xl >> 12, r = xr >> 12;
        if (r < sx || l > x_max || l > r) return;
        int32_t zc = zl, uc = ul, vc = vl;
        if (l < sx) {
            const int clip = sx - l;
            zc += dz_dx * clip; uc += du_dx * clip; vc += dv_dx * clip; l = sx;
        }
        if (r > x_max) r = x_max;
        const int off = (y - sy) * sw + (l - sx);
        uint16_t* p = dst + off;
        uint16_t* zp = zbuf + off;
        for (int x = l; x <= r; ++x) {
            const uint16_t z16 = static_cast<uint16_t>(zc >> 10);
            if (z16 < *zp) {
                *zp = z16;
                int ui = uc >> 12; if (ui < 0) ui = 0; else if (ui > 63) ui = 63;
                int vi = vc >> 12; if (vi < 0) vi = 0; else if (vi > 63) vi = 63;
                *p = matcap64[(vi << 6) | ui];
            }
            ++p; ++zp; zc += dz_dx; uc += du_dx; vc += dv_dx;
        }
    };

    if (dy01 > 0 && row_start < y1) {
        const int32_t inv01 = (dy01 < 512) ? static_cast<int32_t>(g_inv_span_q16[dy01]) : (65536 / dy01);
        const int32_t dx01 = ((x1 - x0) * inv01) >> 4, dz01 = ((z1 - z0) * inv01) >> 6;
        const int32_t du01 = ((u1 - u0) * inv01) >> 4, dv01 = ((v1 - v0) * inv01) >> 4;
        const int t_end = std::min(y1 - 1, row_end), skip = row_start - y0;
        int32_t xa = (x0 << 12) + dx02 * skip, za = (z0 << 10) + dz02 * skip, ua = (u0 << 12) + du02 * skip, va = (v0 << 12) + dv02 * skip;
        int32_t xb = (x0 << 12) + dx01 * skip, zb = (z0 << 10) + dz01 * skip, ub = (u0 << 12) + du01 * skip, vb = (v0 << 12) + dv01 * skip;
        if (long_is_left) {
            for (int y = row_start; y <= t_end; ++y) { draw_span(y, xa, za, ua, va, xb); xa += dx02; za += dz02; ua += du02; va += dv02; xb += dx01; }
        } else {
            for (int y = row_start; y <= t_end; ++y) { draw_span(y, xb, zb, ub, vb, xa); xa += dx02; xb += dx01; zb += dz01; ub += du01; vb += dv01; }
        }
    }
    const int dy12 = y2 - y1;
    if (dy12 > 0 && row_end >= y1) {
        const int32_t inv12 = (dy12 < 512) ? static_cast<int32_t>(g_inv_span_q16[dy12]) : (65536 / dy12);
        const int32_t dx12 = ((x2 - x1) * inv12) >> 4, dz12 = ((z2 - z1) * inv12) >> 6;
        const int32_t du12 = ((u2 - u1) * inv12) >> 4, dv12 = ((v2 - v1) * inv12) >> 4;
        const int b_start = std::max(y1, sy), sa_sk = b_start - y0, sb_sk = b_start - y1;
        int32_t xa = (x0 << 12) + dx02 * sa_sk, za = (z0 << 10) + dz02 * sa_sk, ua = (u0 << 12) + du02 * sa_sk, va = (v0 << 12) + dv02 * sa_sk;
        int32_t xb = (x1 << 12) + dx12 * sb_sk, zb = (z1 << 10) + dz12 * sb_sk, ub = (u1 << 12) + du12 * sb_sk, vb = (v1 << 12) + dv12 * sb_sk;
        if (long_is_left) {
            for (int y = b_start; y <= row_end; ++y) { draw_span(y, xa, za, ua, va, xb); xa += dx02; za += dz02; ua += du02; va += dv02; xb += dx12; }
        } else {
            for (int y = b_start; y <= row_end; ++y) { draw_span(y, xb, zb, ub, vb, xa); xa += dx02; xb += dx12; zb += dz12; ub += du12; vb += dv12; }
        }
    }
}

// Fast Bresenham-clipped neon line inside strip (zero heap, crisp cyber tunnel!).
inline void draw_line_strip(uint16_t* dst, int sx, int sy, int sw, int sh,
                            int x0, int y0, int x1, int y1, uint16_t col_be)
{
    const int strip_end = sy + sh;
    if ((y0 < sy && y1 < sy) || (y0 >= strip_end && y1 >= strip_end)) return;
    if ((x0 < sx && x1 < sx) || (x0 >= sx + sw && x1 >= sx + sw)) return;
    const int x_end = sx + sw;
    int dx = std::abs(x1 - x0), sx_step = x0 < x1 ? 1 : -1;
    int dy = -std::abs(y1 - y0), sy_step = y0 < y1 ? 1 : -1;
    int err = dx + dy;
    int max_steps = dx - dy + 2;
    while (max_steps-- > 0) {
        if (y0 >= sy && y0 < strip_end && x0 >= sx && x0 < x_end) {
            dst[(y0 - sy) * sw + (x0 - sx)] = col_be;
        }
        if (x0 == x1 && y0 == y1) break;
        const int e2 = err << 1;
        if (e2 >= dy) { err += dy; x0 += sx_step; }
        if (e2 <= dx) { err += dx; y0 += sy_step; }
    }
}

inline float dot3(float ax, float ay, float az, float bx, float by, float bz)
{
    return ax * bx + ay * by + az * bz;
}

} // namespace

const char* sceneName(SceneId id)
{
    switch (id) {
        case SceneId::GlxGears:   return "GLXGEARS";
        case SceneId::Teapot:     return "UTAH TEAPOT";
        case SceneId::CornellRt:  return "CORNELL RT";
        case SceneId::TexCube:    return "TEX+BUMP CUBE";
        case SceneId::Bunny:      return "STANFORD BUNNY";
        case SceneId::Metaballs:  return "METABALLS";
        case SceneId::TorusKnot:  return "TORUS KNOT";
        case SceneId::NeonTunnel: return "NEON TUNNEL";
        case SceneId::BoingBall:  return "BOING BALL";
        default:                  return "OPENGL";
    }
}

void HudState::refreshStrings(int info_val, SceneId id)
{
    std::snprintf(fps_line, sizeof(fps_line), "%.1f FPS", fps);
    if (id == SceneId::CornellRt || id == SceneId::Metaballs) {
        std::snprintf(info_line, sizeof(info_line), "TE:%s 2X2 %s",
                      te_enabled ? "ON" : "OFF", id == SceneId::CornellRt ? "RT" : "SDF");
    } else if (id == SceneId::TexCube) {
        std::snprintf(info_line, sizeof(info_line), "TE:%s PERSP+BUMP", te_enabled ? "ON" : "OFF");
    } else if (id == SceneId::TorusKnot) {
        std::snprintf(info_line, sizeof(info_line), "TE:%s MATCAP %dT", te_enabled ? "ON" : "OFF", info_val);
    } else if (id == SceneId::NeonTunnel) {
        std::snprintf(info_line, sizeof(info_line), "TE:%s CYBER GRID", te_enabled ? "ON" : "OFF");
    } else if (id == SceneId::BoingBall) {
        std::snprintf(info_line, sizeof(info_line), "TE:%s AMIGA 1984", te_enabled ? "ON" : "OFF");
    } else {
        std::snprintf(info_line, sizeof(info_line), "TE:%s %dT", te_enabled ? "ON" : "OFF", info_val);
    }
}

bool OpenGlSuite::init()
{
    constexpr auto caps = MALLOC_CAP_INTERNAL | MALLOC_CAP_8BIT;
    constexpr size_t zbytes = static_cast<size_t>(kScreenW) * kMaxSliceH * sizeof(uint16_t);
    zbuf_[0] = static_cast<uint16_t*>(heap_caps_malloc(zbytes, caps));
    zbuf_[1] = static_cast<uint16_t*>(heap_caps_malloc(zbytes, caps));
    vis_tris_ = static_cast<ScreenTri*>(heap_caps_malloc(sizeof(ScreenTri) * kMaxVisTris, caps));
    tp_pos_   = static_cast<Vec3*>(heap_caps_malloc(sizeof(Vec3) * kMaxTeapotVerts, caps));
    tp_nrm_   = static_cast<Vec3*>(heap_caps_malloc(sizeof(Vec3) * kMaxTeapotVerts, caps));
    tp_idx_       = static_cast<TeapotTri*>(heap_caps_malloc(sizeof(TeapotTri) * kMaxTeapotTris, caps));
    cube_lit_tex_ = static_cast<uint16_t*>(heap_caps_malloc(3 * 64 * 64 * sizeof(uint16_t), caps));
    gear_lut_     = static_cast<uint16_t*>(heap_caps_malloc(kGearCount * 4 * 256 * sizeof(uint16_t), caps));
    matcap_       = static_cast<uint16_t*>(heap_caps_malloc(64 * 64 * sizeof(uint16_t), caps));
    if (!zbuf_[0] || !zbuf_[1] || !vis_tris_ || !tp_pos_ || !tp_nrm_ || !tp_idx_ ||
        !cube_lit_tex_ || !gear_lut_ || !matcap_) return false;

    g_inv_span_q16[0] = 0;
    for (int i = 1; i < 512; ++i) g_inv_span_q16[i] = 65536u / static_cast<uint32_t>(i);
    for (int k = 0; k < 256; ++k) {
        const float u = std::clamp((static_cast<float>(k) - 127.5f) / 127.5f, -1.0f, 1.0f);
        g_boing_cos[k]  = std::sqrt(std::max(0.0f, 1.0f - u * u));
        g_boing_asin[k] = std::asin(u);
    }

    // 1. glxgears (analytical tooth-center-to-valley-center meshing phases: 0 overlap across full 360°)
    bakeGear(0, 1.0f, 4.0f, 1.0f, 20, 0.7f, -3.0f,  2.0f, 0.0f,  1.0f,   0.00f, 0.88f, 0.14f, 0.04f);
    bakeGear(1, 0.5f, 2.0f, 2.0f, 10, 0.7f,  3.1f,  2.0f, 0.0f, -2.0f, -27.00f, 0.06f, 0.86f, 0.22f);
    bakeGear(2, 1.3f, 2.0f, 0.5f, 10, 0.7f, -3.1f, -4.2f, 0.0f, -2.0f,  -6.23f, 0.20f, 0.34f, 1.00f);

    // 2. Shared mesh pool starts with Utah Teapot (rebuilt on demand for Bunny / Torus Knot!)
    ensureSharedMesh(SceneId::Teapot);

    // 3. Textured + Bump Cube
    buildCubeTexture();

    // 4. Shared 64x64 Chrome Studio MatCap (used by Metaballs & Torus Knot!)
    buildMatCap();

    return true;
}

void OpenGlSuite::bakeGear(int idx, float inner_r, float outer_r, float width, int teeth, float tooth_depth,
                           float px, float py, float pz, float speed, float phase_deg,
                           float cr, float cg, float cb)
{
    GearMesh& gm = gears_[idx];
    gm.pos_x = px; gm.pos_y = py; gm.pos_z = pz;
    gm.inner_r = inner_r;
    gm.speed = speed; gm.phase_rad = phase_deg * kDeg2Rad; gm.quad_count = 0;

    // Precompute 4-phase 2x2 Bayer RGB565be LUT (256 wrapped shade steps, zero float per pixel!).
    uint16_t* lut = gear_lut_ + idx * 1024;
    for (int s = 0; s < 256; ++s) {
        const float wrap = static_cast<float>(s) / 255.0f;
        const float ldot = -0.25f + wrap * 1.25f;
        const float pos  = std::max(0.0f, ldot);
        const float diff = 0.16f + 0.84f * wrap;
        const float spec = pos * pos * 0.10f;
        const float rq = std::min(1.0f, cr * diff + spec) * 31.0f;
        const float gq = std::min(1.0f, cg * diff + spec) * 63.0f;
        const float bq = std::min(1.0f, cb * diff + spec) * 31.0f;
        const int ri = static_cast<int>(rq), gi = static_cast<int>(gq), bi = static_cast<int>(bq);
        const int rr = static_cast<int>((rq - ri) * 4.0f);
        const int gr = static_cast<int>((gq - gi) * 4.0f);
        const int br = static_cast<int>((bq - bi) * 4.0f);
        for (int ph = 0; ph < 4; ++ph) {
            const uint8_t th = kBayer2[ph];
            const int r5 = std::min(31, ri + (rr > th));
            const int g6 = std::min(63, gi + (gr > th));
            const int b5 = std::min(31, bi + (br > th));
            const uint16_t c = static_cast<uint16_t>((r5 << 11) | (g6 << 5) | b5);
            lut[(ph << 8) | s] = static_cast<uint16_t>((c >> 8) | (c << 8));
        }
    }

    const float r0 = inner_r, r1 = outer_r - tooth_depth * 0.5f, r2 = outer_r + tooth_depth * 0.5f;
    const float zf = -width * 0.5f, zb = width * 0.5f;
    const float da = (2.0f * kPi / teeth) * 0.25f;

    auto add_quad = [&](const Vec3& p0, const Vec3& p1, const Vec3& p2, const Vec3& p3, const Vec3& n, uint8_t smooth = 0) {
        if (gm.quad_count >= kMaxQuadsGear) return;
        LocalQuad& q = gm.quads[gm.quad_count++];
        q.p[0] = p0; q.p[1] = p1; q.p[2] = p2; q.p[3] = p3; q.n = n; q.smooth = smooth;
    };

    for (int i = 0; i < teeth; ++i) {
        const float a0 = i * (2.0f * kPi / teeth);
        const float a1 = a0 + da, a2 = a0 + 2 * da, a3 = a0 + 3 * da, a4 = a0 + 4 * da;
        const float c0 = std::cos(a0), s0 = std::sin(a0);
        const float c1 = std::cos(a1), s1 = std::sin(a1);
        const float c2 = std::cos(a2), s2 = std::sin(a2);
        const float c3 = std::cos(a3), s3 = std::sin(a3);
        const float c4 = std::cos(a4), s4 = std::sin(a4);

        add_quad({r0*c0,r0*s0,zf},{r1*c0,r1*s0,zf},{r1*c4,r1*s4,zf},{r0*c4,r0*s4,zf},{0,0,-1});
        add_quad({r1*c0,r1*s0,zf},{r2*c1,r2*s1,zf},{r2*c2,r2*s2,zf},{r1*c3,r1*s3,zf},{0,0,-1});
        add_quad({r0*c4,r0*s4,zb},{r1*c4,r1*s4,zb},{r1*c0,r1*s0,zb},{r0*c0,r0*s0,zb},{0,0, 1});
        add_quad({r1*c3,r1*s3,zb},{r2*c2,r2*s2,zb},{r2*c1,r2*s1,zb},{r1*c0,r1*s0,zb},{0,0, 1});

        auto add_wall = [&](float x0, float y0, float x1, float y1, uint8_t smooth = 0) {
            const float ex = x1 - x0, ey = y1 - y0;
            const float inv = 1.0f / std::max(1e-4f, std::sqrt(ex * ex + ey * ey));
            add_quad({x0,y0,zf},{x1,y1,zf},{x1,y1,zb},{x0,y0,zb}, {ey * inv, -ex * inv, 0}, smooth);
        };
        add_wall(r1*c0,r1*s0,r2*c1,r2*s1);
        add_wall(r2*c1,r2*s1,r2*c2,r2*s2, 2); // smooth curved tooth tip
        add_wall(r2*c2,r2*s2,r1*c3,r1*s3);
        add_wall(r1*c3,r1*s3,r1*c4,r1*s4, 3); // smooth curved root valley

        const float am = 0.5f * (a0 + a4);
        add_quad({r0*c0,r0*s0,zf},{r0*c0,r0*s0,zb},{r0*c4,r0*s4,zb},{r0*c4,r0*s4,zf},
                 {-std::cos(am),-std::sin(am),0}, 1);
    }
}

void OpenGlSuite::buildTeapot()
{
    tp_vert_count_ = 0;
    tp_tri_count_ = 0;

    // Classic metallic silver-gold-cyan Utah Teapot Gouraud LUT.
    for (int i = 0; i < 64; ++i) {
        const float t = i / 63.0f;
        const float diff = 0.16f + 0.78f * t;
        const float spec = t > 0.74f ? std::pow((t - 0.74f) / 0.26f, 2.0f) * 0.95f : 0.0f;
        // Polished warm brass/gold classic SIGGRAPH render look!
        const uint8_t r = static_cast<uint8_t>(std::min(255.0f, (218.0f * diff + 255.0f * spec)));
        const uint8_t g = static_cast<uint8_t>(std::min(255.0f, (176.0f * diff + 250.0f * spec)));
        const uint8_t b = static_cast<uint8_t>(std::min(255.0f, (108.0f * diff + 240.0f * spec)));
        tp_shade_lut_[i] = rgb565be(r, g, b);
    }

    auto add_v = [&](float x, float y, float z) -> uint16_t {
        if (tp_vert_count_ >= kMaxTeapotVerts) return 0;
        // Flip Y for screen space (+Y down).
        tp_pos_[tp_vert_count_] = {x, -y, z};
        tp_nrm_[tp_vert_count_] = {0, 0, 0};
        return static_cast<uint16_t>(tp_vert_count_++);
    };
    auto add_t = [&](uint16_t a, uint16_t b, uint16_t c) {
        if (tp_tri_count_ >= kMaxTeapotTris) return;
        tp_idx_[tp_tri_count_++] = {a, b, c};
    };

    // 1. Lathe body + lid + knob (16 rings x 18 segs).
    static constexpr float prof[][2] = {
        {0.02f, -0.94f}, {0.82f, -0.94f}, {1.06f, -0.78f}, {1.38f, -0.44f},
        {1.50f, -0.04f}, {1.40f,  0.34f}, {1.12f,  0.60f}, {0.88f,  0.70f},
        {1.00f,  0.80f}, {0.88f,  0.82f}, {0.82f,  0.76f}, {0.66f,  0.96f},
        {0.34f,  1.09f}, {0.14f,  1.15f}, {0.26f,  1.30f}, {0.02f,  1.45f},
    };
    constexpr int kRings = 16;
    constexpr int kSegs  = 18;
    const uint16_t body_base = tp_vert_count_;
    for (int ri = 0; ri < kRings; ++ri) {
        for (int si = 0; si < kSegs; ++si) {
            const float a = si * (2.0f * kPi / kSegs);
            add_v(prof[ri][0] * std::cos(a), prof[ri][1], prof[ri][0] * std::sin(a));
        }
    }
    for (int ri = 0; ri < kRings - 1; ++ri) {
        for (int si = 0; si < kSegs; ++si) {
            const int s1 = (si + 1) % kSegs;
            const uint16_t a = body_base + ri * kSegs + si;
            const uint16_t b = body_base + ri * kSegs + s1;
            const uint16_t c = body_base + (ri + 1) * kSegs + s1;
            const uint16_t d = body_base + (ri + 1) * kSegs + si;
            add_t(a, b, c);
            add_t(a, c, d);
        }
    }

    auto eval_bezier = [](float t, const float p[4][2], float& ox, float& oy, float& tx, float& ty) {
        const float u = 1.0f - t;
        ox = u*u*u*p[0][0] + 3*u*u*t*p[1][0] + 3*u*t*t*p[2][0] + t*t*t*p[3][0];
        oy = u*u*u*p[0][1] + 3*u*u*t*p[1][1] + 3*u*t*t*p[2][1] + t*t*t*p[3][1];
        tx = 3*u*u*(p[1][0]-p[0][0]) + 6*u*t*(p[2][0]-p[1][0]) + 3*t*t*(p[3][0]-p[2][0]);
        ty = 3*u*u*(p[1][1]-p[0][1]) + 6*u*t*(p[2][1]-p[1][1]) + 3*t*t*(p[3][1]-p[2][1]);
        const float inv = 1.0f / std::max(1e-4f, std::sqrt(tx*tx + ty*ty));
        tx *= inv; ty *= inv;
    };

    auto add_tube = [&](const float p[4][2], int rings, int sides, float r_start, float r_end) {
        const uint16_t base = tp_vert_count_;
        for (int ri = 0; ri < rings; ++ri) {
            const float t = ri / static_cast<float>(rings - 1);
            float cx, cy, tx, ty;
            eval_bezier(t, p, cx, cy, tx, ty);
            const float nx = -ty, ny = tx;
            const float rad = r_start + (r_end - r_start) * t;
            for (int si = 0; si < sides; ++si) {
                const float a = si * (2.0f * kPi / sides);
                const float ca = std::cos(a), sa = std::sin(a);
                add_v(cx + nx * rad * ca, cy + ny * rad * ca, rad * sa);
            }
        }
        for (int ri = 0; ri < rings - 1; ++ri) {
            for (int si = 0; si < sides; ++si) {
                const int s1 = (si + 1) % sides;
                const uint16_t a = base + ri * sides + si;
                const uint16_t b = base + ri * sides + s1;
                const uint16_t c = base + (ri + 1) * sides + s1;
                const uint16_t d = base + (ri + 1) * sides + si;
                add_t(a, c, b);
                add_t(a, d, c);
            }
        }
    };

    // 2. Classic S-curved Spout + solid beveled rim lip + recessed dark mouth cap (prevents hollow culled tip!).
    static constexpr float spout[4][2] = {{1.15f, -0.34f}, {1.92f, -0.26f}, {1.96f, 0.56f}, {2.36f, 0.78f}};
    add_tube(spout, 9, 10, 0.36f, 0.16f);
    uint16_t spout_mouth_ctr = 0;
    {
        float cx, cy, tx, ty;
        eval_bezier(1.0f, spout, cx, cy, tx, ty);
        const float nx = -ty, ny = tx;
        const float r_out = 0.16f, r_in = 0.115f;
        const uint16_t rim_out = tp_vert_count_;
        // Separate rim ring vertices so lip edge catches crisp brass highlight instead of blurring into body/hole.
        for (int si = 0; si < 10; ++si) {
            const float a = si * (2.0f * kPi / 10);
            const float ca = std::cos(a), sa = std::sin(a);
            add_v(cx + nx * r_out * ca, cy + ny * r_out * ca, r_out * sa);
        }
        const uint16_t rim_in = tp_vert_count_;
        for (int si = 0; si < 10; ++si) {
            const float a = si * (2.0f * kPi / 10);
            const float ca = std::cos(a), sa = std::sin(a);
            add_v(cx + nx * r_in * ca, cy + ny * r_in * ca, r_in * sa);
        }
        spout_mouth_ctr = add_v(cx - tx * 0.18f, cy - ty * 0.18f, 0.0f);
        for (int si = 0; si < 10; ++si) {
            const int s1 = (si + 1) % 10;
            const uint16_t la = rim_out + si, lb = rim_out + s1;
            const uint16_t ia = rim_in + si, ib = rim_in + s1;
            add_t(la, ia, ib);
            add_t(la, ib, lb);
            add_t(ia, spout_mouth_ctr, ib);
        }
    }

    // 3. Classic C-curved Handle.
    static constexpr float handle[4][2] = {{-0.96f, 0.54f}, {-2.26f, 0.68f}, {-2.32f, -0.60f}, {-1.26f, -0.52f}};
    add_tube(handle, 10, 8, 0.135f, 0.135f);

    // Compute smooth per-vertex normals (area-weighted average across incident triangles).
    for (int i = 0; i < tp_tri_count_; ++i) {
        const TeapotTri& tr = tp_idx_[i];
        const Vec3& p0 = tp_pos_[tr.a];
        const Vec3& p1 = tp_pos_[tr.b];
        const Vec3& p2 = tp_pos_[tr.c];
        const float ex1 = p1.x - p0.x, ey1 = p1.y - p0.y, ez1 = p1.z - p0.z;
        const float ex2 = p2.x - p0.x, ey2 = p2.y - p0.y, ez2 = p2.z - p0.z;
        const float nx = ey1 * ez2 - ez1 * ey2;
        const float ny = ez1 * ex2 - ex1 * ez2;
        const float nz = ex1 * ey2 - ey1 * ex2;
        tp_nrm_[tr.a].x += nx; tp_nrm_[tr.a].y += ny; tp_nrm_[tr.a].z += nz;
        tp_nrm_[tr.b].x += nx; tp_nrm_[tr.b].y += ny; tp_nrm_[tr.b].z += nz;
        tp_nrm_[tr.c].x += nx; tp_nrm_[tr.c].y += ny; tp_nrm_[tr.c].z += nz;
    }
    for (int i = 0; i < tp_vert_count_; ++i) {
        Vec3& n = tp_nrm_[i];
        const float len = std::sqrt(n.x * n.x + n.y * n.y + n.z * n.z);
        if (len > 1e-5f) { n.x /= len; n.y /= len; n.z /= len; }
    }
    // Keep deep dark interior shadow inside the recessed spout mouth.
    tp_nrm_[spout_mouth_ctr] = {0.0f, 0.0f, 0.0f};
}

void OpenGlSuite::buildCubeTexture()
{
    // Build a sharp procedural OpenGL crate/brick/tile height map + tangent-space normal map.
    uint8_t height[64 * 64]{};
    for (int y = 0; y < 64; ++y) {
        for (int x = 0; x < 64; ++x) {
            const bool outer_border = (x < 4 || x >= 60 || y < 4 || y >= 60);
            const bool inner_ring   = (x >= 10 && x < 54 && y >= 10 && y < 54) &&
                                      (x < 14 || x >= 50 || y < 14 || y >= 50);
            const int dx = x - 32, dy = y - 32;
            const int d2 = dx * dx + dy * dy;
            const bool diag = (std::abs(dx - dy) < 3 || std::abs(dx + dy) < 3) && (x > 14 && x < 50 && y > 14 && y < 50);
            const bool checker = (((x >> 3) ^ (y >> 3)) & 1) != 0;

            uint8_t h = 110;
            uint8_t r = 46, g = 108, b = 178;
            if (outer_border) {
                h = 225; r = 215; g = 170; b = 68;
            } else if (inner_ring) {
                h = 200; r = 52; g = 228; b = 255;
            } else if (d2 < 120) {
                h = static_cast<uint8_t>(240 - d2 / 2);
                r = 255; g = 110; b = 45;
            } else if (diag) {
                h = 180; r = 180; g = 220; b = 255;
            } else if (checker) {
                h = 148; r = 64; g = 132; b = 210;
            } else {
                h = 84; r = 32; g = 62; b = 122;
            }
            height[(y << 6) | x] = h;
            const uint16_t nat = static_cast<uint16_t>(((r & 0xF8u) << 8) | ((g & 0xFCu) << 3) | (b >> 3));
            cube_tex32_[(y << 6) | x] = (static_cast<uint32_t>(nat) | (static_cast<uint32_t>(nat) << 16)) & 0x07E0F81Fu;
        }
    }

    for (int y = 0; y < 64; ++y) {
        const int ym = (y - 1) & 63, yp = (y + 1) & 63;
        for (int x = 0; x < 64; ++x) {
            const int xm = (x - 1) & 63, xp = (x + 1) & 63;
            const int gx = static_cast<int>(height[(y << 6) | xm]) - static_cast<int>(height[(y << 6) | xp]);
            const int gy = static_cast<int>(height[(ym << 6) | x]) - static_cast<int>(height[(yp << 6) | x]);
            cube_nx_[(y << 6) | x] = static_cast<int8_t>(std::clamp(gx * 2, -120, 120));
            cube_ny_[(y << 6) | x] = static_cast<int8_t>(std::clamp(gy * 2, -120, 120));
        }
    }
}

void OpenGlSuite::prepareFrame(SceneId id, float dt_sec, float rotx_deg, float roty_deg, float rotz_deg)
{
    const float dt = std::clamp(dt_sec, 0.001f, 0.05f);
    switch (id) {
        case SceneId::GlxGears:   prepGears(dt, rotx_deg, roty_deg, rotz_deg); break;
        case SceneId::Teapot:
        case SceneId::Bunny:      prepMeshScene(id, dt, rotx_deg, roty_deg, rotz_deg); break;
        case SceneId::CornellRt:  prepCornell(dt, rotx_deg, roty_deg); break;
        case SceneId::TexCube:    prepTexCube(dt, rotx_deg, roty_deg, rotz_deg); break;
        case SceneId::Metaballs:  prepMetaballs(dt, rotx_deg, roty_deg); break;
        case SceneId::TorusKnot:  prepTorusKnot(dt, rotx_deg, roty_deg, rotz_deg); break;
        case SceneId::NeonTunnel: prepNeonTunnel(dt, rotx_deg, roty_deg); break;
        case SceneId::BoingBall:  prepBoingBall(dt, rotx_deg, roty_deg); break;
        default: break;
    }
}

int OpenGlSuite::metricValue(SceneId id) const
{
    if (id == SceneId::CornellRt || id == SceneId::Metaballs) return 234 * 233;
    if (id == SceneId::TexCube) return cube_vis_count_ * 2;
    return vis_tri_count_;
}

void OpenGlSuite::ensureSharedMesh(SceneId id)
{
    if (active_mesh_ == id) return;
    active_mesh_ = id;
    if (id == SceneId::Teapot) buildTeapot();
    else if (id == SceneId::Bunny) buildBunny();
    else if (id == SceneId::TorusKnot) buildTorusKnot();
}

void OpenGlSuite::buildMatCap()
{
    // Studio Chrome / Liquid Mercury MatCap: crisp cool sky, glowing horizon band, warm amber rim, deep slate floor.
    for (int y = 0; y < 64; ++y) {
        const float ny = (static_cast<float>(y) - 31.5f) / 31.5f;
        for (int x = 0; x < 64; ++x) {
            const float nx = (static_cast<float>(x) - 31.5f) / 31.5f;
            const float r2 = nx * nx + ny * ny;
            const float nz = (r2 < 1.0f) ? -std::sqrt(1.0f - r2) : 0.0f;

            // Smooth studio horizon band reflection
            const float band = std::exp(-std::pow((ny + 0.06f) * 6.5f, 2.0f));
            const float sky  = std::clamp(-ny * 0.85f + 0.15f, 0.0f, 1.0f);
            const float floor_g = std::clamp(ny * 0.9f, 0.0f, 1.0f);
            // Crisp upper-left key softbox + lower-right cyan bounce
            const float d1 = std::max(0.0f, nx * -0.52f + ny * -0.58f + nz * -0.63f);
            const float sp1 = std::pow(d1, 14.0f) * 1.15f + std::pow(d1, 4.0f) * 0.25f;
            const float d2 = std::max(0.0f, nx * 0.65f + ny * 0.42f + nz * -0.63f);
            const float sp2 = std::pow(d2, 6.0f) * 0.55f;
            // Fresnel edge chrome brightening
            const float fr = std::pow(std::clamp(1.0f + nz, 0.0f, 1.0f), 2.8f) * 0.68f;

            float rf = 0.12f + sky * 0.34f + band * 0.72f + floor_g * 0.10f + sp1 + sp2 * 0.18f + fr * 0.45f;
            float gf = 0.16f + sky * 0.58f + band * 0.82f + floor_g * 0.16f + sp1 * 0.98f + sp2 * 0.65f + fr * 0.78f;
            float bf = 0.24f + sky * 0.88f + band * 0.92f + floor_g * 0.28f + sp1 * 0.95f + sp2 * 1.00f + fr * 1.00f;
            // Warm studio accent right on upper horizon
            if (ny < -0.05f && ny > -0.30f) {
                const float w = 1.0f - std::fabs(ny + 0.17f) * 8.0f;
                rf += w * 0.24f; gf += w * 0.10f;
            }
            matcap_[(y << 6) | x] = rgb565be(
                static_cast<uint8_t>(std::clamp(rf * 255.0f, 0.0f, 255.0f)),
                static_cast<uint8_t>(std::clamp(gf * 255.0f, 0.0f, 255.0f)),
                static_cast<uint8_t>(std::clamp(bf * 255.0f, 0.0f, 255.0f)));
        }
    }
}

void OpenGlSuite::buildBunny()
{
    tp_vert_count_ = 0;
    tp_tri_count_ = 0;

    // Alabaster ceramic pearl-ivory Gouraud LUT (cool shadow, warm ivory midtone, crisp sheen).
    for (int i = 0; i < 64; ++i) {
        const float t = i / 63.0f;
        const float diff = 0.22f + 0.76f * t;
        const float spec = t > 0.72f ? std::pow((t - 0.72f) / 0.28f, 2.0f) * 0.85f : 0.0f;
        const float cool = (1.0f - t) * 0.10f;
        const uint8_t r = static_cast<uint8_t>(std::min(255.0f, (232.0f * diff + 255.0f * spec)));
        const uint8_t g = static_cast<uint8_t>(std::min(255.0f, (226.0f * diff + 252.0f * spec + cool * 90.0f)));
        const uint8_t b = static_cast<uint8_t>(std::min(255.0f, (216.0f * diff + 255.0f * spec + cool * 185.0f)));
        tp_shade_lut_[i] = rgb565be(r, g, b);
    }

    auto add_v = [&](float x, float y, float z) -> uint16_t {
        if (tp_vert_count_ >= kMaxTeapotVerts) return 0;
        tp_pos_[tp_vert_count_] = {x, -y, z}; // +Y up -> screen +Y down
        tp_nrm_[tp_vert_count_] = {0, 0, 0};
        return static_cast<uint16_t>(tp_vert_count_++);
    };
    auto add_t = [&](uint16_t a, uint16_t b, uint16_t c) {
        if (tp_tri_count_ >= kMaxTeapotTris) return;
        tp_idx_[tp_tri_count_++] = {a, b, c};
    };
    auto add_ellipsoid = [&](float cx, float cy, float cz, float rx, float ry, float rz,
                             int rings, int segs, float haunch = 0.0f, float tilt_x = 0.0f) {
        const uint16_t base = tp_vert_count_;
        const float ct = std::cos(tilt_x), st = std::sin(tilt_x);
        for (int ri = 0; ri < rings; ++ri) {
            const float phi = -kPi * 0.48f + (ri / static_cast<float>(rings - 1)) * (kPi * 0.96f);
            const float cp = std::cos(phi), sp = std::sin(phi);
            for (int si = 0; si < segs; ++si) {
                const float th = si * (2.0f * kPi / segs);
                float lx = rx * cp * std::cos(th);
                float ly = ry * sp;
                float lz = rz * cp * std::sin(th);
                if (haunch != 0.0f && lz > 0.0f && ly < 0.25f) {
                    const float hb = haunch * lz * (0.25f - ly);
                    lx *= 1.0f + hb * 0.65f;
                    ly -= hb * 0.14f;
                }
                if (ly < -ry * 0.72f && haunch != 0.0f) ly = -ry * 0.72f; // flat seated bottom
                const float ty = ly * ct - lz * st;
                const float tz = ly * st + lz * ct;
                add_v(cx + lx, cy + ty, cz + tz);
            }
        }
        for (int ri = 0; ri < rings - 1; ++ri) {
            for (int si = 0; si < segs; ++si) {
                const int s1 = (si + 1) % segs;
                const uint16_t a = base + ri * segs + si;
                const uint16_t b = base + ri * segs + s1;
                const uint16_t c = base + (ri + 1) * segs + s1;
                const uint16_t d = base + (ri + 1) * segs + si;
                add_t(a, b, c);
                add_t(a, c, d);
            }
        }
    };
    auto add_ear = [&](float bx, float by, float bz, float splay_x, float sweep_z, float len) {
        const uint16_t base = tp_vert_count_;
        constexpr int kRings = 7, kSegs = 8;
        for (int ri = 0; ri < kRings; ++ri) {
            const float t = ri / static_cast<float>(kRings - 1);
            const float cx = bx + splay_x * t * t;
            const float cy = by + len * (t - 0.10f * t * t);
            const float cz = bz + sweep_z * (0.35f * t + 0.85f * t * t);
            const float width = (0.175f + 0.035f * std::sin(t * kPi)) * (1.0f - 0.36f * t * t);
            const float thick = (0.110f + 0.025f * std::sin(t * kPi)) * (1.0f - 0.34f * t * t);
            for (int si = 0; si < kSegs; ++si) {
                const float a = si * (2.0f * kPi / kSegs);
                add_v(cx + width * std::cos(a), cy, cz + thick * std::sin(a));
            }
        }
        const uint16_t tip_v = add_v(bx + splay_x, by + len * 0.92f, bz + sweep_z * 1.22f);
        for (int ri = 0; ri < kRings - 1; ++ri) {
            for (int si = 0; si < kSegs; ++si) {
                const int s1 = (si + 1) % kSegs;
                const uint16_t a = base + ri * kSegs + si;
                const uint16_t b = base + ri * kSegs + s1;
                const uint16_t c = base + (ri + 1) * kSegs + s1;
                const uint16_t d = base + (ri + 1) * kSegs + si;
                add_t(a, b, c);
                add_t(a, c, d);
            }
        }
        const uint16_t last_ring = static_cast<uint16_t>(base + (kRings - 1) * kSegs);
        for (int si = 0; si < kSegs; ++si) {
            const int s1 = (si + 1) % kSegs;
            add_t(last_ring + si, last_ring + s1, tip_v);
        }
    };

    // Sculpted sitting Stanford Bunny silhouette (~380 verts, ~720 outward-wound tris):
    add_ellipsoid(0.0f, -0.22f,  0.14f, 0.72f, 0.66f, 0.90f, 10, 14, 0.68f, 0.22f); // pear body + haunches
    add_ellipsoid(0.0f,  0.34f, -0.58f, 0.44f, 0.40f, 0.54f,  9, 12, 0.0f, -0.18f); // head + snout
    add_ellipsoid(0.0f, -0.34f,  1.04f, 0.25f, 0.24f, 0.25f,  6,  8);               // fluffy cotton tail
    add_ellipsoid(-0.26f,-0.62f,-0.60f, 0.16f, 0.12f, 0.26f,  5,  7);               // front left paw
    add_ellipsoid( 0.26f,-0.62f,-0.60f, 0.16f, 0.12f, 0.26f,  5,  7);               // front right paw
    add_ear(-0.18f, 0.60f, -0.44f, -0.16f, 0.68f, 0.94f);                           // upright left ear
    add_ear( 0.19f, 0.58f, -0.42f,  0.26f, 0.88f, 0.88f);                           // swept-back right ear

    // Smooth area-weighted vertex normals
    for (int i = 0; i < tp_tri_count_; ++i) {
        const TeapotTri& tr = tp_idx_[i];
        const Vec3& p0 = tp_pos_[tr.a];
        const Vec3& p1 = tp_pos_[tr.b];
        const Vec3& p2 = tp_pos_[tr.c];
        const float ex1 = p1.x - p0.x, ey1 = p1.y - p0.y, ez1 = p1.z - p0.z;
        const float ex2 = p2.x - p0.x, ey2 = p2.y - p0.y, ez2 = p2.z - p0.z;
        const float nx = ey1 * ez2 - ez1 * ey2;
        const float ny = ez1 * ex2 - ex1 * ez2;
        const float nz = ex1 * ey2 - ey1 * ex2;
        tp_nrm_[tr.a].x += nx; tp_nrm_[tr.a].y += ny; tp_nrm_[tr.a].z += nz;
        tp_nrm_[tr.b].x += nx; tp_nrm_[tr.b].y += ny; tp_nrm_[tr.b].z += nz;
        tp_nrm_[tr.c].x += nx; tp_nrm_[tr.c].y += ny; tp_nrm_[tr.c].z += nz;
    }
    for (int i = 0; i < tp_vert_count_; ++i) {
        Vec3& n = tp_nrm_[i];
        const float len = std::sqrt(n.x * n.x + n.y * n.y + n.z * n.z);
        if (len > 1e-5f) { n.x /= len; n.y /= len; n.z /= len; }
    }
}

void OpenGlSuite::buildTorusKnot()
{
    tp_vert_count_ = 0;
    tp_tri_count_ = 0;

    // Classic (p=2, q=3) trefoil torus knot: 44 rings x 10 sides = 440 verts, 880 outward tris!
    // Continuous parallel-transport frame eliminates seam twists across vertical inflections.
    constexpr int kRings = 44, kSides = 10;
    constexpr float kTubeR = 0.34f;
    auto knot_pos = [](float t) -> Vec3 {
        const float ct = std::cos(t), st = std::sin(t);
        const float c2 = std::cos(2.0f * t), s2 = std::sin(2.0f * t);
        const float s3 = std::sin(3.0f * t);
        return {(st + 2.0f * s2) * 0.56f, (ct - 2.0f * c2) * 0.56f, (-s3) * 0.62f};
    };

    Vec3 prev_N = {0.0f, 0.0f, 1.0f};
    for (int ri = 0; ri < kRings; ++ri) {
        const float t = ri * (2.0f * kPi / kRings);
        const Vec3 p = knot_pos(t);
        const Vec3 p_nxt = knot_pos(t + 0.01f);
        Vec3 T = {p_nxt.x - p.x, p_nxt.y - p.y, p_nxt.z - p.z};
        const float tl = std::sqrt(T.x * T.x + T.y * T.y + T.z * T.z);
        T.x /= tl; T.y /= tl; T.z /= tl;
        // Gram-Schmidt parallel transport of prev_N orthogonal to T (zero flips!).
        const float d = prev_N.x * T.x + prev_N.y * T.y + prev_N.z * T.z;
        Vec3 N = {prev_N.x - d * T.x, prev_N.y - d * T.y, prev_N.z - d * T.z};
        const float nl = std::sqrt(N.x * N.x + N.y * N.y + N.z * N.z);
        N.x /= nl; N.y /= nl; N.z /= nl;
        prev_N = N;
        Vec3 B = {T.y * N.z - T.z * N.y, T.z * N.x - T.x * N.z, T.x * N.y - T.y * N.x};

        for (int si = 0; si < kSides; ++si) {
            const float a = si * (2.0f * kPi / kSides);
            const float ca = std::cos(a), sa = std::sin(a);
            const float nx = N.x * ca + B.x * sa;
            const float ny = N.y * ca + B.y * sa;
            const float nz = N.z * ca + B.z * sa;
            tp_pos_[tp_vert_count_] = {p.x + nx * kTubeR, p.y + ny * kTubeR, p.z + nz * kTubeR};
            tp_nrm_[tp_vert_count_] = {nx, ny, nz};
            ++tp_vert_count_;
        }
    }
    for (int ri = 0; ri < kRings; ++ri) {
        const int r1 = (ri + 1) % kRings;
        for (int si = 0; si < kSides; ++si) {
            const int s1 = (si + 1) % kSides;
            const uint16_t a = static_cast<uint16_t>(ri * kSides + si);
            const uint16_t b = static_cast<uint16_t>(ri * kSides + s1);
            const uint16_t c = static_cast<uint16_t>(r1 * kSides + s1);
            const uint16_t d = static_cast<uint16_t>(r1 * kSides + si);
            // Verified outward winding for T x N = B
            tp_idx_[tp_tri_count_++] = {a, c, b};
            tp_idx_[tp_tri_count_++] = {a, d, c};
        }
    }
}

void OpenGlSuite::prepGears(float dt, float rotx_deg, float roty_deg, float rotz_deg)
{
    gear_angle_ += dt * (70.0f * kDeg2Rad);
    const float ax = rotx_deg * kDeg2Rad, ay = roty_deg * kDeg2Rad, az = rotz_deg * kDeg2Rad;
    const float cx = std::cos(ax), sx = std::sin(ax);
    const float cy = std::cos(ay), sy = std::sin(ay);
    const float cz = std::cos(az), sz = std::sin(az);
    const float c00 = cz * cy, c01 = cz * sy * sx - sz * cx, c02 = cz * sy * cx + sz * sx;
    const float c10 = sz * cy, c11 = sz * sy * sx + cz * cx, c12 = sz * sy * cx - cz * sx;
    const float c20 = -sy,     c21 = cy * sx,                c22 = cy * cx;

    constexpr float cam_dist = 20.5f, focal = 515.0f, off_x = 0.55f, off_y = -0.35f;
    vis_tri_count_ = 0;

    for (int gi = 0; gi < kGearCount; ++gi) {
        const auto& gm = gears_[gi];
        const float ga = -(gear_angle_ * gm.speed + gm.phase_rad);
        const float cg = std::cos(ga), sg = std::sin(ga);
        const float m00 = c00 * cg + c01 * sg, m01 = -c00 * sg + c01 * cg, m02 = c02;
        const float m10 = c10 * cg + c11 * sg, m11 = -c10 * sg + c11 * cg, m12 = c12;
        const float m20 = c20 * cg + c21 * sg, m21 = -c20 * sg + c21 * cg, m22 = c22;
        const float px = gm.pos_x + off_x, py = gm.pos_y + off_y, pz = gm.pos_z;
        const float tx = c00 * px + c01 * py + c02 * pz;
        const float ty = c10 * px + c11 * py + c12 * pz;
        const float tz = c20 * px + c21 * py + c22 * pz + cam_dist;
        const float r_tip  = (gi == 0) ? 4.35f : 2.35f;
        const float r_root = (gi == 0) ? 3.65f : 1.65f;
        const float inv_r0 = -1.0f / gm.inner_r;
        const float inv_rt =  1.0f / r_tip;
        const float inv_rr =  1.0f / r_root;

        auto shade_dir = [&](float nx, float ny, float nz) -> uint8_t {
            const float rnx = m00 * nx + m01 * ny + m02 * nz;
            const float rny = m10 * nx + m11 * ny + m12 * nz;
            const float rnz = m20 * nx + m21 * ny + m22 * nz;
            const float ldot = rnx * kGearLightX + rny * kGearLightY + rnz * kGearLightZ;
            const float norm = std::clamp((ldot + 0.25f) * 0.8f, 0.0f, 1.0f);
            return static_cast<uint8_t>(norm * 255.0f + 0.5f);
        };

        for (int qi = 0; qi < gm.quad_count; ++qi) {
            if (vis_tri_count_ + 2 > kMaxVisTris) break;
            const LocalQuad& q = gm.quads[qi];
            const float rnz = m20 * q.n.x + m21 * q.n.y + m22 * q.n.z;
            if (rnz >= 0.0f) continue;

            uint8_t s0 = 0, s1 = 0, s2 = 0, s3 = 0;
            uint8_t lut_id = static_cast<uint8_t>(gi + 1); // bits 0..1 = gear+1, bit 7 = smooth Gouraud
            if (q.smooth == 1) {
                s0 = s1 = shade_dir(q.p[0].x * inv_r0, q.p[0].y * inv_r0, 0.0f);
                s2 = s3 = shade_dir(q.p[2].x * inv_r0, q.p[2].y * inv_r0, 0.0f);
                lut_id |= 0x80u;
            } else if (q.smooth == 2) {
                s0 = s3 = shade_dir(q.p[0].x * inv_rt, q.p[0].y * inv_rt, 0.0f);
                s1 = s2 = shade_dir(q.p[1].x * inv_rt, q.p[1].y * inv_rt, 0.0f);
                lut_id |= 0x80u;
            } else if (q.smooth == 3) {
                s0 = s3 = shade_dir(q.p[0].x * inv_rr, q.p[0].y * inv_rr, 0.0f);
                s1 = s2 = shade_dir(q.p[1].x * inv_rr, q.p[1].y * inv_rr, 0.0f);
                lut_id |= 0x80u;
            } else {
                s0 = shade_dir(q.n.x, q.n.y, q.n.z);
            }

            int16_t sx_v[4], sy_v[4];
            uint16_t sz_v[4];
            for (int v = 0; v < 4; ++v) {
                const Vec3& p = q.p[v];
                const float rx = m00 * p.x + m01 * p.y + m02 * p.z + tx;
                const float ry = m10 * p.x + m11 * p.y + m12 * p.z + ty;
                const float rz = m20 * p.x + m21 * p.y + m22 * p.z + tz;
                const float inv = focal / rz;
                sx_v[v] = static_cast<int16_t>(kCx + rx * inv);
                sy_v[v] = static_cast<int16_t>(kCy + ry * inv);
                sz_v[v] = static_cast<uint16_t>(std::clamp(static_cast<int>(rz * 1024.0f), 1, 65000));
            }
            ScreenTri& t1 = vis_tris_[vis_tri_count_++];
            t1.x0 = sx_v[0]; t1.y0 = sy_v[0]; t1.z0 = sz_v[0]; t1.s0 = s0;
            t1.x1 = sx_v[1]; t1.y1 = sy_v[1]; t1.z1 = sz_v[1]; t1.s1 = s1;
            t1.x2 = sx_v[2]; t1.y2 = sy_v[2]; t1.z2 = sz_v[2]; t1.s2 = s2;
            t1.lut_id = lut_id;
            t1.min_y = std::min({sy_v[0], sy_v[1], sy_v[2]});
            t1.max_y = std::max({sy_v[0], sy_v[1], sy_v[2]});

            ScreenTri& t2 = vis_tris_[vis_tri_count_++];
            t2.x0 = sx_v[0]; t2.y0 = sy_v[0]; t2.z0 = sz_v[0]; t2.s0 = s0;
            t2.x1 = sx_v[2]; t2.y1 = sy_v[2]; t2.z1 = sz_v[2]; t2.s1 = s2;
            t2.x2 = sx_v[3]; t2.y2 = sy_v[3]; t2.z2 = sz_v[3]; t2.s2 = s3;
            t2.lut_id = lut_id;
            t2.min_y = std::min({sy_v[0], sy_v[2], sy_v[3]});
            t2.max_y = std::max({sy_v[0], sy_v[2], sy_v[3]});
        }
    }
}

void OpenGlSuite::prepMeshScene(SceneId id, float dt, float rotx_deg, float roty_deg, float rotz_deg)
{
    ensureSharedMesh(id);
    tp_spin_ += dt * (id == SceneId::Bunny ? 38.0f : 42.0f);
    const float ax = (rotx_deg * 0.65f) * kDeg2Rad;
    const float ay = (roty_deg + tp_spin_) * kDeg2Rad;
    const float az = rotz_deg * kDeg2Rad;
    const float cx = std::cos(ax), sx = std::sin(ax);
    const float cy = std::cos(ay), sy = std::sin(ay);
    const float cz = std::cos(az), sz = std::sin(az);
    const float m00 = cz * cy, m01 = cz * sy * sx - sz * cx, m02 = cz * sy * cx + sz * sx;
    const float m10 = sz * cy, m11 = sz * sy * sx + cz * cx, m12 = sz * sy * cx - cz * sx;
    const float m20 = -sy,     m21 = cy * sx,                m22 = cy * cx;

    const float cam_dist = (id == SceneId::Bunny) ? 5.6f : 7.2f;
    const float focal    = (id == SceneId::Bunny) ? 520.0f : 480.0f;
    const float y_off    = (id == SceneId::Bunny) ? -0.10f : -0.12f;
    int16_t px[kMaxTeapotVerts], py[kMaxTeapotVerts];
    uint16_t pz[kMaxTeapotVerts];
    uint8_t ps[kMaxTeapotVerts];

    for (int i = 0; i < tp_vert_count_; ++i) {
        const Vec3& v = tp_pos_[i];
        const float rx = m00 * v.x + m01 * v.y + m02 * v.z;
        const float ry = m10 * v.x + m11 * v.y + m12 * v.z + y_off;
        const float rz = m20 * v.x + m21 * v.y + m22 * v.z + cam_dist;
        const float inv = focal / rz;
        px[i] = static_cast<int16_t>(kCx + rx * inv);
        py[i] = static_cast<int16_t>(kCy + ry * inv);
        pz[i] = static_cast<uint16_t>(std::clamp(static_cast<int>(rz * 2048.0f), 1, 65000));

        const Vec3& n = tp_nrm_[i];
        const float rnx = m00 * n.x + m01 * n.y + m02 * n.z;
        const float rny = m10 * n.x + m11 * n.y + m12 * n.z;
        const float rnz = m20 * n.x + m21 * n.y + m22 * n.z;
        float ndotl = rnx * kLightX + rny * kLightY + rnz * kLightZ;
        if (ndotl < 0.0f) ndotl = 0.0f;
        else if (ndotl > 1.0f) ndotl = 1.0f;
        ps[i] = static_cast<uint8_t>(ndotl * 63.0f);
    }

    vis_tri_count_ = 0;
    for (int i = 0; i < tp_tri_count_; ++i) {
        if (vis_tri_count_ >= kMaxVisTris) break;
        const TeapotTri& tr = tp_idx_[i];
        const int x0 = px[tr.a], y0 = py[tr.a];
        const int x1 = px[tr.b], y1 = py[tr.b];
        const int x2 = px[tr.c], y2 = py[tr.c];
        // Exact perspective 2D backface cull (outward front-facing winding has negative signed area).
        if ((x1 - x0) * (y2 - y0) - (y1 - y0) * (x2 - x0) >= 0) continue;
        ScreenTri& t = vis_tris_[vis_tri_count_++];
        t.x0 = static_cast<int16_t>(x0); t.y0 = static_cast<int16_t>(y0); t.z0 = pz[tr.a]; t.s0 = ps[tr.a];
        t.x1 = static_cast<int16_t>(x1); t.y1 = static_cast<int16_t>(y1); t.z1 = pz[tr.b]; t.s1 = ps[tr.b];
        t.x2 = static_cast<int16_t>(x2); t.y2 = static_cast<int16_t>(y2); t.z2 = pz[tr.c]; t.s2 = ps[tr.c];
        t.min_y = static_cast<int16_t>(std::min({y0, y1, y2}));
        t.max_y = static_cast<int16_t>(std::max({y0, y1, y2}));
    }
}

void OpenGlSuite::prepMetaballs(float dt, float rotx_deg, float roty_deg)
{
    mb_time_ += dt;
    const float t = mb_time_;
    const float ox = (roty_deg - 30.0f) * 0.012f;
    const float oy = (rotx_deg - 20.0f) * 0.012f;
    mb_blobs_[0] = { std::sin(t * 1.15f) * 0.62f + ox, std::cos(t * 0.88f) * 0.48f + oy, 0.0f, 0.068f };
    mb_blobs_[1] = { std::cos(t * 0.82f) * 0.64f - ox, std::sin(t * 1.28f) * 0.50f - oy, 0.0f, 0.058f };
    mb_blobs_[2] = { std::sin(t * 0.72f + 2.2f) * 0.56f, std::cos(t * 1.42f + 1.1f) * 0.56f, 0.0f, 0.052f };
    mb_blobs_[3] = { std::cos(t * 1.55f + 0.5f) * 0.42f, std::sin(t * 0.78f + 2.5f) * 0.40f, 0.0f, 0.044f };

    // Compute tight conservative bounding box around the 4 blobs (field >= 1.0 cannot occur far away).
    float minx = 9.0f, maxx = -9.0f, miny = 9.0f, maxy = -9.0f;
    for (int i = 0; i < 4; ++i) {
        const float pad = std::sqrt(mb_blobs_[i].r2 * 1.45f) + 0.08f;
        minx = std::min(minx, mb_blobs_[i].x - pad);
        maxx = std::max(maxx, mb_blobs_[i].x + pad);
        miny = std::min(miny, mb_blobs_[i].y - pad);
        maxy = std::max(maxy, mb_blobs_[i].y + pad);
    }
    mb_min_x_ = static_cast<int16_t>(std::clamp<int>(static_cast<int>(kCx + minx * 185.0f) & ~1, 0, kScreenW - 2));
    mb_max_x_ = static_cast<int16_t>(std::clamp<int>((static_cast<int>(kCx + maxx * 185.0f) + 3) & ~1, 0, kScreenW));
    mb_min_y_ = static_cast<int16_t>(std::clamp<int>(static_cast<int>(kCy + miny * 185.0f), 0, kScreenH - 1));
    mb_max_y_ = static_cast<int16_t>(std::clamp<int>(static_cast<int>(kCy + maxy * 185.0f), 0, kScreenH - 1));
}

void OpenGlSuite::prepTorusKnot(float dt, float rotx_deg, float roty_deg, float rotz_deg)
{
    ensureSharedMesh(SceneId::TorusKnot);
    tp_spin_ += dt * 46.0f;
    const float ax = (rotx_deg + tp_spin_ * 0.45f) * kDeg2Rad;
    const float ay = (roty_deg + tp_spin_) * kDeg2Rad;
    const float az = (rotz_deg + tp_spin_ * 0.25f) * kDeg2Rad;
    const float cx = std::cos(ax), sx = std::sin(ax);
    const float cy = std::cos(ay), sy = std::sin(ay);
    const float cz = std::cos(az), sz = std::sin(az);
    const float m00 = cz * cy, m01 = cz * sy * sx - sz * cx, m02 = cz * sy * cx + sz * sx;
    const float m10 = sz * cy, m11 = sz * sy * sx + cz * cx, m12 = sz * sy * cx - cz * sx;
    const float m20 = -sy,     m21 = cy * sx,                m22 = cy * cx;

    constexpr float cam_dist = 6.2f, focal = 450.0f;
    int16_t px[kMaxTeapotVerts], py[kMaxTeapotVerts];
    uint16_t pz[kMaxTeapotVerts];
    uint8_t pu[kMaxTeapotVerts], pv[kMaxTeapotVerts];

    for (int i = 0; i < tp_vert_count_; ++i) {
        const Vec3& v = tp_pos_[i];
        const float rx = m00 * v.x + m01 * v.y + m02 * v.z;
        const float ry = m10 * v.x + m11 * v.y + m12 * v.z - 0.08f;
        const float rz = m20 * v.x + m21 * v.y + m22 * v.z + cam_dist;
        const float inv = focal / rz;
        px[i] = static_cast<int16_t>(kCx + rx * inv);
        py[i] = static_cast<int16_t>(kCy + ry * inv);
        pz[i] = static_cast<uint16_t>(std::clamp(static_cast<int>(rz * 2048.0f), 1, 65000));

        const Vec3& n = tp_nrm_[i];
        const float rnx = m00 * n.x + m01 * n.y + m02 * n.z;
        const float rny = m10 * n.x + m11 * n.y + m12 * n.z;
        pu[i] = static_cast<uint8_t>(std::clamp<int>(static_cast<int>((rnx + 1.0f) * 31.5f), 0, 63));
        pv[i] = static_cast<uint8_t>(std::clamp<int>(static_cast<int>((rny + 1.0f) * 31.5f), 0, 63));
    }

    vis_tri_count_ = 0;
    for (int i = 0; i < tp_tri_count_; ++i) {
        if (vis_tri_count_ >= kMaxVisTris) break;
        const TeapotTri& tr = tp_idx_[i];
        const int x0 = px[tr.a], y0 = py[tr.a];
        const int x1 = px[tr.b], y1 = py[tr.b];
        const int x2 = px[tr.c], y2 = py[tr.c];
        if ((x1 - x0) * (y2 - y0) - (y1 - y0) * (x2 - x0) >= 0) continue;
        ScreenTri& t = vis_tris_[vis_tri_count_++];
        t.x0 = static_cast<int16_t>(x0); t.y0 = static_cast<int16_t>(y0); t.z0 = pz[tr.a];
        t.x1 = static_cast<int16_t>(x1); t.y1 = static_cast<int16_t>(y1); t.z1 = pz[tr.b];
        t.x2 = static_cast<int16_t>(x2); t.y2 = static_cast<int16_t>(y2); t.z2 = pz[tr.c];
        t.s0 = pu[tr.a]; t.s1 = pu[tr.b]; t.s2 = pu[tr.c];
        t.v0 = pv[tr.a]; t.v1 = pv[tr.b]; t.v2 = pv[tr.c];
        t.min_y = static_cast<int16_t>(std::min({y0, y1, y2}));
        t.max_y = static_cast<int16_t>(std::max({y0, y1, y2}));
    }
}

void OpenGlSuite::prepNeonTunnel(float dt, float rotx_deg, float roty_deg)
{
    tun_time_ += dt;
    tun_bend_x_ = (roty_deg - 30.0f) * 1.4f + std::sin(tun_time_ * 0.9f) * 44.0f;
    tun_bend_y_ = (rotx_deg - 20.0f) * 1.2f + std::cos(tun_time_ * 0.7f) * 32.0f;
    const float phase = std::fmod(tun_time_ * 2.2f, 1.0f);
    const float roll  = tun_time_ * 0.45f;
    const int tick    = static_cast<int>(tun_time_ * 2.2f);
    for (int ri = 0; ri < kTunRings; ++ri) {
        const float z = 0.55f + (ri + (1.0f - phase)) * 0.72f;
        const float inv = 360.0f / z;
        const float bend = (z * z) * 0.015f;
        const float cx = kCx + tun_bend_x_ * bend;
        const float cy = kCy + tun_bend_y_ * bend;
        const float rad = 0.92f * inv;
        const float fade = std::clamp(1.22f - z * 0.095f, 0.08f, 1.0f);
        const bool hot = ((ri + tick) & 3) == 0;
        tun_rcol_[ri] = rgb565be(
            static_cast<uint8_t>(fade * (hot ? 255 : 40)),
            static_cast<uint8_t>(fade * (hot ? 75  : 225)),
            static_cast<uint8_t>(fade * 255));
        tun_scol_[ri] = rgb565be(
            static_cast<uint8_t>(std::clamp(140 - ri * 8, 12, 140)),
            static_cast<uint8_t>(std::clamp(220 - ri * 12, 20, 220)),
            static_cast<uint8_t>(std::clamp(255 - ri * 14, 28, 255)));
        const float twist = roll + z * 0.14f;
        for (int si = 0; si < kTunSegs; ++si) {
            const float a = twist + si * (2.0f * kPi / kTunSegs);
            tun_rx_[ri][si] = static_cast<int16_t>(cx + std::cos(a) * rad);
            tun_ry_[ri][si] = static_cast<int16_t>(cy + std::sin(a) * rad);
        }
    }
}

void OpenGlSuite::prepBoingBall(float dt, float rotx_deg, float roty_deg)
{
    boing_time_ += dt;
    boing_spin_ += dt * (2.6f + (roty_deg - 30.0f) * 0.03f);
    // Iconic 1984 Amiga parabolic wall-to-wall bounce!
    const float sx = std::fmod(boing_time_ * 0.38f, 2.0f);
    const float tx = (sx < 1.0f) ? sx : (2.0f - sx);
    boing_x_ = 132.0f + tx * 204.0f;
    const float by = std::fabs(std::sin(boing_time_ * 2.95f));
    boing_y_ = 304.0f - by * 138.0f;
    const float tilt = (16.0f + (rotx_deg - 20.0f) * 0.4f) * kDeg2Rad;
    boing_tilt_c_ = std::cos(tilt);
    boing_tilt_s_ = std::sin(tilt);
}

void OpenGlSuite::prepCornell(float dt, float, float roty_deg)
{
    rt_time_ += dt;
    rt_s0_pos_ = {-0.38f + std::sin(rt_time_ * 0.9f) * 0.14f,
                   0.48f - std::fabs(std::sin(rt_time_ * 1.6f)) * 0.28f,
                   1.46f + std::cos(rt_time_ * 0.7f) * 0.18f};
    rt_s1_pos_ = { 0.44f + std::cos(rt_time_ * 1.1f) * 0.12f,
                   0.64f - std::fabs(std::cos(rt_time_ * 1.3f)) * 0.20f,
                   1.02f + std::sin(rt_time_ * 0.8f) * 0.16f};
    const float yaw = ((roty_deg - 30.0f) * 0.008f) + std::sin(rt_time_ * 0.4f) * 0.12f;
    rt_cam_cy_ = std::cos(yaw);
    rt_cam_sy_ = std::sin(yaw);
    rt_cam_pos_ = {std::sin(yaw) * 0.30f, 0.08f, -1.25f};
}

void OpenGlSuite::prepTexCube(float dt, float rotx_deg, float roty_deg, float rotz_deg)
{
    cube_spin_ += dt * 45.0f;
    const float ax = (rotx_deg + cube_spin_ * 0.65f) * kDeg2Rad;
    const float ay = (roty_deg + cube_spin_) * kDeg2Rad;
    const float az = (rotz_deg + cube_spin_ * 0.25f) * kDeg2Rad;
    const float cx = std::cos(ax), sx = std::sin(ax);
    const float cy = std::cos(ay), sy = std::sin(ay);
    const float cz = std::cos(az), sz = std::sin(az);
    const float m00 = cz * cy, m01 = cz * sy * sx - sz * cx, m02 = cz * sy * cx + sz * sx;
    const float m10 = sz * cy, m11 = sz * sy * sx + cz * cx, m12 = sz * sy * cx - cz * sx;
    const float m20 = -sy,     m21 = cy * sx,                m22 = cy * cx;

    static constexpr float s = 1.00f;
    static constexpr Vec3 verts[8] = {
        {-s,-s,-s}, { s,-s,-s}, { s, s,-s}, {-s, s,-s},
        {-s,-s, s}, { s,-s, s}, { s, s, s}, {-s, s, s},
    };
    static constexpr CubeFace faces[6] = {
        {{0,1,2,3}, { 0, 0,-1}, { 1, 0, 0}, { 0, 1, 0}}, // Front
        {{5,4,7,6}, { 0, 0, 1}, {-1, 0, 0}, { 0, 1, 0}}, // Back
        {{4,0,3,7}, {-1, 0, 0}, { 0, 0,-1}, { 0, 1, 0}}, // Left
        {{1,5,6,2}, { 1, 0, 0}, { 0, 0, 1}, { 0, 1, 0}}, // Right
        {{4,5,1,0}, { 0,-1, 0}, { 1, 0, 0}, { 0, 0,-1}}, // Top
        {{3,2,6,7}, { 0, 1, 0}, { 1, 0, 0}, { 0, 0, 1}}, // Bottom
    };

    constexpr float cam_dist = 4.9f, focal = 450.0f;
    int16_t px[8], py[8];
    float rz[8];
    for (int i = 0; i < 8; ++i) {
        const Vec3& v = verts[i];
        const float rx = m00 * v.x + m01 * v.y + m02 * v.z;
        const float ry = m10 * v.x + m11 * v.y + m12 * v.z - 0.14f;
        rz[i] = m20 * v.x + m21 * v.y + m22 * v.z + cam_dist;
        const float inv = focal / rz[i];
        px[i] = static_cast<int16_t>(kCx + rx * inv);
        py[i] = static_cast<int16_t>(kCy + ry * inv);
    }

    cube_vis_count_ = 0;
    for (const auto& f : faces) {
        const float rnx = m00 * f.n.x + m01 * f.n.y + m02 * f.n.z;
        const float rny = m10 * f.n.x + m11 * f.n.y + m12 * f.n.z;
        const float rnz = m20 * f.n.x + m21 * f.n.y + m22 * f.n.z;
        // Exact perspective backface cull: dot(rn, face_center_in_cam_space) >= 0 means facing away from eye.
        // Guaranteed 1..3 non-overlapping front faces at any angle (zero clipping/overdraw artifacts!).
        if (s - 0.14f * rny + cam_dist * rnz >= 0.0f) continue;

        const float rtx = m00 * f.t.x + m01 * f.t.y + m02 * f.t.z;
        const float rty = m10 * f.t.x + m11 * f.t.y + m12 * f.t.z;
        const float rtz = m20 * f.t.x + m21 * f.t.y + m22 * f.t.z;
        const float rbx = m00 * f.b.x + m01 * f.b.y + m02 * f.b.z;
        const float rby = m10 * f.b.x + m11 * f.b.y + m12 * f.b.z;
        const float rbz = m20 * f.b.x + m21 * f.b.y + m22 * f.b.z;

        ProjCubeFace& pf = cube_vis_[cube_vis_count_++];
        pf.lx = dot3(kLightX, kLightY, kLightZ, rtx, rty, rtz);
        pf.ly = dot3(kLightX, kLightY, kLightZ, rbx, rby, rbz);
        pf.lz = std::max(0.1f, dot3(kLightX, kLightY, kLightZ, rnx, rny, rnz));
        pf.min_y = 9999; pf.max_y = -9999;
        static constexpr float u_c[4] = {0.0f, 63.9f, 63.9f, 0.0f};
        static constexpr float v_c[4] = {0.0f, 0.0f, 63.9f, 63.9f};
        for (int k = 0; k < 4; ++k) {
            const uint8_t vi = f.v[k];
            pf.x[k] = px[vi]; pf.y[k] = py[vi]; pf.rz[k] = rz[vi];
            pf.u[k] = u_c[k]; pf.v[k] = v_c[k];
            pf.min_y = std::min(pf.min_y, pf.y[k]);
            pf.max_y = std::max(pf.max_y, pf.y[k]);
        }
    }
}

void OpenGlSuite::prepParallelSlice(SceneId id, int core_idx) const
{
    if (id != SceneId::TexCube || !cube_lit_tex_) return;
    // Exact 50/50 split of each visible face's 64x64 bump-map shading across Core 0 and Core 1.
    const int ti_begin = (core_idx & 1) ? 2048 : 0;
    const int ti_end   = ti_begin + 2048;
    for (int fi = 0; fi < cube_vis_count_ && fi < 3; ++fi) {
        const ProjCubeFace& pf = cube_vis_[fi];
        uint16_t* dst_tex = cube_lit_tex_ + fi * 4096;
        const int lx_q5 = static_cast<int>(pf.lx * 32.0f);
        const int ly_q5 = static_cast<int>(pf.ly * 32.0f);
        const int lz_term = static_cast<int>(115.0f * pf.lz * 32.0f);
        for (int ti = ti_begin; ti < ti_end; ++ti) {
            int ndotl = (cube_nx_[ti] * lx_q5 + cube_ny_[ti] * ly_q5 + lz_term) >> 7;
            if (ndotl < 0) ndotl = 0;
            int lit5 = 9 + ((ndotl * 24) >> 5);
            if (lit5 > 32) lit5 = 32;
            const uint32_t x = ((cube_tex32_[ti] * static_cast<uint32_t>(lit5)) >> 5) & 0x07E0F81Fu;
            const uint16_t out = static_cast<uint16_t>(x | (x >> 16));
            dst_tex[ti] = static_cast<uint16_t>((out >> 8) | (out << 8));
        }
    }
}

void OpenGlSuite::renderSlice(SceneId id, int core_idx, const raw_hw::StripGeom& g,
                              int row_begin, int row_end, uint16_t* dst,
                              const HudState& hud) const
{
    if (row_begin >= row_end) return;
    const int sy = g.y0 + row_begin;
    const int sh = row_end - row_begin;
    uint16_t* base = dst + row_begin * g.w;

    switch (id) {
        case SceneId::GlxGears:   renderGearsSlice(core_idx, g, sy, sh, base); break;
        case SceneId::Teapot:
        case SceneId::Bunny:      renderTeapotSlice(core_idx, g, sy, sh, base); break;
        case SceneId::CornellRt:  renderCornellSlice(g, sy, sh, base); break;
        case SceneId::TexCube:    renderTexCubeSlice(core_idx, g, sy, sh, base); break;
        case SceneId::Metaballs:  renderMetaballsSlice(g, sy, sh, base); break;
        case SceneId::TorusKnot:  renderTorusKnotSlice(core_idx, g, sy, sh, base); break;
        case SceneId::NeonTunnel: renderNeonTunnelSlice(g, sy, sh, base); break;
        case SceneId::BoingBall:  renderBoingBallSlice(g, sy, sh, base); break;
        default: break;
    }
    renderHudSlice(g, sy, sh, base, hud);
}

void OpenGlSuite::renderGearsSlice(int core_idx, const raw_hw::StripGeom& g, int sy, int sh, uint16_t* base) const
{
    uint16_t* zb = zbuf_[core_idx & 1];
    const size_t bytes = static_cast<size_t>(g.w) * sh * sizeof(uint16_t);
    std::memset(base, 0x00, bytes);
    std::memset(zb,   0xFF, bytes);
    const int strip_end = sy + sh;
    for (int i = 0; i < vis_tri_count_; ++i) {
        const ScreenTri& t = vis_tris_[i];
        if (t.max_y < sy || t.min_y >= strip_end) continue;
        const int gi = (t.lut_id & 0x03u) - 1;
        const uint16_t* lut = gear_lut_ + gi * 1024;
        if (t.lut_id & 0x80u) {
            fill_tri_gouraud_z_dither2(base, zb, g.x0, sy, g.w, sh,
                                       t.x0, t.y0, t.z0, t.s0,
                                       t.x1, t.y1, t.z1, t.s1,
                                       t.x2, t.y2, t.z2, t.s2,
                                       lut);
        } else {
            const uint8_t s = t.s0;
            fill_tri_z_dither2(base, zb, g.x0, sy, g.w, sh,
                               t.x0, t.y0, t.z0, t.x1, t.y1, t.z1, t.x2, t.y2, t.z2,
                               lut[s], lut[256 + s], lut[512 + s], lut[768 + s]);
        }
    }
}

void OpenGlSuite::renderTeapotSlice(int core_idx, const raw_hw::StripGeom& g, int sy, int sh, uint16_t* base) const
{
    uint16_t* zb = zbuf_[core_idx & 1];
    const size_t bytes = static_cast<size_t>(g.w) * sh * sizeof(uint16_t);
    std::memset(base, 0x00, bytes);
    const int strip_end = sy + sh;
    bool z_cleared = false;
    for (int i = 0; i < vis_tri_count_; ++i) {
        const ScreenTri& t = vis_tris_[i];
        if (t.max_y < sy || t.min_y >= strip_end) continue;
        if (!z_cleared) { std::memset(zb, 0xFF, bytes); z_cleared = true; }
        fill_tri_gouraud_z(base, zb, g.x0, sy, g.w, sh,
                           t.x0, t.y0, t.z0, t.s0,
                           t.x1, t.y1, t.z1, t.s1,
                           t.x2, t.y2, t.z2, t.s2,
                           tp_shade_lut_);
    }
}

// TURBO dual-core real-time ray-traced Cornell Box (exact 2x2 pixel grid):
// - Unnormalized primary rays: t_floor/t_ceil hoisted once per row, fast_rsqrt skipped on ~80% non-sphere rays
// - Multiplication-guarded wall tests: zero wasted wall divides on closer hits
// - Sqrt-free algebraic shadow ray sphere occlusion
// - Odd rows memcpy even rows (even-aligned Core 0/1 split eliminates duplicate row traces!)
void OpenGlSuite::renderCornellSlice(const raw_hw::StripGeom& g, int sy, int sh, uint16_t* base) const
{
    constexpr float kLx = 0.0f, kLy = -0.97f, kLz = 1.40f;
    const float s0x = rt_s0_pos_.x, s0y = rt_s0_pos_.y, s0z = rt_s0_pos_.z, s0r2 = rt_s0_r_ * rt_s0_r_;
    const float s1x = rt_s1_pos_.x, s1y = rt_s1_pos_.y, s1z = rt_s1_pos_.z, s1r2 = rt_s1_r_ * rt_s1_r_;
    const float inv_s0r = 1.0f / rt_s0_r_;
    const float inv_s1r = 1.0f / rt_s1_r_;
    const float ox0 = rt_cam_pos_.x, oy0 = rt_cam_pos_.y, oz0 = rt_cam_pos_.z;
    const float cy = rt_cam_cy_, sy_r = rt_cam_sy_;
    const int pairs = g.w >> 1;
    const float oc0x = ox0 - s0x, oc0y = oy0 - s0y, oc0z = oz0 - s0z;
    const float oc0_c = oc0x * oc0x + oc0y * oc0y + oc0z * oc0z - s0r2;
    const float oc1x = ox0 - s1x, oc1y = oy0 - s1y, oc1z = oz0 - s1z;
    const float oc1_c = oc1x * oc1x + oc1y * oc1y + oc1z * oc1z - s1r2;
    const float dl = -1.0f - ox0, dr = 1.0f - ox0;
    const float df =  1.0f - oy0, dc = -1.0f - oy0;
    const float db =  2.6f - oz0;
    const size_t row_bytes = static_cast<size_t>(g.w) * sizeof(uint16_t);

    auto trace_ray = [&](float dx, float dy, float dz, float dir_len2, float t_floor, float t_ceil) -> uint16_t {
        // Start best_t from precomputed floor/ceiling distance (zero divides!).
        float best_t = t_floor;
        int hit = 4;
        if (t_ceil < best_t) { best_t = t_ceil; hit = 5; }

        // Multiplication-guarded wall tests: only divide when a wall actually beats best_t!
        if (dx * best_t < dl) { best_t = dl * fast_rcp(dx); hit = 2; }
        else if (dx * best_t > dr) { best_t = dr * fast_rcp(dx); hit = 3; }
        if (dz * best_t > db) { best_t = db * fast_rcp(dz); hit = 6; }

        // Unnormalized sphere intersection: b = oc·D, disc = b^2 - a*c, only compute inv_a on hit!
        const float b0 = oc0x * dx + oc0y * dy + oc0z * dz;
        if (b0 < 0.0f) {
            const float d = b0 * b0 - dir_len2 * oc0_c;
            if (d > 0.0f) {
                const float inv_a = fast_rcp(dir_len2);
                const float t = (-b0 - d * fast_rsqrt(d)) * inv_a;
                if (t > 0.002f && t < best_t) { best_t = t; hit = 0; }
            }
        }
        const float b1 = oc1x * dx + oc1y * dy + oc1z * dz;
        if (b1 < 0.0f) {
            const float d = b1 * b1 - dir_len2 * oc1_c;
            if (d > 0.0f) {
                const float inv_a = fast_rcp(dir_len2);
                const float t = (-b1 - d * fast_rsqrt(d)) * inv_a;
                if (t > 0.002f && t < best_t) { best_t = t; hit = 1; }
            }
        }

        const float hx = ox0 + dx * best_t;
        const float hy = oy0 + dy * best_t;
        const float hz = oz0 + dz * best_t;

        if (hit == 5 && hx > -0.38f && hx < 0.38f && hz > 1.05f && hz < 1.75f) {
            return 0xFFFFu;
        }

        float cr, cg, cb;
        if (hit == 0 || hit == 1) {
            // Normalize primary ray ONLY for the ~20% sphere-hit pixels!
            const float inv_d = fast_rsqrt(dir_len2);
            const float ndx = dx * inv_d, ndy = dy * inv_d, ndz = dz * inv_d;
            const float nx = (hit == 0) ? (hx - s0x) * inv_s0r : (hx - s1x) * inv_s1r;
            const float ny = (hit == 0) ? (hy - s0y) * inv_s0r : (hy - s1y) * inv_s1r;
            const float nz = (hit == 0) ? (hz - s0z) * inv_s0r : (hz - s1z) * inv_s1r;
            const float ddn = 2.0f * (ndx * nx + ndy * ny + ndz * nz);
            const float rdx = ndx - ddn * nx, rdy = ndy - ddn * ny, rdz = ndz - ddn * nz;
            float rbest = 1e9f; int rhit = -1;

            if (rdy > 1e-4f) { rbest = (1.0f - hy) * fast_rcp(rdy); rhit = 4; }
            else if (rdy < -1e-4f) { rbest = (-1.0f - hy) * fast_rcp(rdy); rhit = 5; }
            if (rdx * rbest < -1.0f - hx) { rbest = (-1.0f - hx) * fast_rcp(rdx); rhit = 2; }
            else if (rdx * rbest > 1.0f - hx) { rbest = (1.0f - hx) * fast_rcp(rdx); rhit = 3; }
            if (rdz * rbest > 2.6f - hz) { rbest = (2.6f - hz) * fast_rcp(rdz); rhit = 6; }

            if (hit != 0) {
                const float ocx = hx - s0x, ocy = hy - s0y, ocz = hz - s0z;
                const float b = ocx * rdx + ocy * rdy + ocz * rdz;
                if (b < 0.0f) {
                    const float d = b * b - (ocx * ocx + ocy * ocy + ocz * ocz - s0r2);
                    if (d > 0.0f) { const float t = -b - d * fast_rsqrt(d); if (t > 0.004f && t < rbest) { rbest = t; rhit = 0; } }
                }
            } else {
                const float ocx = hx - s1x, ocy = hy - s1y, ocz = hz - s1z;
                const float b = ocx * rdx + ocy * rdy + ocz * rdz;
                if (b < 0.0f) {
                    const float d = b * b - (ocx * ocx + ocy * ocy + ocz * ocz - s1r2);
                    if (d > 0.0f) { const float t = -b - d * fast_rsqrt(d); if (t > 0.004f && t < rbest) { rbest = t; rhit = 1; } }
                }
            }

            const float rx = hx + rdx * rbest, rz = hz + rdz * rbest;
            float rr, rg, rb;
            if (rhit == 5 && rx > -0.38f && rx < 0.38f && rz > 1.05f && rz < 1.75f) {
                rr = rg = rb = 1.0f;
            } else if (rhit == 2) { rr = 0.86f; rg = 0.14f; rb = 0.12f; }
              else if (rhit == 3) { rr = 0.14f; rg = 0.84f; rb = 0.24f; }
              else if (rhit == 0) { rr = 0.82f; rg = 0.86f; rb = 0.92f; }
              else if (rhit == 1) { rr = 0.94f; rg = 0.68f; rb = 0.22f; }
              else if (rhit == 4) {
                  const int chk = (static_cast<int>(rx * 3.0f + 16.0f) ^ static_cast<int>(rz * 3.0f + 16.0f)) & 1;
                  rr = rg = rb = chk ? 0.56f : 0.78f;
              } else { rr = 0.72f; rg = 0.72f; rb = 0.70f; }

            float lx = kLx - hx, ly = kLy - hy, lz = kLz - hz;
            const float linv = fast_rsqrt(lx * lx + ly * ly + lz * lz);
            lx *= linv; ly *= linv; lz *= linv;
            float hx_l = lx - ndx, hy_l = ly - ndy, hz_l = lz - ndz;
            const float hinv = fast_rsqrt(hx_l * hx_l + hy_l * hy_l + hz_l * hz_l);
            const float sp = std::max(0.0f, (nx * hx_l + ny * hy_l + nz * hz_l) * hinv);
            const float sp2 = sp * sp, sp4 = sp2 * sp2, spec = sp4 * sp4;

            if (hit == 0) {
                cr = rr * 0.80f + spec;
                cg = rg * 0.83f + spec;
                cb = rb * 0.86f + spec;
            } else {
                const float diff = std::max(0.0f, nx * lx + ny * ly + nz * lz);
                cr = 0.95f * (0.20f + 0.62f * diff) + rr * 0.28f + spec;
                cg = 0.68f * (0.20f + 0.62f * diff) + rg * 0.28f + spec;
                cb = 0.22f * (0.20f + 0.62f * diff) + rb * 0.28f + spec;
            }
        } else {
            float nx = 0, ny = 0, nz = 0;
            float ar = 0.85f, ag = 0.84f, ab = 0.80f;
            if (hit == 2)      { nx =  1; ar = 0.86f; ag = 0.14f; ab = 0.12f; }
            else if (hit == 3) { nx = -1; ar = 0.14f; ag = 0.84f; ab = 0.24f; }
            else if (hit == 4) {
                ny = -1;
                if ((static_cast<int>(hx * 3.0f + 16.0f) ^ static_cast<int>(hz * 3.0f + 16.0f)) & 1) {
                    ar = 0.62f; ag = 0.62f; ab = 0.60f;
                }
            } else if (hit == 5) ny = 1;
            else nz = -1;

            float lx = kLx - hx, ly = kLy - hy, lz = kLz - hz;
            const float ldist2 = lx * lx + ly * ly + lz * lz;
            const float linv = fast_rsqrt(ldist2);
            const float ldist = ldist2 * linv;
            lx *= linv; ly *= linv; lz *= linv;
            const float ndotl = std::max(0.0f, nx * lx + ny * ly + nz * lz);
            float shade = 0.22f;
            if (ndotl > 0.0f && hit != 5) {
                bool occluded = false;
                // Sqrt-free algebraic occlusion test: t_near = -sb - sqrt(d) < ldist iff (-sb <= ldist) or (d > (-sb - ldist)^2).
                const float oc0sx = hx - s0x, oc0sy = hy - s0y, oc0sz = hz - s0z;
                const float sb0 = oc0sx * lx + oc0sy * ly + oc0sz * lz;
                if (sb0 < 0.0f) {
                    const float d = sb0 * sb0 - (oc0sx * oc0sx + oc0sy * oc0sy + oc0sz * oc0sz - s0r2);
                    if (d > 0.0f) {
                        const float excess = -sb0 - ldist;
                        if (excess <= 0.0f || d > excess * excess) occluded = true;
                    }
                }
                if (!occluded) {
                    const float oc1sx = hx - s1x, oc1sy = hy - s1y, oc1sz = hz - s1z;
                    const float sb1 = oc1sx * lx + oc1sy * ly + oc1sz * lz;
                    if (sb1 < 0.0f) {
                        const float d = sb1 * sb1 - (oc1sx * oc1sx + oc1sy * oc1sy + oc1sz * oc1sz - s1r2);
                        if (d > 0.0f) {
                            const float excess = -sb1 - ldist;
                            if (excess <= 0.0f || d > excess * excess) occluded = true;
                        }
                    }
                }
                if (!occluded) shade += (ndotl * 2.1f) * fast_rcp(0.8f + ldist2 * 0.35f);
            }
            cr = ar * shade + std::max(0.0f, (1.0f - hx) * 0.04f);
            cg = ag * shade + std::max(0.0f, (1.0f + hx) * 0.035f);
            cb = ab * shade;
        }

        const uint8_t r8 = static_cast<uint8_t>(std::min(255.0f, cr * 255.0f));
        const uint8_t g8 = static_cast<uint8_t>(std::min(255.0f, cg * 255.0f));
        const uint8_t b8 = static_cast<uint8_t>(std::min(255.0f, cb * 255.0f));
        return rgb565be(r8, g8, b8);
    };

    for (int lr = 0; lr < sh; ++lr) {
        const int y = sy + lr;
        uint16_t* row_dst = base + lr * g.w;
        // Reuse even-row trace directly on odd rows -> 2x faster, exact 2x2 pixel blocks!
        if ((y & 1) != 0 && lr > 0) {
            std::memcpy(row_dst, row_dst - g.w, row_bytes);
            continue;
        }
        const int dy_c = y - kCy;
        const int dy_c2 = dy_c * dy_c;
        const float vy = ((y & ~1) - kCy) * (1.0f / 205.0f);
        const float vy2 = vy * vy;
        // Hoist floor/ceiling ray distances ONCE per row!
        const float t_fl = (vy >  1e-4f) ? df * fast_rcp(vy) : 1e9f;
        const float t_ce = (vy < -1e-4f) ? dc * fast_rcp(vy) : 1e9f;
        uint32_t* p32 = reinterpret_cast<uint32_t*>(row_dst);
        for (int i = 0; i < pairs; ++i) {
            const int x = g.x0 + (i << 1);
            const int dx_c = x - kCx;
            if (dx_c * dx_c + dy_c2 > 235 * 235) {
                p32[i] = 0;
                continue;
            }
            const float vx = (x - kCx) * (1.0f / 205.0f);
            const float dx = vx * cy + sy_r;
            const float dz = -vx * sy_r + cy;
            const float dir_len2 = dx * dx + vy2 + dz * dz;
            p32[i] = pack2(trace_ray(dx, vy, dz, dir_len2, t_fl, t_ce));
        }
    }
}

void OpenGlSuite::renderTexCubeSlice(int, const raw_hw::StripGeom& g, int sy, int sh, uint16_t* base) const
{
    std::memset(base, 0x00, static_cast<size_t>(g.w) * sh * sizeof(uint16_t));
    const int strip_end = sy + sh;

    for (int i = 0; i < cube_vis_count_ && i < 3; ++i) {
        const ProjCubeFace& f = cube_vis_[i];
        if (f.max_y < sy || f.min_y >= strip_end) continue;
        const uint16_t* lit_tex = cube_lit_tex_ + i * 4096;
        const float w0 = fast_rcp(f.rz[0]), w1 = fast_rcp(f.rz[1]), w2 = fast_rcp(f.rz[2]), w3 = fast_rcp(f.rz[3]);
        fill_tri_tex_prelit(base, g.x0, sy, g.w, sh,
                            f.x[0], f.y[0], w0, f.u[0]*w0, f.v[0]*w0,
                            f.x[1], f.y[1], w1, f.u[1]*w1, f.v[1]*w1,
                            f.x[2], f.y[2], w2, f.u[2]*w2, f.v[2]*w2,
                            lit_tex);
        fill_tri_tex_prelit(base, g.x0, sy, g.w, sh,
                            f.x[0], f.y[0], w0, f.u[0]*w0, f.v[0]*w0,
                            f.x[2], f.y[2], w2, f.u[2]*w2, f.v[2]*w2,
                            f.x[3], f.y[3], w3, f.u[3]*w3, f.v[3]*w3,
                            lit_tex);
    }
}

// 2. Liquid Chrome SDF Metaballs (tight bounding box + 2x2 exact row-reuse + studio MatCap chrome!).
void OpenGlSuite::renderMetaballsSlice(const raw_hw::StripGeom& g, int sy, int sh, uint16_t* base) const
{
    const size_t bytes = static_cast<size_t>(g.w) * sh * sizeof(uint16_t);
    std::memset(base, 0x00, bytes);
    const int strip_end = sy + sh;
    if (strip_end <= mb_min_y_ || sy > mb_max_y_) return;

    const float b0x = mb_blobs_[0].x, b0y = mb_blobs_[0].y, b0r = mb_blobs_[0].r2;
    const float b1x = mb_blobs_[1].x, b1y = mb_blobs_[1].y, b1r = mb_blobs_[1].r2;
    const float b2x = mb_blobs_[2].x, b2y = mb_blobs_[2].y, b2r = mb_blobs_[2].r2;
    const float b3x = mb_blobs_[3].x, b3y = mb_blobs_[3].y, b3r = mb_blobs_[3].r2;
    const int i_lo = std::max(0, (mb_min_x_ - g.x0) >> 1);
    const int i_hi = std::min(g.w >> 1, (mb_max_x_ - g.x0) >> 1);
    if (i_lo >= i_hi) return;
    const size_t row_bytes = static_cast<size_t>(g.w) * sizeof(uint16_t);
    const uint16_t rim_be = raw_hw::lerp50_be(0, rgb565be(55, 195, 255));
    const uint32_t rim32 = pack2(rim_be);

    for (int lr = 0; lr < sh; ++lr) {
        const int y = sy + lr;
        if (y < mb_min_y_ || y > mb_max_y_) continue;
        uint16_t* row_dst = base + lr * g.w;
        if ((y & 1) != 0 && lr > 0) {
            std::memcpy(row_dst + (i_lo << 1), row_dst - g.w + (i_lo << 1), static_cast<size_t>(i_hi - i_lo) * 4);
            continue;
        }
        const float py = ((y & ~1) - kCy) * (1.0f / 185.0f);
        const float dy0 = py - b0y, dy0_2 = dy0 * dy0 + 0.015f;
        const float dy1 = py - b1y, dy1_2 = dy1 * dy1 + 0.015f;
        const float dy2 = py - b2y, dy2_2 = dy2 * dy2 + 0.015f;
        const float dy3 = py - b3y, dy3_2 = dy3 * dy3 + 0.015f;
        uint32_t* p32 = reinterpret_cast<uint32_t*>(row_dst);
        for (int i = i_lo; i < i_hi; ++i) {
            const int x = g.x0 + (i << 1);
            const float px = (x - kCx) * (1.0f / 185.0f);
            const float dx0 = px - b0x, dx1 = px - b1x, dx2 = px - b2x, dx3 = px - b3x;
            const float inv0 = fast_rcp(dx0 * dx0 + dy0_2);
            const float inv1 = fast_rcp(dx1 * dx1 + dy1_2);
            const float inv2 = fast_rcp(dx2 * dx2 + dy2_2);
            const float inv3 = fast_rcp(dx3 * dx3 + dy3_2);
            const float f0 = b0r * inv0, f1 = b1r * inv1, f2 = b2r * inv2, f3 = b3r * inv3;
            const float field = f0 + f1 + f2 + f3;
            if (field < 1.18f) {
                if (field > 1.00f) p32[i] = rim32;
                continue;
            }
            const float gx = -(f0 * inv0 * dx0 + f1 * inv1 * dx1 + f2 * inv2 * dx2 + f3 * inv3 * dx3) * 0.42f;
            const float gy = -(f0 * inv0 * dy0 + f1 * inv1 * dy1 + f2 * inv2 * dy2 + f3 * inv3 * dy3) * 0.42f;
            const float gz = (field - 1.18f) * 1.0f + 0.85f;
            const float inv_n = fast_rsqrt(gx * gx + gy * gy + gz * gz + 1e-4f);
            const int ui = std::clamp<int>(static_cast<int>((gx * inv_n + 1.0f) * 31.5f), 0, 63);
            const int vi = std::clamp<int>(static_cast<int>((gy * inv_n + 1.0f) * 31.5f), 0, 63);
            p32[i] = pack2(matcap_[(vi << 6) | ui]);
        }
    }
    (void)row_bytes;
}

// 3. Real-time MatCap Chrome 3D (2,3) Trefoil Torus Knot!
void OpenGlSuite::renderTorusKnotSlice(int core_idx, const raw_hw::StripGeom& g, int sy, int sh, uint16_t* base) const
{
    uint16_t* zb = zbuf_[core_idx & 1];
    const size_t bytes = static_cast<size_t>(g.w) * sh * sizeof(uint16_t);
    std::memset(base, 0x00, bytes);
    const int strip_end = sy + sh;
    bool z_cleared = false;
    for (int i = 0; i < vis_tri_count_; ++i) {
        const ScreenTri& t = vis_tris_[i];
        if (t.max_y < sy || t.min_y >= strip_end) continue;
        if (!z_cleared) { std::memset(zb, 0xFF, bytes); z_cleared = true; }
        fill_tri_matcap_z(base, zb, g.x0, sy, g.w, sh,
                          t.x0, t.y0, t.z0, t.s0, t.v0,
                          t.x1, t.y1, t.z1, t.s1, t.v1,
                          t.x2, t.y2, t.z2, t.s2, t.v2,
                          matcap_);
    }
}

// 4. Classic receding neon cyber tunnel (ring vertices precomputed once/frame -> 100+ FPS!).
void OpenGlSuite::renderNeonTunnelSlice(const raw_hw::StripGeom& g, int sy, int sh, uint16_t* base) const
{
    std::memset(base, 0x00, static_cast<size_t>(g.w) * sh * sizeof(uint16_t));
    for (int ri = 0; ri < kTunRings; ++ri) {
        const uint16_t col = tun_rcol_[ri];
        const uint16_t scol = tun_scol_[ri];
        for (int si = 0; si < kTunSegs; ++si) {
            const int s1 = (si + 1) & (kTunSegs - 1);
            draw_line_strip(base, g.x0, sy, g.w, sh, tun_rx_[ri][si], tun_ry_[ri][si], tun_rx_[ri][s1], tun_ry_[ri][s1], col);
            if (ri + 1 < kTunRings) {
                draw_line_strip(base, g.x0, sy, g.w, sh, tun_rx_[ri][si], tun_ry_[ri][si], tun_rx_[ri + 1][si], tun_ry_[ri + 1][si], scol);
            }
        }
    }
}

// 5. TURBO 1984 Amiga Boing! (zero per-pixel atan2/asin/sqrt/floor, hoisted grid & floor -> ~100 FPS!).
void OpenGlSuite::renderBoingBallSlice(const raw_hw::StripGeom& g, int sy, int sh, uint16_t* base) const
{
    const uint16_t bg_be     = rgb565be(16, 12, 24);
    const uint16_t grid_be   = rgb565be(175, 45, 220);
    const uint16_t red_hi    = rgb565be(250, 32, 36);
    const uint16_t red_lo    = rgb565be(128, 14, 18);
    const uint16_t white_hi  = rgb565be(252, 252, 255);
    const uint16_t white_lo  = rgb565be(124, 122, 134);
    const uint16_t shadow_be = raw_hw::lerp50_be(bg_be, rgb565be(42, 10, 54));
    const uint16_t shadow_g  = raw_hw::lerp50_be(grid_be, rgb565be(42, 10, 54));
    const uint32_t bg32      = pack2(bg_be);
    const uint32_t grid32    = pack2(grid_be);

    const int bx = static_cast<int>(boing_x_), by = static_cast<int>(boing_y_);
    const int br = static_cast<int>(boing_r_), br2 = br * br;
    const int sh_x = bx + 32, sh_y = by + 18, sh_r2 = (br2 * 96) / 100;
    const float inv_r = 1.0f / boing_r_;
    const float tc = boing_tilt_c_, ts = boing_tilt_s_;
    const float spin = boing_spin_;
    const int strip_end = sy + sh;
    const int x_end = g.x0 + g.w;

    for (int y = sy; y < strip_end; ++y) {
        uint16_t* row = base + (y - sy) * g.w;
        uint32_t* r32 = reinterpret_cast<uint32_t*>(row);
        const int pairs = g.w >> 1;

        if (y <= 378) {
            const bool is_hgrid = (y >= 90 && ((y - 90) % 36 == 0));
            if (is_hgrid) {
                for (int i = 0; i < pairs; ++i) r32[i] = grid32;
            } else {
                for (int i = 0; i < pairs; ++i) r32[i] = bg32;
                for (int gx = 90; gx <= 378; gx += 36) {
                    if (gx >= g.x0 && gx < x_end) row[gx - g.x0] = grid_be;
                }
            }
            // Fast span-clipped wall shadow!
            const int sdy = y - sh_y, sdy2 = sdy * sdy;
            if (sdy2 < sh_r2) {
                const int sdx = static_cast<int>(std::sqrt(static_cast<float>(sh_r2 - sdy2)));
                const int xl = std::max<int>(g.x0, sh_x - sdx);
                const int xr = std::min(x_end - 1, sh_x + sdx);
                for (int x = xl; x <= xr; ++x) {
                    row[x - g.x0] = (row[x - g.x0] == grid_be) ? shadow_g : shadow_be;
                }
            }
        } else {
            // Perspective floor grid (hoist row z once, zero per-pixel divides or libm floor!).
            for (int i = 0; i < pairs; ++i) r32[i] = bg32;
            const float fz = 1.0f / (static_cast<float>(y - 356) * 0.032f);
            const float fz_frac = fz - static_cast<int>(fz);
            if (fz_frac < 0.14f) {
                for (int i = 0; i < pairs; ++i) r32[i] = grid32;
            } else {
                const float step_x = fz * 0.08f;
                const int32_t dx_fp = static_cast<int32_t>(step_x * 65536.0f);
                int32_t u_fp = static_cast<int32_t>((static_cast<float>(g.x0 - kCx) * step_x + 16.0f) * 65536.0f);
                for (int x = g.x0; x < x_end; ++x) {
                    if ((u_fp & 0xFFFF) < 5898) row[x - g.x0] = grid_be; // < 0.09
                    u_fp += dx_fp;
                }
            }
        }

        // Fast chord-bounded zero-sqrt/zero-atan2/zero-asin Boing sphere!
        const int dy = y - by, dy2 = dy * dy;
        if (dy2 < br2) {
            const int max_dx = static_cast<int>(std::sqrt(static_cast<float>(br2 - dy2)));
            if (max_dx <= 0) continue;
            const int xl = std::max<int>(g.x0, bx - max_dx);
            const int xr = std::min(x_end - 1, bx + max_dx);
            const float ny = static_cast<float>(dy) * inv_r;
            const float row_r = static_cast<float>(max_dx) * inv_r;
            const float inv_k = 127.5f / static_cast<float>(max_dx);
            for (int x = xl; x <= xr; ++x) {
                const int dx = x - bx;
                const int k = std::clamp<int>(static_cast<int>(dx * inv_k) + 128, 0, 255);
                const float nx = static_cast<float>(dx) * inv_r;
                const float nz = -row_r * g_boing_cos[k];
                const float tx = nx * tc - ny * ts;
                const float ty = nx * ts + ny * tc;
                // Map tilted longitude/latitude with precomputed asin LUT (zero libm calls!).
                const float t_len_inv = fast_rsqrt(tx * tx + nz * nz + 1e-4f);
                const int uk = std::clamp<int>(static_cast<int>(tx * t_len_inv * 127.5f) + 128, 0, 255);
                const float lon = g_boing_asin[uk] + spin;
                const int vk = std::clamp<int>(static_cast<int>(ty * 127.5f) + 128, 0, 255);
                const float lat = g_boing_asin[vk];
                const int iu = static_cast<int>(lon * (8.0f / kPi) + 64.0f);
                const int iv = static_cast<int>(lat * (8.0f / kPi) + 64.0f);
                const bool is_red = ((iu ^ iv) & 1) != 0;
                const float lit = nx * -0.45f + ny * -0.40f + nz * -0.80f;
                row[x - g.x0] = is_red ? (lit > 0.22f ? red_hi : red_lo)
                                       : (lit > 0.22f ? white_hi : white_lo);
            }
        }
    }
}

void OpenGlSuite::renderHudSlice(const raw_hw::StripGeom& g, int sy, int sh, uint16_t* base,
                                 const HudState& hud) const
{
    const uint16_t white_be = rgb565be(235, 240, 248);
    const uint16_t lime_be  = rgb565be(70, 255, 110);
    const uint16_t amber_be = rgb565be(255, 195, 45);
    const uint16_t cyan_be  = rgb565be(80, 220, 255);

    if (sy < 58 && sy + sh > 24) {
        hud::fillRectInStrip(base, g.x0, sy, g.w, sh, 126, 26, 216, 30, 0, true);
        const int title_w = static_cast<int>(std::strlen(hud.scene_name)) * 12;
        hud::drawTextInStrip(base, g.x0, sy, g.w, sh, kCx - title_w / 2, 32, 2, hud.scene_name, cyan_be);
    }
    if (sy < 436 && sy + sh > 372) {
        hud::fillRectInStrip(base, g.x0, sy, g.w, sh, 124, 372, 220, 62, 0, true);
        const uint16_t fps_col = hud.fps >= 55.0f ? lime_be : amber_be;
        hud::drawTextInStrip(base, g.x0, sy, g.w, sh, 136, 376, 3, hud.fps_line, fps_col);
        hud::drawTextInStrip(base, g.x0, sy, g.w, sh, 168, 404, 1, hud.info_line,
                             hud.te_enabled ? lime_be : white_be);

        constexpr int gx0 = 138, gy_bot = 430, max_bar_h = 14;
        if (sy < gy_bot + 1 && sy + sh > gy_bot - max_bar_h) {
            for (int i = 0; i < 48; ++i) {
                const uint16_t us = hud.history_us[(hud.history_head + i) % 48];
                const int bh = std::clamp<int>(us / 2000, 1, max_bar_h);
                const uint16_t bc = us <= 16700 ? lime_be : amber_be;
                hud::fillRectInStrip(base, g.x0, sy, g.w, sh, gx0 + i * 4, gy_bot - bh, 3, bh, bc);
            }
        }
    }
}

} // namespace glx
