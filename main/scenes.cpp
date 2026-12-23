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

// Authentic OpenGL light from Mesa glxgears.c: pos = { 5.0, 5.0, 10.0, 0.0 } (+Y down in screen space).
constexpr float kLightX =  0.408248f;
constexpr float kLightY = -0.408248f;
constexpr float kLightZ = -0.816497f;

inline uint32_t pack2(uint16_t c)
{
    return static_cast<uint32_t>(c) | (static_cast<uint32_t>(c) << 16);
}

inline uint16_t scale_rgb565_to_be(uint16_t native, int intensity_q8)
{
    if (intensity_q8 <= 0) return 0;
    if (intensity_q8 > 320) intensity_q8 = 320;
    uint32_t r = ((native >> 11) & 0x1Fu) * intensity_q8 >> 8;
    uint32_t g = ((native >> 5)  & 0x3Fu) * intensity_q8 >> 8;
    uint32_t b = (native & 0x1Fu)         * intensity_q8 >> 8;
    if (r > 31) r = 31;
    if (g > 63) g = 63;
    if (b > 31) b = 31;
    const uint16_t out = static_cast<uint16_t>((r << 11) | (g << 5) | b);
    return static_cast<uint16_t>((out >> 8) | (out << 8));
}

inline void fill_tri_z(uint16_t* dst, uint16_t* zbuf, int sx, int sy, int sw, int sh,
                       int x0, int y0, int z0, int x1, int y1, int z1, int x2, int y2, int z2,
                       uint16_t col_be)
{
    if (y0 > y1) { std::swap(y0, y1); std::swap(x0, x1); std::swap(z0, z1); }
    if (y1 > y2) { std::swap(y1, y2); std::swap(x1, x2); std::swap(z1, z2); }
    if (y0 > y1) { std::swap(y0, y1); std::swap(x0, x1); std::swap(z0, z1); }
    const int strip_end = sy + sh;
    if (y2 < sy || y0 >= strip_end || y0 == y2) return;

    const int dy02 = y2 - y0;
    const int32_t dx02 = ((x2 - x0) << 12) / dy02;
    const int32_t dz02 = ((z2 - z0) << 10) / dy02;
    const int row_start = std::max(y0, sy);
    const int row_end   = std::min(y2, strip_end - 1);
    const int x_max     = sx + sw - 1;

    auto draw_span = [&](int y, int32_t xa_fp, int32_t za_fp, int32_t xb_fp, int32_t zb_fp) {
        int l = xa_fp >> 12, r = xb_fp >> 12;
        int32_t zl = za_fp, zr = zb_fp;
        if (l > r) { std::swap(l, r); std::swap(zl, zr); }
        if (r < sx || l > x_max) return;
        const int span = r - l;
        const int32_t dz_dx = (span > 0) ? ((zr - zl) / span) : 0;
        if (l < sx) { zl += dz_dx * (sx - l); l = sx; }
        if (r > x_max) r = x_max;
        const int off = (y - sy) * sw + (l - sx);
        uint16_t* p = dst + off;
        uint16_t* zp = zbuf + off;
        int32_t z_cur = zl;
        for (int x = l; x <= r; ++x) {
            const uint16_t z16 = static_cast<uint16_t>(z_cur >> 10);
            if (z16 < *zp) { *zp = z16; *p = col_be; }
            ++p; ++zp; z_cur += dz_dx;
        }
    };

    if (y1 > y0 && row_start < y1) {
        const int dy01 = y1 - y0;
        const int32_t dx01 = ((x1 - x0) << 12) / dy01;
        const int32_t dz01 = ((z1 - z0) << 10) / dy01;
        const int t_end = std::min(y1 - 1, row_end);
        const int skip = row_start - y0;
        int32_t xa = (x0 << 12) + dx02 * skip, za = (z0 << 10) + dz02 * skip;
        int32_t xb = (x0 << 12) + dx01 * skip, zb = (z0 << 10) + dz01 * skip;
        for (int y = row_start; y <= t_end; ++y) {
            draw_span(y, xa, za, xb, zb);
            xa += dx02; za += dz02; xb += dx01; zb += dz01;
        }
    }
    if (y2 > y1 && row_end >= y1) {
        const int dy12 = y2 - y1;
        const int32_t dx12 = ((x2 - x1) << 12) / dy12;
        const int32_t dz12 = ((z2 - z1) << 10) / dy12;
        const int b_start = std::max(y1, sy);
        const int skip_a = b_start - y0, skip_b = b_start - y1;
        int32_t xa = (x0 << 12) + dx02 * skip_a, za = (z0 << 10) + dz02 * skip_a;
        int32_t xb = (x1 << 12) + dx12 * skip_b, zb = (z1 << 10) + dz12 * skip_b;
        for (int y = b_start; y <= row_end; ++y) {
            draw_span(y, xa, za, xb, zb);
            xa += dx02; za += dz02; xb += dx12; zb += dz12;
        }
    }
}

// True glShadeModel(GL_SMOOTH) Gouraud-shaded Z-buffered triangle rasterizer (Utah Teapot!).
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
    const int32_t dx02 = ((x2 - x0) << 12) / dy02;
    const int32_t dz02 = ((z2 - z0) << 10) / dy02;
    const int32_t ds02 = ((s2 - s0) << 12) / dy02;
    const int row_start = std::max(y0, sy);
    const int row_end   = std::min(y2, strip_end - 1);
    const int x_max     = sx + sw - 1;

    auto draw_span = [&](int y, int32_t xa, int32_t za, int32_t sa, int32_t xb, int32_t zb, int32_t sb) {
        int l = xa >> 12, r = xb >> 12;
        int32_t zl = za, zr = zb, sl = sa, sr = sb;
        if (l > r) { std::swap(l, r); std::swap(zl, zr); std::swap(sl, sr); }
        if (r < sx || l > x_max) return;
        const int span = r - l;
        const int32_t dz_dx = (span > 0) ? ((zr - zl) / span) : 0;
        const int32_t ds_dx = (span > 0) ? ((sr - sl) / span) : 0;
        if (l < sx) {
            const int clip = sx - l;
            zl += dz_dx * clip;
            sl += ds_dx * clip;
            l = sx;
        }
        if (r > x_max) r = x_max;
        const int off = (y - sy) * sw + (l - sx);
        uint16_t* p = dst + off;
        uint16_t* zp = zbuf + off;
        int32_t z_cur = zl, s_cur = sl;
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

    if (y1 > y0 && row_start < y1) {
        const int dy01 = y1 - y0;
        const int32_t dx01 = ((x1 - x0) << 12) / dy01;
        const int32_t dz01 = ((z1 - z0) << 10) / dy01;
        const int32_t ds01 = ((s1 - s0) << 12) / dy01;
        const int t_end = std::min(y1 - 1, row_end);
        const int skip = row_start - y0;
        int32_t xa = (x0 << 12) + dx02 * skip, za = (z0 << 10) + dz02 * skip, sa = (s0 << 12) + ds02 * skip;
        int32_t xb = (x0 << 12) + dx01 * skip, zb = (z0 << 10) + dz01 * skip, sb = (s0 << 12) + ds01 * skip;
        for (int y = row_start; y <= t_end; ++y) {
            draw_span(y, xa, za, sa, xb, zb, sb);
            xa += dx02; za += dz02; sa += ds02; xb += dx01; zb += dz01; sb += ds01;
        }
    }
    if (y2 > y1 && row_end >= y1) {
        const int dy12 = y2 - y1;
        const int32_t dx12 = ((x2 - x1) << 12) / dy12;
        const int32_t dz12 = ((z2 - z1) << 10) / dy12;
        const int32_t ds12 = ((s2 - s1) << 12) / dy12;
        const int b_start = std::max(y1, sy);
        const int sa_skip = b_start - y0, sb_skip = b_start - y1;
        int32_t xa = (x0 << 12) + dx02 * sa_skip, za = (z0 << 10) + dz02 * sa_skip, sa = (s0 << 12) + ds02 * sa_skip;
        int32_t xb = (x1 << 12) + dx12 * sb_skip, zb = (z1 << 10) + dz12 * sb_skip, sb = (s1 << 12) + ds12 * sb_skip;
        for (int y = b_start; y <= row_end; ++y) {
            draw_span(y, xa, za, sa, xb, zb, sb);
            xa += dx02; za += dz02; sa += ds02; xb += dx12; zb += dz12; sb += ds12;
        }
    }
}

// Perspective-correct (u/z, v/z, 1/z) bump-mapped Z-buffered triangle rasterizer (16-px affine sub-spans).
inline void fill_tri_tex_bump_z(uint16_t* dst, uint16_t* zbuf, int sx, int sy, int sw, int sh,
                                int x0, int y0, float w0, float u0, float v0,
                                int x1, int y1, float w1, float u1, float v1,
                                int x2, int y2, float w2, float u2, float v2,
                                const uint16_t* tex64, const int8_t* nx64, const int8_t* ny64,
                                float lx, float ly, float lz)
{
    if (y0 > y1) { std::swap(y0,y1); std::swap(x0,x1); std::swap(w0,w1); std::swap(u0,u1); std::swap(v0,v1); }
    if (y1 > y2) { std::swap(y1,y2); std::swap(x1,x2); std::swap(w1,w2); std::swap(u1,u2); std::swap(v1,v2); }
    if (y0 > y1) { std::swap(y0,y1); std::swap(x0,x1); std::swap(w0,w1); std::swap(u0,u1); std::swap(v0,v1); }
    const int strip_end = sy + sh;
    if (y2 < sy || y0 >= strip_end || y0 == y2) return;

    const float inv_dy02 = 1.0f / static_cast<float>(y2 - y0);
    const float dx02 = (x2 - x0) * inv_dy02;
    const float dw02 = (w2 - w0) * inv_dy02;
    const float du02 = (u2 - u0) * inv_dy02;
    const float dv02 = (v2 - v0) * inv_dy02;

    const int row_start = std::max(y0, sy);
    const int row_end   = std::min(y2, strip_end - 1);
    const int x_max     = sx + sw - 1;
    const int lx_q8 = static_cast<int>(lx * 256.0f);
    const int ly_q8 = static_cast<int>(ly * 256.0f);
    const int lz_q8 = static_cast<int>(lz * 256.0f);

    auto draw_span = [&](int y, float xa, float wa, float ua, float va, float xb, float wb, float ub, float vb) {
        if (xa > xb) { std::swap(xa,xb); std::swap(wa,wb); std::swap(ua,ub); std::swap(va,vb); }
        int l = static_cast<int>(xa);
        int r = static_cast<int>(xb);
        if (r < sx || l > x_max || r <= l) return;

        const float inv_dx = 1.0f / (xb - xa);
        const float dw = (wb - wa) * inv_dx;
        const float du = (ub - ua) * inv_dx;
        const float dv = (vb - va) * inv_dx;
        if (l < sx) {
            const float clip = static_cast<float>(sx - l);
            wa += dw * clip; ua += du * clip; va += dv * clip; l = sx;
        }
        if (r > x_max) r = x_max;

        const int off = (y - sy) * sw + (l - sx);
        uint16_t* p = dst + off;
        uint16_t* zp = zbuf + off;

        int x = l;
        while (x <= r) {
            const int chunk_end = std::min(r, x + 15);
            const int len = chunk_end - x;
            const float z_a = 1.0f / wa;
            const float tx_a = ua * z_a;
            const float ty_a = va * z_a;
            const uint16_t z16_a = static_cast<uint16_t>(std::clamp(static_cast<int>(z_a * 1024.0f), 1, 65000));

            int32_t u_fp = static_cast<int32_t>(tx_a * 65536.0f);
            int32_t v_fp = static_cast<int32_t>(ty_a * 65536.0f);
            int32_t du_fp = 0, dv_fp = 0;

            if (len > 0) {
                const float wb_c = wa + dw * len;
                const float ub_c = ua + du * len;
                const float vb_c = va + dv * len;
                const float z_b = 1.0f / wb_c;
                du_fp = static_cast<int32_t>((ub_c * z_b - tx_a) * 65536.0f / len);
                dv_fp = static_cast<int32_t>((vb_c * z_b - ty_a) * 65536.0f / len);
            }

            for (int px = x; px <= chunk_end; ++px) {
                if (z16_a < *zp) {
                    *zp = z16_a;
                    const int ti = (((v_fp >> 16) & 63) << 6) | ((u_fp >> 16) & 63);
                    // Tangent-space bump lighting (N . L): N = (nx/127, ny/127, ~1).
                    int ndotl = (nx64[ti] * lx_q8 + ny64[ti] * ly_q8 + 115 * lz_q8) >> 7;
                    if (ndotl < 0) ndotl = 0;
                    const int lit = 76 + ((ndotl * 240) >> 8);
                    *p = scale_rgb565_to_be(tex64[ti], lit);
                }
                ++p; ++zp; u_fp += du_fp; v_fp += dv_fp;
            }
            wa += dw * (len + 1);
            ua += du * (len + 1);
            va += dv * (len + 1);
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

inline float dot3(float ax, float ay, float az, float bx, float by, float bz)
{
    return ax * bx + ay * by + az * bz;
}

} // namespace

const char* sceneName(SceneId id)
{
    switch (id) {
        case SceneId::GlxGears:  return "GLXGEARS";
        case SceneId::Teapot:    return "UTAH TEAPOT";
        case SceneId::CornellRt: return "CORNELL RT";
        case SceneId::TexCube:   return "TEX+BUMP CUBE";
        default:                 return "OPENGL";
    }
}

void HudState::refreshStrings(int info_val, SceneId id)
{
    std::snprintf(fps_line, sizeof(fps_line), "%.1f FPS", fps);
    if (id == SceneId::CornellRt) {
        std::snprintf(info_line, sizeof(info_line), "TE:%s 2X2 RT", te_enabled ? "ON" : "OFF");
    } else if (id == SceneId::TexCube) {
        std::snprintf(info_line, sizeof(info_line), "TE:%s PERSP+BUMP", te_enabled ? "ON" : "OFF");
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
    tp_idx_   = static_cast<TeapotTri*>(heap_caps_malloc(sizeof(TeapotTri) * kMaxTeapotTris, caps));
    if (!zbuf_[0] || !zbuf_[1] || !vis_tris_ || !tp_pos_ || !tp_nrm_ || !tp_idx_) return false;

    // 1. glxgears
    bakeGear(0, 1.0f, 4.0f, 1.0f, 20, 0.7f, -3.0f,  2.0f, 0.0f,  1.0f,   0.0f, 0.85f, 0.10f, 0.02f);
    bakeGear(1, 0.5f, 2.0f, 2.0f, 10, 0.7f,  3.1f,  2.0f, 0.0f, -2.0f,  -9.0f, 0.02f, 0.85f, 0.20f);
    bakeGear(2, 1.3f, 2.0f, 0.5f, 10, 0.7f, -3.1f, -4.2f, 0.0f, -2.0f, -14.0f, 0.20f, 0.28f, 1.00f);

    // 2. Utah Teapot
    buildTeapot();

    // 3. Textured + Bump Cube
    buildCubeTexture();

    return true;
}

void OpenGlSuite::bakeGear(int idx, float inner_r, float outer_r, float width, int teeth, float tooth_depth,
                           float px, float py, float pz, float speed, float phase_deg,
                           float cr, float cg, float cb)
{
    GearMesh& gm = gears_[idx];
    gm.pos_x = px; gm.pos_y = py; gm.pos_z = pz;
    gm.speed = speed; gm.phase_rad = phase_deg * kDeg2Rad; gm.quad_count = 0;

    for (int i = 0; i < 64; ++i) {
        const float ndotl = i / 63.0f;
        const float diff = 0.20f + 0.88f * ndotl;
        const float spec = ndotl > 0.80f ? ((ndotl - 0.80f) / 0.20f) * 0.22f : 0.0f;
        gm.shade_lut[i] = rgb565be(
            static_cast<uint8_t>(std::min(255.0f, (cr * diff + spec) * 255.0f)),
            static_cast<uint8_t>(std::min(255.0f, (cg * diff + spec) * 255.0f)),
            static_cast<uint8_t>(std::min(255.0f, (cb * diff + spec) * 255.0f)));
    }

    const float r0 = inner_r, r1 = outer_r - tooth_depth * 0.5f, r2 = outer_r + tooth_depth * 0.5f;
    const float zf = -width * 0.5f, zb = width * 0.5f;
    const float da = (2.0f * kPi / teeth) * 0.25f;

    auto add_quad = [&](const Vec3& p0, const Vec3& p1, const Vec3& p2, const Vec3& p3, const Vec3& n) {
        if (gm.quad_count >= kMaxQuadsGear) return;
        LocalQuad& q = gm.quads[gm.quad_count++];
        q.p[0] = p0; q.p[1] = p1; q.p[2] = p2; q.p[3] = p3; q.n = n;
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

        auto add_wall = [&](float x0, float y0, float x1, float y1) {
            const float ex = x1 - x0, ey = y1 - y0;
            const float inv = 1.0f / std::max(1e-4f, std::sqrt(ex * ex + ey * ey));
            add_quad({x0,y0,zf},{x1,y1,zf},{x1,y1,zb},{x0,y0,zb},{ey*inv,-ex*inv,0});
        };
        add_wall(r1*c0,r1*s0,r2*c1,r2*s1);
        add_wall(r2*c1,r2*s1,r2*c2,r2*s2);
        add_wall(r2*c2,r2*s2,r1*c3,r1*s3);
        add_wall(r1*c3,r1*s3,r1*c4,r1*s4);

        const float am = 0.5f * (a0 + a4);
        add_quad({r0*c0,r0*s0,zf},{r0*c0,r0*s0,zb},{r0*c4,r0*s4,zb},{r0*c4,r0*s4,zf},
                 {-std::cos(am),-std::sin(am),0});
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
                add_t(a, b, c);
                add_t(a, c, d);
            }
        }
    };

    // 2. Classic S-curved Spout.
    static constexpr float spout[4][2] = {{1.15f, -0.34f}, {1.92f, -0.26f}, {1.96f, 0.56f}, {2.36f, 0.78f}};
    add_tube(spout, 9, 10, 0.36f, 0.16f);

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
            // Native LE RGB565 (fast channel multiply in bump shader!).
            cube_tex_[(y << 6) | x] = static_cast<uint16_t>(((r & 0xF8u) << 8) | ((g & 0xFCu) << 3) | (b >> 3));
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
        case SceneId::GlxGears:  prepGears(dt, rotx_deg, roty_deg, rotz_deg); break;
        case SceneId::Teapot:    prepTeapot(dt, rotx_deg, roty_deg, rotz_deg); break;
        case SceneId::CornellRt: prepCornell(dt, rotx_deg, roty_deg); break;
        case SceneId::TexCube:   prepTexCube(dt, rotx_deg, roty_deg, rotz_deg); break;
        default: break;
    }
}

int OpenGlSuite::metricValue(SceneId id) const
{
    if (id == SceneId::CornellRt) return 234 * 233;
    if (id == SceneId::TexCube) return cube_vis_count_ * 2;
    return vis_tri_count_;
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

    for (const auto& gm : gears_) {
        const float ga = -(gear_angle_ * gm.speed + gm.phase_rad);
        const float cg = std::cos(ga), sg = std::sin(ga);
        const float m00 = c00 * cg + c01 * sg, m01 = -c00 * sg + c01 * cg, m02 = c02;
        const float m10 = c10 * cg + c11 * sg, m11 = -c10 * sg + c11 * cg, m12 = c12;
        const float m20 = c20 * cg + c21 * sg, m21 = -c20 * sg + c21 * cg, m22 = c22;
        const float px = gm.pos_x + off_x, py = gm.pos_y + off_y, pz = gm.pos_z;
        const float tx = c00 * px + c01 * py + c02 * pz;
        const float ty = c10 * px + c11 * py + c12 * pz;
        const float tz = c20 * px + c21 * py + c22 * pz + cam_dist;

        for (int qi = 0; qi < gm.quad_count; ++qi) {
            if (vis_tri_count_ + 2 > kMaxVisTris) break;
            const LocalQuad& q = gm.quads[qi];
            const float rnz = m20 * q.n.x + m21 * q.n.y + m22 * q.n.z;
            if (rnz >= 0.0f) continue;
            const float rnx = m00 * q.n.x + m01 * q.n.y + m02 * q.n.z;
            const float rny = m10 * q.n.x + m11 * q.n.y + m12 * q.n.z;
            float ldot = rnx * kLightX + rny * kLightY + rnz * kLightZ;
            if (ldot < 0.0f) ldot = 0.0f; else if (ldot > 1.0f) ldot = 1.0f;
            const uint16_t col = gm.shade_lut[static_cast<int>(ldot * 63.0f)];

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
            t1.x0 = sx_v[0]; t1.y0 = sy_v[0]; t1.z0 = sz_v[0];
            t1.x1 = sx_v[1]; t1.y1 = sy_v[1]; t1.z1 = sz_v[1];
            t1.x2 = sx_v[2]; t1.y2 = sy_v[2]; t1.z2 = sz_v[2];
            t1.min_y = std::min({sy_v[0], sy_v[1], sy_v[2]});
            t1.max_y = std::max({sy_v[0], sy_v[1], sy_v[2]});
            t1.color_be = col;

            ScreenTri& t2 = vis_tris_[vis_tri_count_++];
            t2.x0 = sx_v[0]; t2.y0 = sy_v[0]; t2.z0 = sz_v[0];
            t2.x1 = sx_v[2]; t2.y1 = sy_v[2]; t2.z1 = sz_v[2];
            t2.x2 = sx_v[3]; t2.y2 = sy_v[3]; t2.z2 = sz_v[3];
            t2.min_y = std::min({sy_v[0], sy_v[2], sy_v[3]});
            t2.max_y = std::max({sy_v[0], sy_v[2], sy_v[3]});
            t2.color_be = col;
        }
    }
}

void OpenGlSuite::prepTeapot(float dt, float rotx_deg, float roty_deg, float rotz_deg)
{
    tp_spin_ += dt * 42.0f;
    const float ax = (rotx_deg * 0.65f) * kDeg2Rad;
    const float ay = (roty_deg + tp_spin_) * kDeg2Rad;
    const float az = rotz_deg * kDeg2Rad;
    const float cx = std::cos(ax), sx = std::sin(ax);
    const float cy = std::cos(ay), sy = std::sin(ay);
    const float cz = std::cos(az), sz = std::sin(az);
    const float m00 = cz * cy, m01 = cz * sy * sx - sz * cx, m02 = cz * sy * cx + sz * sx;
    const float m10 = sz * cy, m11 = sz * sy * sx + cz * cx, m12 = sz * sy * cx - cz * sx;
    const float m20 = -sy,     m21 = cy * sx,                m22 = cy * cx;

    constexpr float cam_dist = 7.2f, focal = 480.0f;
    int16_t px[kMaxTeapotVerts], py[kMaxTeapotVerts];
    uint16_t pz[kMaxTeapotVerts];
    uint8_t ps[kMaxTeapotVerts];

    for (int i = 0; i < tp_vert_count_; ++i) {
        const Vec3& v = tp_pos_[i];
        const float rx = m00 * v.x + m01 * v.y + m02 * v.z;
        const float ry = m10 * v.x + m11 * v.y + m12 * v.z - 0.12f;
        const float rz = m20 * v.x + m21 * v.y + m22 * v.z + cam_dist;
        const float inv = focal / rz;
        px[i] = static_cast<int16_t>(kCx + rx * inv);
        py[i] = static_cast<int16_t>(kCy + ry * inv);
        pz[i] = static_cast<uint16_t>(std::clamp(static_cast<int>(rz * 2048.0f), 1, 65000));

        const Vec3& n = tp_nrm_[i];
        const float rnx = m00 * n.x + m01 * n.y + m02 * n.z;
        const float rny = m10 * n.x + m11 * n.y + m12 * n.z;
        const float rnz = m20 * n.x + m21 * n.y + m22 * n.z;
        // Two-sided smooth intensity so thin spout/handle interiors look solid under any angle.
        float ndotl = std::fabs(rnx * kLightX + rny * kLightY + rnz * kLightZ);
        if (ndotl > 1.0f) ndotl = 1.0f;
        ps[i] = static_cast<uint8_t>(ndotl * 63.0f);
    }

    vis_tri_count_ = 0;
    for (int i = 0; i < tp_tri_count_; ++i) {
        if (vis_tri_count_ >= kMaxVisTris) break;
        const TeapotTri& tr = tp_idx_[i];
        ScreenTri& t = vis_tris_[vis_tri_count_++];
        t.x0 = px[tr.a]; t.y0 = py[tr.a]; t.z0 = pz[tr.a]; t.s0 = ps[tr.a];
        t.x1 = px[tr.b]; t.y1 = py[tr.b]; t.z1 = pz[tr.b]; t.s1 = ps[tr.b];
        t.x2 = px[tr.c]; t.y2 = py[tr.c]; t.z2 = pz[tr.c]; t.s2 = ps[tr.c];
        t.min_y = std::min({t.y0, t.y1, t.y2});
        t.max_y = std::max({t.y0, t.y1, t.y2});
    }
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
        if (rnz >= 0.0f) continue;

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

void OpenGlSuite::renderSlice(SceneId id, int core_idx, const raw_hw::StripGeom& g,
                              int row_begin, int row_end, uint16_t* dst,
                              const HudState& hud) const
{
    if (row_begin >= row_end) return;
    const int sy = g.y0 + row_begin;
    const int sh = row_end - row_begin;
    uint16_t* base = dst + row_begin * g.w;

    switch (id) {
        case SceneId::GlxGears:  renderGearsSlice(core_idx, g, sy, sh, base); break;
        case SceneId::Teapot:    renderTeapotSlice(core_idx, g, sy, sh, base); break;
        case SceneId::CornellRt: renderCornellSlice(g, sy, sh, base); break;
        case SceneId::TexCube:   renderTexCubeSlice(core_idx, g, sy, sh, base); break;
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
        fill_tri_z(base, zb, g.x0, sy, g.w, sh,
                   t.x0, t.y0, t.z0, t.x1, t.y1, t.z1, t.x2, t.y2, t.z2, t.color_be);
    }
}

void OpenGlSuite::renderTeapotSlice(int core_idx, const raw_hw::StripGeom& g, int sy, int sh, uint16_t* base) const
{
    uint16_t* zb = zbuf_[core_idx & 1];
    const size_t bytes = static_cast<size_t>(g.w) * sh * sizeof(uint16_t);
    std::memset(base, 0x00, bytes);
    std::memset(zb,   0xFF, bytes);
    const int strip_end = sy + sh;
    for (int i = 0; i < vis_tri_count_; ++i) {
        const ScreenTri& t = vis_tris_[i];
        if (t.max_y < sy || t.min_y >= strip_end) continue;
        fill_tri_gouraud_z(base, zb, g.x0, sy, g.w, sh,
                           t.x0, t.y0, t.z0, t.s0,
                           t.x1, t.y1, t.z1, t.s1,
                           t.x2, t.y2, t.z2, t.s2,
                           tp_shade_lut_);
    }
}

// Genuine dual-core real-time ray-traced Cornell Box (2x2 pixel pairs, 1-bounce mirror reflections + hard shadows!).
void OpenGlSuite::renderCornellSlice(const raw_hw::StripGeom& g, int sy, int sh, uint16_t* base) const
{
    constexpr float kLx = 0.0f, kLy = -0.97f, kLz = 1.40f;
    const float s0x = rt_s0_pos_.x, s0y = rt_s0_pos_.y, s0z = rt_s0_pos_.z, s0r2 = rt_s0_r_ * rt_s0_r_;
    const float s1x = rt_s1_pos_.x, s1y = rt_s1_pos_.y, s1z = rt_s1_pos_.z, s1r2 = rt_s1_r_ * rt_s1_r_;
    const float ox0 = rt_cam_pos_.x, oy0 = rt_cam_pos_.y, oz0 = rt_cam_pos_.z;
    const float cy = rt_cam_cy_, sy_r = rt_cam_sy_;
    const int pairs = g.w >> 1;

    auto trace_box = [&](float ox, float oy, float oz, float dx, float dy, float dz,
                         float& cr, float& cg, float& cb, bool allow_reflect) {
        float best_t = 1e9f;
        int hit = -1; // 0=s0 mirror, 1=s1 gold, 2=left red, 3=right green, 4=floor, 5=ceil, 6=back

        // Spheres
        auto hit_sphere = [&](float sx, float sy_s, float sz, float r2, int id) {
            const float ocx = ox - sx, ocy = oy - sy_s, ocz = oz - sz;
            const float b = ocx * dx + ocy * dy + ocz * dz;
            const float c = ocx * ocx + ocy * ocy + ocz * ocz - r2;
            const float disc = b * b - c;
            if (disc > 0.0f) {
                const float t = -b - std::sqrt(disc);
                if (t > 0.002f && t < best_t) { best_t = t; hit = id; }
            }
        };
        hit_sphere(s0x, s0y, s0z, s0r2, 0);
        hit_sphere(s1x, s1y, s1z, s1r2, 1);

        // Box planes (x=±1, y=±1, z=2.6)
        if (dx < -1e-4f) { const float t = (-1.0f - ox) / dx; if (t > 0.002f && t < best_t) { best_t = t; hit = 2; } }
        if (dx >  1e-4f) { const float t = ( 1.0f - ox) / dx; if (t > 0.002f && t < best_t) { best_t = t; hit = 3; } }
        if (dy >  1e-4f) { const float t = ( 1.0f - oy) / dy; if (t > 0.002f && t < best_t) { best_t = t; hit = 4; } }
        if (dy < -1e-4f) { const float t = (-1.0f - oy) / dy; if (t > 0.002f && t < best_t) { best_t = t; hit = 5; } }
        if (dz >  1e-4f) { const float t = ( 2.6f - oz) / dz; if (t > 0.002f && t < best_t) { best_t = t; hit = 6; } }

        if (hit < 0) { cr = cg = cb = 0.0f; return; }
        const float hx = ox + dx * best_t, hy = oy + dy * best_t, hz = oz + dz * best_t;

        // Area light panel on ceiling.
        if (hit == 5 && hx > -0.38f && hx < 0.38f && hz > 1.05f && hz < 1.75f) {
            cr = cg = cb = 1.0f;
            return;
        }

        // Surface normal & albedo.
        float nx = 0, ny = 0, nz = 0;
        float ar = 0.85f, ag = 0.84f, ab = 0.80f;
        if (hit == 0) {
            const float inv = 1.0f / rt_s0_r_;
            nx = (hx - s0x) * inv; ny = (hy - s0y) * inv; nz = (hz - s0z) * inv;
            ar = 0.90f; ag = 0.94f; ab = 0.98f;
        } else if (hit == 1) {
            const float inv = 1.0f / rt_s1_r_;
            nx = (hx - s1x) * inv; ny = (hy - s1y) * inv; nz = (hz - s1z) * inv;
            ar = 0.95f; ag = 0.68f; ab = 0.22f;
        } else if (hit == 2) { nx = 1;  ar = 0.86f; ag = 0.14f; ab = 0.12f; }
          else if (hit == 3) { nx = -1; ar = 0.14f; ag = 0.84f; ab = 0.24f; }
          else if (hit == 4) {
              ny = -1;
              const bool chk = ((static_cast<int>(std::floor(hx * 3.0f)) ^ static_cast<int>(std::floor(hz * 3.0f))) & 1);
              if (chk) { ar = 0.62f; ag = 0.62f; ab = 0.60f; }
          } else if (hit == 5) { ny = 1; }
          else { nz = -1; }

        // Chrome mirror reflection ray (1 bounce).
        if (allow_reflect && (hit == 0 || hit == 1)) {
            const float ddn = 2.0f * (dx * nx + dy * ny + dz * nz);
            const float rdx = dx - ddn * nx, rdy = dy - ddn * ny, rdz = dz - ddn * nz;
            float rr = 0, rg = 0, rb = 0;
            // Recursive 1-bounce non-inline lambda? Call manual wall/sphere shade below.
            float rbest = 1e9f; int rhit = -1;
            auto rh = [&](float sx, float sy_s, float sz, float r2, int id) {
                const float ocx = hx - sx, ocy = hy - sy_s, ocz = hz - sz;
                const float b = ocx * rdx + ocy * rdy + ocz * rdz;
                const float c = ocx * ocx + ocy * ocy + ocz * ocz - r2;
                const float d = b * b - c;
                if (d > 0.0f) {
                    const float t = -b - std::sqrt(d);
                    if (t > 0.004f && t < rbest) { rbest = t; rhit = id; }
                }
            };
            if (hit != 0) rh(s0x, s0y, s0z, s0r2, 0);
            if (hit != 1) rh(s1x, s1y, s1z, s1r2, 1);
            if (rdx < -1e-4f) { const float t = (-1.0f - hx) / rdx; if (t > 0.004f && t < rbest) { rbest = t; rhit = 2; } }
            if (rdx >  1e-4f) { const float t = ( 1.0f - hx) / rdx; if (t > 0.004f && t < rbest) { rbest = t; rhit = 3; } }
            if (rdy >  1e-4f) { const float t = ( 1.0f - hy) / rdy; if (t > 0.004f && t < rbest) { rbest = t; rhit = 4; } }
            if (rdy < -1e-4f) { const float t = (-1.0f - hy) / rdy; if (t > 0.004f && t < rbest) { rbest = t; rhit = 5; } }
            if (rdz >  1e-4f) { const float t = ( 2.6f - hz) / rdz; if (t > 0.004f && t < rbest) { rbest = t; rhit = 6; } }

            const float rx = hx + rdx * rbest, rz = hz + rdz * rbest;
            if (rhit == 5 && rx > -0.38f && rx < 0.38f && rz > 1.05f && rz < 1.75f) {
                rr = rg = rb = 1.0f;
            } else if (rhit == 2) { rr = 0.86f; rg = 0.14f; rb = 0.12f; }
              else if (rhit == 3) { rr = 0.14f; rg = 0.84f; rb = 0.24f; }
              else if (rhit == 0) { rr = 0.82f; rg = 0.86f; rb = 0.92f; }
              else if (rhit == 1) { rr = 0.94f; rg = 0.68f; rb = 0.22f; }
              else if (rhit == 4) {
                  const bool chk = ((static_cast<int>(std::floor(rx * 3.0f)) ^ static_cast<int>(std::floor(rz * 3.0f))) & 1);
                  rr = rg = rb = chk ? 0.56f : 0.78f;
              } else { rr = 0.72f; rg = 0.72f; rb = 0.70f; }

            // Direct light on specular ball.
            float lx = kLx - hx, ly = kLy - hy, lz = kLz - hz;
            const float linv = 1.0f / std::sqrt(lx * lx + ly * ly + lz * lz);
            lx *= linv; ly *= linv; lz *= linv;
            const float diff = std::max(0.0f, nx * lx + ny * ly + nz * lz);
            float hx_l = lx - dx, hy_l = ly - dy, hz_l = lz - dz;
            const float hinv = 1.0f / std::sqrt(hx_l * hx_l + hy_l * hy_l + hz_l * hz_l);
            const float sp = std::max(0.0f, (nx * hx_l + ny * hy_l + nz * hz_l) * hinv);
            const float sp2 = sp * sp, sp4 = sp2 * sp2, spec = sp4 * sp4;

            if (hit == 0) { // Pure chrome mirror
                cr = rr * ar * 0.88f + spec;
                cg = rg * ag * 0.88f + spec;
                cb = rb * ab * 0.88f + spec;
            } else { // Glossy gold
                cr = ar * (0.20f + 0.62f * diff) + rr * 0.28f + spec;
                cg = ag * (0.20f + 0.62f * diff) + rg * 0.28f + spec;
                cb = ab * (0.20f + 0.62f * diff) + rb * 0.28f + spec;
            }
            return;
        }

        // Diffuse Cornell lighting + hard shadow ray toward ceiling light.
        float lx = kLx - hx, ly = kLy - hy, lz = kLz - hz;
        const float ldist2 = lx * lx + ly * ly + lz * lz;
        const float linv = 1.0f / std::sqrt(ldist2);
        lx *= linv; ly *= linv; lz *= linv;
        const float ndotl = std::max(0.0f, nx * lx + ny * ly + nz * lz);
        float shade = 0.22f;
        if (ndotl > 0.0f) {
            bool occluded = false;
            auto sh_hit = [&](float sx, float sy_s, float sz, float r2) {
                const float ocx = hx - sx, ocy = hy - sy_s, ocz = hz - sz;
                const float b = ocx * lx + ocy * ly + ocz * lz;
                const float c = ocx * ocx + ocy * ocy + ocz * ocz - r2;
                const float d = b * b - c;
                if (d > 0.0f) {
                    const float t = -b - std::sqrt(d);
                    if (t > 0.005f && t * t < ldist2) occluded = true;
                }
            };
            sh_hit(s0x, s0y, s0z, s0r2);
            if (!occluded) sh_hit(s1x, s1y, s1z, s1r2);
            if (!occluded) shade += (ndotl * 2.1f) / (0.8f + ldist2 * 0.35f);
        }
        // Subtle red/green color bleeding (radiosity fake for authentic Cornell look!).
        const float bleed_r = std::max(0.0f, (1.0f - hx) * 0.08f);
        const float bleed_g = std::max(0.0f, (1.0f + hx) * 0.07f);
        cr = ar * shade + bleed_r * 0.5f;
        cg = ag * shade + bleed_g * 0.5f;
        cb = ab * shade;
    };

    for (int lr = 0; lr < sh; ++lr) {
        const int y = sy + lr;
        const float vy = ((y & ~1) - kCy) * (1.0f / 205.0f);
        uint32_t* p32 = reinterpret_cast<uint32_t*>(base + lr * g.w);
        for (int i = 0; i < pairs; ++i) {
            const int x = g.x0 + (i << 1);
            const float vx = (x - kCx) * (1.0f / 205.0f);
            float dx = vx * cy + sy_r;
            float dy = vy;
            float dz = -vx * sy_r + cy;
            const float inv = 1.0f / std::sqrt(dx * dx + dy * dy + dz * dz);
            dx *= inv; dy *= inv; dz *= inv;

            float cr, cg, cb;
            trace_box(ox0, oy0, oz0, dx, dy, dz, cr, cg, cb, true);
            const uint8_t r8 = static_cast<uint8_t>(std::min(255.0f, cr * 255.0f));
            const uint8_t g8 = static_cast<uint8_t>(std::min(255.0f, cg * 255.0f));
            const uint8_t b8 = static_cast<uint8_t>(std::min(255.0f, cb * 255.0f));
            p32[i] = pack2(rgb565be(r8, g8, b8));
        }
    }
}

void OpenGlSuite::renderTexCubeSlice(int core_idx, const raw_hw::StripGeom& g, int sy, int sh, uint16_t* base) const
{
    uint16_t* zb = zbuf_[core_idx & 1];
    const size_t bytes = static_cast<size_t>(g.w) * sh * sizeof(uint16_t);
    std::memset(base, 0x00, bytes);
    std::memset(zb,   0xFF, bytes);
    const int strip_end = sy + sh;

    for (int i = 0; i < cube_vis_count_; ++i) {
        const ProjCubeFace& f = cube_vis_[i];
        if (f.max_y < sy || f.min_y >= strip_end) continue;
        const float w0 = 1.0f / f.rz[0], w1 = 1.0f / f.rz[1], w2 = 1.0f / f.rz[2], w3 = 1.0f / f.rz[3];
        fill_tri_tex_bump_z(base, zb, g.x0, sy, g.w, sh,
                            f.x[0], f.y[0], w0, f.u[0]*w0, f.v[0]*w0,
                            f.x[1], f.y[1], w1, f.u[1]*w1, f.v[1]*w1,
                            f.x[2], f.y[2], w2, f.u[2]*w2, f.v[2]*w2,
                            cube_tex_, cube_nx_, cube_ny_, f.lx, f.ly, f.lz);
        fill_tri_tex_bump_z(base, zb, g.x0, sy, g.w, sh,
                            f.x[0], f.y[0], w0, f.u[0]*w0, f.v[0]*w0,
                            f.x[2], f.y[2], w2, f.u[2]*w2, f.v[2]*w2,
                            f.x[3], f.y[3], w3, f.u[3]*w3, f.v[3]*w3,
                            cube_tex_, cube_nx_, cube_ny_, f.lx, f.ly, f.lz);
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
        hud::drawTextInStrip(base, g.x0, sy, g.w, sh, 148, 32, 2, hud.scene_name, cyan_be);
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
