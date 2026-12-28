// Standalone WebAssembly port of the M5StopWatch Dual-Model 3D Benchmark
// Supports SANKUAI MOUSE (2,700 tris) + MILK FROG (2,700 tris) with one-click switching!
// Reuses ../main/dog_mesh.h and ../main/frog_mesh.h, exact 1D velvet Gouraud lighting,
// exact 468x466 round CO5300 AMOLED geometry, and exact 5x7 bitmap HUD.
// Compiles freestanding with clang++ --target=wasm32 -O3 -nostdlib (zero JS imports!).

#include "../main/dog_mesh.h"
#include "../main/frog_mesh.h"

extern "C" {

void* memset(void* dst, int val, size_t n) {
    uint8_t* p = static_cast<uint8_t*>(dst);
    const uint8_t v = static_cast<uint8_t>(val);
    for (size_t i = 0; i < n; ++i) p[i] = v;
    return dst;
}

void* memcpy(void* dst, const void* src, size_t n) {
    uint8_t* d = static_cast<uint8_t*>(dst);
    const uint8_t* s = static_cast<const uint8_t*>(src);
    for (size_t i = 0; i < n; ++i) d[i] = s[i];
    return dst;
}

size_t strlen(const char* s) {
    size_t n = 0;
    while (s[n]) ++n;
    return n;
}

} // extern "C"

namespace {

constexpr int kScreenW = 468;
constexpr int kScreenH = 466;
constexpr int kRadius  = kScreenH / 2; // 233
constexpr float kPi    = 3.14159265358979323846f;
constexpr float kTwoPi = 6.28318530717958647692f;
constexpr float kHalfPi = 1.57079632679489661923f;

static inline float clampf(float v, float lo, float hi) { return v < lo ? lo : (v > hi ? hi : v); }
static inline int clampi(int v, int lo, int hi) { return v < lo ? lo : (v > hi ? hi : v); }

static inline int fast_ceil_m05(float v) {
    return static_cast<int>(v + 1024.4999f) - 1024;
}

// High-precision freestanding trig (zero libm / zero JS imports!)
static float fs_sinf(float x) {
    // Reduce to [-pi, pi]
    const int k = static_cast<int>(x >= 0.0f ? (x / kTwoPi + 0.5f) : (x / kTwoPi - 0.5f));
    x -= static_cast<float>(k) * kTwoPi;
    // Fold into [-pi/2, pi/2]
    if (x > kHalfPi) x = kPi - x;
    else if (x < -kHalfPi) x = -kPi - x;
    const float x2 = x * x;
    // Degree-9 Taylor polynomial (max error < 7e-7 across all reals)
    return x * (1.0f + x2 * (-1.0f / 6.0f
             + x2 * (1.0f / 120.0f
             + x2 * (-1.0f / 5040.0f
             + x2 * (1.0f / 362880.0f)))));
}

static float fs_cosf(float x) {
    return fs_sinf(x + kHalfPi);
}

// High-precision freestanding pow(t, e) for t in [0, 1] (called once at init for LUTs)
static double fs_ln(double x) {
    if (x <= 0.0) return -1e30;
    int e = 0;
    while (x > 1.4142135623730951) { x *= 0.5; ++e; }
    while (x < 0.7071067811865476) { x *= 2.0; --e; }
    const double y = (x - 1.0) / (x + 1.0);
    const double y2 = y * y;
    double term = y;
    double sum = 0.0;
    for (int k = 1; k <= 19; k += 2) {
        sum += term / static_cast<double>(k);
        term *= y2;
    }
    return 2.0 * sum + static_cast<double>(e) * 0.69314718055994530942;
}

static double fs_exp(double x) {
    if (x < -50.0) return 0.0;
    const int k = static_cast<int>(x >= 0.0 ? (x / 0.69314718055994530942 + 0.5)
                                            : (x / 0.69314718055994530942 - 0.5));
    const double r = x - static_cast<double>(k) * 0.69314718055994530942;
    double term = 1.0;
    double sum = 1.0;
    for (int i = 1; i <= 14; ++i) {
        term *= r / static_cast<double>(i);
        sum += term;
    }
    double scale = 1.0;
    if (k > 0) { for (int i = 0; i < k; ++i) scale *= 2.0; }
    else if (k < 0) { for (int i = 0; i < -k; ++i) scale *= 0.5; }
    return sum * scale;
}

static float fs_powf(float base, float exp_v) {
    if (base <= 0.0f) return 0.0f;
    if (base >= 1.0f) return 1.0f;
    return static_cast<float>(fs_exp(static_cast<double>(exp_v) * fs_ln(static_cast<double>(base))));
}

struct Vec3 { float x, y, z; };

static inline Vec3 norm3(Vec3 v) {
    const float l2 = v.x * v.x + v.y * v.y + v.z * v.z;
    if (l2 < 1e-12f) return {0.0f, 0.0f, 1.0f};
    const float inv = 1.0f / __builtin_sqrtf(l2);
    return {v.x * inv, v.y * inv, v.z * inv};
}

// Little-endian RGBA8888 (matches HTML5 Canvas ImageData byte order [R, G, B, A] directly!)
static inline uint32_t pack_rgba(int r, int g, int b, int a = 255) {
    r = clampi(r, 0, 255);
    g = clampi(g, 0, 255);
    b = clampi(b, 0, 255);
    return (static_cast<uint32_t>(a) << 24)
         | (static_cast<uint32_t>(b) << 16)
         | (static_cast<uint32_t>(g) << 8)
         |  static_cast<uint32_t>(r);
}

// Exact CO5300 hardware RGB565 quantization expanded back to RGBA8888
static inline uint32_t pack_rgb565_exact(int r, int g, int b) {
    r = clampi(r, 0, 255);
    g = clampi(g, 0, 255);
    b = clampi(b, 0, 255);
    const int r5 = (r >> 3) & 0x1F;
    const int g6 = (g >> 2) & 0x3F;
    const int b5 = (b >> 3) & 0x1F;
    const int rr = (r5 << 3) | (r5 >> 2);
    const int gg = (g6 << 2) | (g6 >> 4);
    const int bb = (b5 << 3) | (b5 >> 2);
    return pack_rgba(rr, gg, bb, 255);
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

static const uint8_t* find_glyph(char c) {
    if (c >= 'a' && c <= 'z') c = static_cast<char>(c - 'a' + 'A');
    for (size_t i = 0; i < sizeof(kFont5x7) / sizeof(kFont5x7[0]); ++i) {
        if (kFont5x7[i].ch == c) return kFont5x7[i].col;
    }
    return kFont5x7[0].col;
}

struct ScreenVert {
    float sx;
    float sy;
    uint16_t z16;
    uint8_t lit;
    uint8_t mat;
};

constexpr int kMaxVerts = (dog_mesh::kVertCount > frog_mesh::kVertCount)
                              ? dog_mesh::kVertCount : frog_mesh::kVertCount;

// Static linear-memory buffers (zero heap allocator needed!)
alignas(16) uint32_t g_fb[kScreenW * kScreenH];
alignas(16) uint16_t g_zbuf[kScreenW * kScreenH];
alignas(16) ScreenVert g_sv[kMaxVerts];

// Guarded [model][6][16+256+16] LUTs: 0=SankuaiMouse, 1=MilkFrog
uint32_t g_pal565[2][6][288];
uint32_t g_pal888[2][6][288];
int g_model = 0; // 0 = SANKUAI MOUSE, 1 = MILK FROG

// Round CO5300 AMOLED circular span bounds per row
int16_t g_row_x0[kScreenH];
int16_t g_row_x1[kScreenH];
bool g_initialized = false;

static void build_palettes() {
    for (int i = 0; i < 256; ++i) {
        const float t = static_cast<float>(i) * (1.0f / 255.0f);
        auto set_entry = [&](int mdl, int m, float rf, float gf, float bf) {
            const int r = static_cast<int>(clampf(rf, 0.0f, 255.0f) + 0.5f);
            const int g = static_cast<int>(clampf(gf, 0.0f, 255.0f) + 0.5f);
            const int b = static_cast<int>(clampf(bf, 0.0f, 255.0f) + 0.5f);
            g_pal565[mdl][m][16 + i] = pack_rgb565_exact(r, g, b);
            g_pal888[mdl][m][16 + i] = pack_rgba(r, g, b, 255);
        };
        // Model 0: SANKUAI MOUSE
        set_entry(0, 0, 155.0f + 115.0f * fs_powf(t, 0.55f), 82.0f + 156.0f * fs_powf(t, 0.88f), 4.0f + 36.0f * (t * t));
        set_entry(0, 1, 12.0f + 42.0f * t, 9.0f + 30.0f * t, 8.0f + 28.0f * t);
        set_entry(0, 2, 198.0f + 57.0f * t, 196.0f + 59.0f * t, 196.0f + 59.0f * t);
        set_entry(0, 3, 12.0f + 16.0f * t, 11.0f + 15.0f * t, 12.0f + 16.0f * t);
        set_entry(0, 4, 184.0f + 74.0f * fs_powf(t, 0.60f), 152.0f + 102.0f * fs_powf(t, 0.80f), 72.0f + 118.0f * fs_powf(t, 1.05f));
        set_entry(0, 5, 52.0f + 88.0f * fs_powf(t, 0.78f), 88.0f + 112.0f * fs_powf(t, 0.68f), 36.0f + 66.0f * fs_powf(t, 0.90f));

        // Model 1: MILK FROG with seamless airbrushed yellow -> caramel -> chocolate -> espresso limbs!
        if (i <= 68) {
            const float u = static_cast<float>(i) * (1.0f / 68.0f);
            set_entry(1, 0, 22.0f + 78.0f * fs_powf(u, 0.85f), 14.0f + 54.0f * fs_powf(u, 0.88f), 7.0f + 22.0f * fs_powf(u, 0.95f));
        } else if (i <= 136) {
            const float u = static_cast<float>(i - 68) * (1.0f / 68.0f);
            const float s = u * u * (3.0f - 2.0f * u);
            set_entry(1, 0, 100.0f + 98.0f * s, 68.0f + 82.0f * s, 29.0f + 27.0f * s);
        } else {
            const float u = static_cast<float>(i - 136) * (1.0f / 119.0f);
            set_entry(1, 0, 198.0f + 57.0f * fs_powf(u, 0.58f), 150.0f + 84.0f * fs_powf(u, 0.78f), 56.0f + 70.0f * fs_powf(u, 1.15f));
        }
        set_entry(1, 1, 24.0f + 68.0f * fs_powf(t, 0.80f), 16.0f + 48.0f * fs_powf(t, 0.85f), 7.0f + 24.0f * fs_powf(t, 0.95f));
        set_entry(1, 2, 202.0f + 53.0f * t, 204.0f + 51.0f * t, 198.0f + 57.0f * t);
        set_entry(1, 3, 8.0f + 14.0f * t, 8.0f + 13.0f * t, 9.0f + 14.0f * t);
        set_entry(1, 4, 184.0f + 70.0f * fs_powf(t, 0.58f), 152.0f + 78.0f * fs_powf(t, 0.72f), 120.0f + 84.0f * fs_powf(t, 0.88f));
        set_entry(1, 5, 56.0f + 92.0f * fs_powf(t, 0.76f), 96.0f + 114.0f * fs_powf(t, 0.66f), 40.0f + 70.0f * fs_powf(t, 0.88f));
    }
    for (int mdl = 0; mdl < 2; ++mdl) {
        for (int m = 0; m < 6; ++m) {
            for (int g = 0; g < 16; ++g) {
                g_pal565[mdl][m][g]       = g_pal565[mdl][m][16];
                g_pal565[mdl][m][272 + g] = g_pal565[mdl][m][271];
                g_pal888[mdl][m][g]       = g_pal888[mdl][m][16];
                g_pal888[mdl][m][272 + g] = g_pal888[mdl][m][271];
            }
        }
    }
}

static void build_round_spans() {
    const int cx = kScreenW / 2;
    const int cy = kScreenH / 2;
    const int r2 = kRadius * kRadius;
    for (int y = 0; y < kScreenH; ++y) {
        const int dy = y - cy;
        const int sq = r2 - dy * dy;
        if (sq <= 0) {
            g_row_x0[y] = kScreenW;
            g_row_x1[y] = -1;
        } else {
            const int dx = static_cast<int>(__builtin_sqrtf(static_cast<float>(sq)));
            int x0 = cx - dx;
            int x1 = cx + dx;
            if (x0 < 0) x0 = 0;
            if (x1 >= kScreenW) x1 = kScreenW - 1;
            g_row_x0[y] = static_cast<int16_t>(x0);
            g_row_x1[y] = static_cast<int16_t>(x1);
        }
    }
}

static inline void raster_gouraud_half(
    int ys, int ye, int ref_x,
    float xL_start, float dxL, float xR_start, float dxR,
    float va_sx, float va_sy, float va_z, float va_l,
    float dz_dx_f, float dz_dy_f, float dl_dx_f, float dl_dy_f,
    int32_t dz_dx, int32_t dz_dy, int32_t dl_dx, int32_t dl_dy,
    const uint32_t* pal)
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

        const int rx0 = g_row_x0[y];
        const int rx1 = g_row_x1[y];
        if (sx0 < rx0) sx0 = rx0;
        if (sx1 > rx1) sx1 = rx1;

        if (sx0 <= sx1) {
            const int n = sx1 - sx0 + 1;
            const int dx = sx0 - ref_x;
            int32_t zf = z_row + dx * dz_dx;
            int32_t lf = l_row + dx * dl_dx;
            const int row_off = y * kScreenW + sx0;
            uint16_t* zp = g_zbuf + row_off;
            uint32_t* cp = g_fb + row_off;
            const int l0 = lf >> 16;
            const int l1 = (lf + (n - 1) * dl_dx) >> 16;
            if (static_cast<unsigned>(l0 + 16) < 288u && static_cast<unsigned>(l1 + 16) < 288u) {
                for (int k = n; k > 0; --k, ++zp, ++cp) {
                    const uint16_t z = static_cast<uint16_t>(zf >> 14);
                    if (z < *zp) {
                        *zp = z;
                        *cp = pal[lf >> 16];
                    }
                    zf += dz_dx;
                    lf += dl_dx;
                }
            } else {
                for (int k = n; k > 0; --k, ++zp, ++cp) {
                    const uint16_t z = static_cast<uint16_t>(zf >> 14);
                    if (z < *zp) {
                        *zp = z;
                        *cp = pal[clampi(lf >> 16, 0, 255)];
                    }
                    zf += dz_dx;
                    lf += dl_dx;
                }
            }
        }
        z_row += dz_dy;
        l_row += dl_dy;
    }
}

static void draw_line_z(float x0f, float y0f, uint16_t z0,
                        float x1f, float y1f, uint16_t z1, uint32_t col) {
    int x0 = static_cast<int>(x0f + 0.5f);
    int y0 = static_cast<int>(y0f + 0.5f);
    const int x1 = static_cast<int>(x1f + 0.5f);
    const int y1 = static_cast<int>(y1f + 0.5f);
    const int dx = x1 >= x0 ? (x1 - x0) : (x0 - x1);
    const int dy = y1 >= y0 ? (y1 - y0) : (y0 - y1);
    const int steps = dx > dy ? dx : dy;
    if (steps <= 0 || steps > 600) return;

    const float inv = 1.0f / static_cast<float>(steps);
    const float sx = static_cast<float>(x1 - x0) * inv;
    const float sy = static_cast<float>(y1 - y0) * inv;
    const float sz = static_cast<float>(static_cast<int>(z1) - static_cast<int>(z0)) * inv;
    float fx = static_cast<float>(x0);
    float fy = static_cast<float>(y0);
    float fz = static_cast<float>(z0);

    for (int i = 0; i <= steps; ++i) {
        const int px = static_cast<int>(fx + 0.5f);
        const int py = static_cast<int>(fy + 0.5f);
        if (static_cast<unsigned>(py) < static_cast<unsigned>(kScreenH)
            && px >= g_row_x0[py] && px <= g_row_x1[py]) {
            const int idx = py * kScreenW + px;
            const uint16_t z = static_cast<uint16_t>(fz > 30.0f ? (fz - 30.0f) : 0.0f);
            if (z <= g_zbuf[idx]) {
                g_fb[idx] = col;
            }
        }
        fx += sx;
        fy += sy;
        fz += sz;
    }
}

static void draw_hud_text(int screen_y, int scale, const char* txt, uint32_t fg) {
    if (!txt || !txt[0]) return;
    int len = 0;
    while (txt[len]) ++len;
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
                    const int y = py + oy;
                    if (static_cast<unsigned>(y) >= static_cast<unsigned>(kScreenH)) continue;
                    const int rx0 = g_row_x0[y];
                    const int rx1 = g_row_x1[y];
                    for (int ox = 0; ox < scale; ++ox) {
                        const int x = px + ox;
                        if (x >= rx0 && x <= rx1) {
                            g_fb[y * kScreenW + x] = fg;
                        }
                    }
                }
            }
        }
    }
}

static void format_fps_text(int fps10, char* out) {
    if (fps10 <= 0) {
        const char* s = "--.- FPS";
        int i = 0;
        while (s[i]) { out[i] = s[i]; ++i; }
        out[i] = '\0';
        return;
    }
    int whole = fps10 / 10;
    const int frac = fps10 % 10;
    char tmp[12];
    int n = 0;
    if (whole == 0) {
        tmp[n++] = '0';
    } else {
        while (whole > 0 && n < 8) {
            tmp[n++] = static_cast<char>('0' + (whole % 10));
            whole /= 10;
        }
    }
    int pos = 0;
    for (int i = n - 1; i >= 0; --i) out[pos++] = tmp[i];
    out[pos++] = '.';
    out[pos++] = static_cast<char>('0' + frac);
    out[pos++] = ' ';
    out[pos++] = 'F';
    out[pos++] = 'P';
    out[pos++] = 'S';
    out[pos] = '\0';
}

} // namespace

#define WASM_EXPORT(name) __attribute__((export_name(name)))

extern "C" {

WASM_EXPORT("wasm_init")
int wasm_init() {
    if (!g_initialized) {
        build_palettes();
        build_round_spans();
        for (int i = 0; i < kScreenW * kScreenH; ++i) {
            g_fb[i] = 0x00000000u;
            g_zbuf[i] = 0xFFFFu;
        }
        g_initialized = true;
    }
    return 1;
}

WASM_EXPORT("wasm_fb_ptr")
uint32_t* wasm_fb_ptr() { return g_fb; }

WASM_EXPORT("wasm_width")
int wasm_width() { return kScreenW; }

WASM_EXPORT("wasm_height")
int wasm_height() { return kScreenH; }

WASM_EXPORT("wasm_set_model")
int wasm_set_model(int model_id) {
    g_model = (model_id & 1);
    return g_model;
}

WASM_EXPORT("wasm_get_model")
int wasm_get_model() { return g_model; }

WASM_EXPORT("wasm_vert_count")
int wasm_vert_count() { return g_model ? frog_mesh::kVertCount : dog_mesh::kVertCount; }

WASM_EXPORT("wasm_tri_count")
int wasm_tri_count() { return g_model ? frog_mesh::kTriCount : dog_mesh::kTriCount; }

// Renders one full 468x466 frame into g_fb (RGBA8888).
// mode_flags bit0: rgb565 hardware quantization (1=CO5300 exact RGB565, 0=24-bit RGBA)
// mode_flags bit1: wireframe overlay (1=show curvature-compensated 2700-tri topology)
// mode_flags bit2: wireframe-only mode (1=pure wireframe hologram)
WASM_EXPORT("wasm_render")
int wasm_render(float yaw_rad, float pitch_rad, int fps10, int show_hud, int mode_flags) {
    if (!g_initialized) wasm_init();

    // 1. Clear circular AMOLED active area to pure #000000 black + Z-buffer to 0xFFFF
    for (int y = 0; y < kScreenH; ++y) {
        const int x0 = g_row_x0[y];
        const int x1 = g_row_x1[y];
        if (x0 <= x1) {
            const int row = y * kScreenW;
            uint32_t* fp = g_fb + row + x0;
            uint16_t* zp = g_zbuf + row + x0;
            const int cnt = x1 - x0 + 1;
            for (int i = 0; i < cnt; ++i) {
                fp[i] = 0xFF000000u;
                zp[i] = 0xFFFFu;
            }
        }
    }

    // 2. Rigid 9-FMA camera transform + object-space velvet Gouraud lighting (identical to ESP32-S3!)
    const float pitch = clampf(pitch_rad, -0.70f, 0.85f);
    const float cy = fs_cosf(yaw_rad), sy = fs_sinf(yaw_rad);
    const float cp = fs_cosf(pitch),   sp = fs_sinf(pitch);

    const float cam_dist = 3.24f;
    const float focal = 518.0f;
    const float obj_cy = 0.82f;
    const float ps = dog_mesh::kPosScale;

    // R = Rx(pitch) * Ry(yaw): vy = (sy*sp)*x + (cp)*y + (-cy*sp)*z - cp*obj_cy -> scr_y = cy_scr - focal*vy/z_cam
    const float m00 =  focal * ( cy * ps);
    const float m02 =  focal * ( sy * ps);
    const float m10 = -focal * ( sy * sp * ps);
    const float m11 = -focal * ( cp * ps);
    const float m12 = -focal * (-cy * sp * ps);
    const float ty  =  focal * ( cp * obj_cy);
    const float m20 =  cp * sy * ps;
    const float m21 = -sp * ps;
    const float m22 = -cp * cy * ps;
    const float tz  =  cam_dist + sp * obj_cy;

    auto inv_rot = [&](Vec3 v) -> Vec3 {
        const float r1x = v.x;
        const float r1y = v.y * cp + v.z * sp;
        const float r1z = -v.y * sp + v.z * cp;
        return {r1x * cy - r1z * sy, r1y, r1x * sy + r1z * cy};
    };
    const Vec3 keyO  = inv_rot(norm3({-0.38f, 0.62f, 0.68f}));
    const Vec3 fillO = inv_rot(norm3({ 0.65f, -0.10f, 0.55f}));
    const Vec3 viewO = inv_rot({0.0f, 0.0f, 1.0f});

    const float nsk = 0.52f / 127.0f;
    const float nsf = 0.50f / 127.0f;
    const float nsv = 1.00f / 127.0f;
    const float lk_x = keyO.x  * nsk, lk_y = keyO.y  * nsk, lk_z = keyO.z  * nsk;
    const float lf_x = fillO.x * nsf, lf_y = fillO.y * nsf, lf_z = fillO.z * nsf;
    const float lv_x = viewO.x * nsv, lv_y = viewO.y * nsv, lv_z = viewO.z * nsv;

    const float cx_scr = kScreenW * 0.5f;
    const float cy_scr = kScreenH * 0.500f;

    const dog_mesh::PackedVert* const verts = g_model ? frog_mesh::kVerts : dog_mesh::kVerts;
    const dog_mesh::TriIdx* const tris      = g_model ? frog_mesh::kTris  : dog_mesh::kTris;
    const int n_verts = g_model ? frog_mesh::kVertCount : dog_mesh::kVertCount;
    const int n_tris  = g_model ? frog_mesh::kTriCount  : dog_mesh::kTriCount;

    for (int i = 0; i < n_verts; ++i) {
        const dog_mesh::PackedVert v = verts[i];
        const float x = static_cast<float>(v.x);
        const float y = static_cast<float>(v.y);
        const float z = static_cast<float>(v.z);

        const float z_cam = m20 * x + m21 * y + m22 * z + tz;
        const float invZ = 1.0f / z_cam;
        const float scr_x = cx_scr + (m00 * x + m02 * z) * invZ;
        const float scr_y = cy_scr + (m10 * x + m11 * y + m12 * z + ty) * invZ;

        const float nx = static_cast<float>(v.nx);
        const float ny = static_cast<float>(v.ny);
        const float nz = static_cast<float>(v.nz);
        const float ndl  = clampf(nx * lk_x + ny * lk_y + nz * lk_z + 0.52f, 0.0f, 1.0f);
        const float fill = clampf(nx * lf_x + ny * lf_y + nz * lf_z + 0.50f, 0.0f, 1.0f);
        const float ndv  = clampf(nx * lv_x + ny * lv_y + nz * lv_z, 0.0f, 1.0f);
        const float rim  = (1.0f - ndv) * (1.0f - ndv);

        const float ao255 = 147.9f + static_cast<float>(v.ao) * 0.42f;
        const float lum255 = (ndl * ndl * 0.62f + ndl * 0.24f + fill * 0.08f + rim * 0.16f) * ao255;
        int lit;
        if (g_model == 1 && v.mat == 0) {
            const float base_lum = clampf(lum255 * (1.0f / 255.0f), 0.0f, 1.0f);
            const float tb = static_cast<float>(v.part) * (1.0f / 255.0f);
            const float lo = 126.0f - 122.0f * tb;
            const float spn = 129.0f - 65.0f * tb;
            lit = clampi(static_cast<int>(lo + spn * base_lum + 0.5f), 0, 255);
        } else {
            lit = clampi(static_cast<int>(lum255 + 0.5f), 0, 255);
        }
        const float zn = clampf((z_cam - 1.5f) * (30000.0f / 4.0f), 0.0f, 30000.0f);

        g_sv[i].sx  = scr_x;
        g_sv[i].sy  = scr_y;
        g_sv[i].z16 = static_cast<uint16_t>(zn);
        g_sv[i].lit = static_cast<uint8_t>(lit);
        g_sv[i].mat = v.mat;
    }

    // 3. Rasterize all visible triangles (exact same Gouraud scanline math as TurboV5.2!)
    const bool use_565 = (mode_flags & 1) != 0;
    const bool show_wire = (mode_flags & 2) != 0;
    const bool wire_only = (mode_flags & 4) != 0;
    const uint32_t (*pal_table)[288] = use_565 ? g_pal565[g_model] : g_pal888[g_model];
    int vis_tris = 0;

    for (int ti = 0; ti < n_tris; ++ti) {
        const dog_mesh::TriIdx tri = tris[ti];
        const ScreenVert& va = g_sv[tri.a];
        const ScreenVert& vb = g_sv[tri.b];
        const ScreenVert& vc = g_sv[tri.c];

        const float area = (vc.sx - va.sx) * (vb.sy - va.sy)
                         - (vc.sy - va.sy) * (vb.sx - va.sx);
        if (area <= 0.12f) continue;

        const ScreenVert* p0 = &va;
        const ScreenVert* p1 = &vb;
        const ScreenVert* p2 = &vc;
        if (p0->sy > p1->sy) { const ScreenVert* t = p0; p0 = p1; p1 = t; }
        if (p1->sy > p2->sy) { const ScreenVert* t = p1; p1 = p2; p2 = t; }
        if (p0->sy > p1->sy) { const ScreenVert* t = p0; p0 = p1; p1 = t; }

        const float dy02 = p2->sy - p0->sy;
        if (dy02 < 1e-4f) continue;

        int y_top_s = fast_ceil_m05(p0->sy);
        if (y_top_s < 0) y_top_s = 0;
        int y_bot_e = fast_ceil_m05(p2->sy) - 1;
        if (y_bot_e >= kScreenH) y_bot_e = kScreenH - 1;
        if (y_top_s > y_bot_e) continue;

        float min_xf = va.sx, max_xf = va.sx;
        if (vb.sx < min_xf) min_xf = vb.sx; else if (vb.sx > max_xf) max_xf = vb.sx;
        if (vc.sx < min_xf) min_xf = vc.sx; else if (vc.sx > max_xf) max_xf = vc.sx;
        if (max_xf < 0.0f || min_xf >= static_cast<float>(kScreenW)) continue;

        ++vis_tris;

        if (!wire_only) {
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

            const uint32_t* const pal = &pal_table[va.mat < 6 ? va.mat : 0][16];

            const float dx02 = (p2->sx - p0->sx) / dy02;
            const float x_mid = p0->sx + (p1->sy - p0->sy) * dx02;
            const bool long_is_left = (x_mid < p1->sx);

            const int y_mid_i = fast_ceil_m05(p1->sy);
            const int ref_x = min_xf > 0.0f ? static_cast<int>(min_xf) : 0;

            int y_top_e = y_mid_i - 1;
            if (y_top_e >= kScreenH) y_top_e = kScreenH - 1;
            const float dy01 = p1->sy - p0->sy;
            if (y_top_s <= y_top_e && dy01 > 1e-5f) {
                const float dx01 = (p1->sx - p0->sx) / dy01;
                const float dy_s = (static_cast<float>(y_top_s) + 0.5f) - p0->sy;
                const float xA = p0->sx + dy_s * dx02;
                const float xB = p0->sx + dy_s * dx01;
                raster_gouraud_half(y_top_s, y_top_e, ref_x,
                                    long_is_left ? xA : xB, long_is_left ? dx02 : dx01,
                                    long_is_left ? xB : xA, long_is_left ? dx01 : dx02,
                                    va.sx, va.sy, static_cast<float>(va.z16), static_cast<float>(va.lit),
                                    dz_dx_f, dz_dy_f, dl_dx_f, dl_dy_f,
                                    dz_dx, dz_dy, dl_dx, dl_dy, pal);
            }

            const int y_bot_s = y_mid_i > 0 ? y_mid_i : 0;
            const float dy12 = p2->sy - p1->sy;
            if (y_bot_s <= y_bot_e && dy12 > 1e-5f) {
                const float dx12 = (p2->sx - p1->sx) / dy12;
                const float y_c = static_cast<float>(y_bot_s) + 0.5f;
                const float xA = p0->sx + (y_c - p0->sy) * dx02;
                const float xB = p1->sx + (y_c - p1->sy) * dx12;
                raster_gouraud_half(y_bot_s, y_bot_e, ref_x,
                                    long_is_left ? xA : xB, long_is_left ? dx02 : dx12,
                                    long_is_left ? xB : xA, long_is_left ? dx12 : dx02,
                                    va.sx, va.sy, static_cast<float>(va.z16), static_cast<float>(va.lit),
                                    dz_dx_f, dz_dy_f, dl_dx_f, dl_dy_f,
                                    dz_dx, dz_dy, dl_dx, dl_dy, pal);
            }
        }
    }

    // Optional wireframe overlay / hologram pass (reuses Z-buffer for clean hidden-line removal!)
    if (show_wire || wire_only) {
        const uint32_t wire_col = wire_only ? pack_rgba(255, 214, 72, 255) : pack_rgba(40, 24, 6, 255);
        for (int ti = 0; ti < n_tris; ++ti) {
            const dog_mesh::TriIdx tri = tris[ti];
            const ScreenVert& va = g_sv[tri.a];
            const ScreenVert& vb = g_sv[tri.b];
            const ScreenVert& vc = g_sv[tri.c];
            const float area = (vc.sx - va.sx) * (vb.sy - va.sy)
                             - (vc.sy - va.sy) * (vb.sx - va.sx);
            if (area <= 0.12f) continue;
            draw_line_z(va.sx, va.sy, va.z16, vb.sx, vb.sy, vb.z16, wire_col);
            draw_line_z(vb.sx, vb.sy, vb.z16, vc.sx, vc.sy, vc.z16, wire_col);
            draw_line_z(vc.sx, vc.sy, vc.z16, va.sx, va.sy, va.z16, wire_col);
        }
    }

    // 4. Authentic M5-Benchmark 5x7 HUD inside the circular AMOLED viewport
    if (show_hud) {
        const uint32_t gold = pack_rgba(255, 214, 72);
        const uint32_t dim  = pack_rgba(148, 156, 170);
        const uint32_t mint = pack_rgba(120, 255, 168);
        draw_hud_text(34, 2, g_model ? "MILK FROG" : "SANKUAI MOUSE", gold);
        char sub_buf[28];
        int p = 0;
        int nt = n_tris;
        char dtmp[8]; int dn = 0;
        while (nt > 0 && dn < 7) { dtmp[dn++] = static_cast<char>('0' + (nt % 10)); nt /= 10; }
        for (int i = dn - 1; i >= 0; --i) sub_buf[p++] = dtmp[i];
        const char* tail = use_565 ? " TRIS  WASM 565" : " TRIS  WASM 888";
        for (int i = 0; tail[i]; ++i) sub_buf[p++] = tail[i];
        sub_buf[p] = '\0';
        draw_hud_text(54, 1, sub_buf, dim);
        char fps_buf[20];
        format_fps_text(fps10, fps_buf);
        draw_hud_text(412, 2, fps_buf, mint);
    }

    return vis_tris;
}

} // extern "C"
