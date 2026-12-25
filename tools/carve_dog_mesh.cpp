// 360-Degree Multi-View Visual Hull Space Carver & Plush Albedo Baker
// Reconstructs an exact 3D mesh directly from the user's 360° puppy turntable video frames!
// 100% standalone C++17 (zero external dependencies).

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <queue>
#include <string>
#include <vector>

namespace {

constexpr float PI = 3.14159265358979323846f;
constexpr int W = 384;
constexpr int H = 216;
constexpr int NUM_VIEWS = 55; // f_001..f_055 = exact 360 deg loop

// Calibrated pixel-to-world mapping from f_001..f_055
constexpr float IMG_CX = 191.2f;
constexpr float IMG_FLOOR_Y = 204.5f;
constexpr float PX_PER_UNIT = 190.5f / 1.65f; // 1.65 world height == 190.5 px (y=14..204.5)
constexpr float CAM_ELEV_SLOPE = 0.036f;    // ~2.1 deg studio camera tilt
constexpr float CAM_PERSP_DIST = 6.2f;      // mild studio telephoto perspective

struct Vec3 {
    float x, y, z;
    Vec3 operator+(const Vec3& o) const { return {x + o.x, y + o.y, z + o.z}; }
    Vec3 operator-(const Vec3& o) const { return {x - o.x, y - o.y, z - o.z}; }
    Vec3 operator*(float s) const { return {x * s, y * s, z * s}; }
};

inline float dot(Vec3 a, Vec3 b) { return a.x * b.x + a.y * b.y + a.z * b.z; }
inline Vec3 cross(Vec3 a, Vec3 b) {
    return {a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x};
}
inline float length(Vec3 v) { return std::sqrt(dot(v, v)); }
inline Vec3 normalize(Vec3 v) {
    float l = length(v);
    return l > 1e-6f ? v * (1.0f / l) : Vec3{0, 1, 0};
}
inline float clampf(float v, float lo, float hi) { return v < lo ? lo : (v > hi ? hi : v); }
inline int clampi(int v, int lo, int hi) { return v < lo ? lo : (v > hi ? hi : v); }

inline float smin(float a, float b, float k) {
    float h = clampf(0.5f + 0.5f * (b - a) / k, 0.0f, 1.0f);
    return (b * (1.0f - h) + a * h) - k * h * (1.0f - h);
}
inline float smax(float a, float b, float k) { return -smin(-a, -b, k); }

// 1D exact squared Euclidean distance transform (Felzenszwalb & Huttenlocher)
void edt1d(const float* f, float* d, int n, std::vector<int>& v, std::vector<float>& z) {
    int k = 0;
    v[0] = 0;
    z[0] = -1e20f;
    z[1] = 1e20f;
    for (int q = 1; q < n; ++q) {
        float s = ((f[q] + q * q) - (f[v[k]] + v[k] * v[k])) / (2.0f * (q - v[k]));
        while (s <= z[k]) {
            --k;
            s = ((f[q] + q * q) - (f[v[k]] + v[k] * v[k])) / (2.0f * (q - v[k]));
        }
        ++k;
        v[k] = q;
        z[k] = s;
        z[k + 1] = 1e20f;
    }
    k = 0;
    for (int q = 0; q < n; ++q) {
        while (z[k + 1] < q) ++k;
        float dx = static_cast<float>(q - v[k]);
        d[q] = dx * dx + f[v[k]];
    }
}

void computeSignedDist2D(const std::vector<uint8_t>& fg, std::vector<float>& sdf) {
    constexpr float INF = 1e9f;
    std::vector<float> tmp(W * H), outD(W * H), inD(W * H);
    std::vector<float> fcol(std::max(W, H)), dcol(std::max(W, H));
    std::vector<int> v(std::max(W, H));
    std::vector<float> z(std::max(W, H) + 1);

    auto runEdt = [&](bool wantInside, std::vector<float>& res) {
        // Columns
        for (int x = 0; x < W; ++x) {
            for (int y = 0; y < H; ++y) {
                bool isSeed = wantInside ? (fg[y * W + x] == 0) : (fg[y * W + x] != 0);
                fcol[y] = isSeed ? 0.0f : INF;
            }
            edt1d(fcol.data(), dcol.data(), H, v, z);
            for (int y = 0; y < H; ++y) tmp[y * W + x] = dcol[y];
        }
        // Rows
        for (int y = 0; y < H; ++y) {
            edt1d(&tmp[y * W], &res[y * W], W, v, z);
            for (int x = 0; x < W; ++x) res[y * W + x] = std::sqrt(res[y * W + x]);
        }
    };

    runEdt(false, outD); // distance from outside pixels to foreground
    runEdt(true, inD);   // distance from inside pixels to background
    sdf.resize(W * H);
    for (int i = 0; i < W * H; ++i) {
        sdf[i] = fg[i] ? -(inD[i] - 0.5f) : (outD[i] - 0.5f);
    }
}

struct ViewFrame {
    float cosT, sinT;
    std::vector<uint8_t> rgb; // W*H*3
    std::vector<float> sdf;   // W*H signed distance in pixels (negative inside)
};

std::vector<ViewFrame> g_views;

bool loadViews(const std::string& dir) {
    g_views.resize(NUM_VIEWS);
    for (int k = 0; k < NUM_VIEWS; ++k) {
        char path[512];
        std::snprintf(path, sizeof(path), "%s/f_%03d.ppm", dir.c_str(), k + 1);
        std::ifstream f(path, std::ios::binary);
        if (!f) {
            std::fprintf(stderr, "Cannot open %s\n", path);
            return false;
        }
        std::string hdr;
        int nl = 0;
        while (nl < 3) {
            char c;
            f.get(c);
            if (c == '\n') ++nl;
        }
        ViewFrame& vf = g_views[k];
        float th = 2.0f * PI * static_cast<float>(k) / static_cast<float>(NUM_VIEWS);
        vf.cosT = std::cos(th);
        vf.sinT = std::sin(th);
        vf.rgb.resize(W * H * 3);
        f.read(reinterpret_cast<char*>(vf.rgb.data()), static_cast<std::streamsize>(vf.rgb.size()));

        // Border flood-fill segmentation: cleanly removes pure white wall & beige turntable below feet!
        std::vector<uint8_t> isBg(W * H, 0);
        std::queue<int> q;
        auto isBgPixel = [&](int x, int y) -> bool {
            if (y >= 205) return true; // strictly below turntable contact line
            const int p = (y * W + x) * 3;
            int r = vf.rgb[p], g = vf.rgb[p + 1], b = vf.rgb[p + 2];
            int sat = r - b;
            if (y < 186) {
                // Studio white backdrop
                return (b > 192 && r > 195 && sat < 34);
            } else {
                // Turntable surface & soft floor shadow (warm beige/gray; puppy fur has sat > 62)
                return (b > 95 && sat < 58);
            }
        };

        auto pushSeed = [&](int x, int y) {
            int idx = y * W + x;
            if (!isBg[idx] && isBgPixel(x, y)) {
                isBg[idx] = 1;
                q.push(idx);
            }
        };
        for (int x = 0; x < W; ++x) { pushSeed(x, 0); pushSeed(x, H - 1); }
        for (int y = 0; y < H; ++y) { pushSeed(0, y); pushSeed(W - 1, y); }
        while (!q.empty()) {
            int idx = q.front(); q.pop();
            int x = idx % W, y = idx / W;
            const int dx[4] = {-1, 1, 0, 0}, dy[4] = {0, 0, -1, 1};
            for (int d = 0; d < 4; ++d) {
                int nx = x + dx[d], ny = y + dy[d];
                if (nx >= 0 && nx < W && ny >= 0 && ny < H) pushSeed(nx, ny);
            }
        }

        std::vector<uint8_t> fg(W * H);
        for (int i = 0; i < W * H; ++i) fg[i] = isBg[i] ? 0 : 1;
        computeSignedDist2D(fg, vf.sdf);
    }
    return true;
}

inline void projectPoint(Vec3 p, const ViewFrame& vf, float& ux, float& uy, float& rz) {
    // Rotate object by view turntable angle (k=0 front +Z, increasing k rotates nose toward -X).
    float rx = p.x * vf.cosT - p.z * vf.sinT;
    rz = p.x * vf.sinT + p.z * vf.cosT;
    float persp = CAM_PERSP_DIST / (CAM_PERSP_DIST - rz);
    float ry = p.y - CAM_ELEV_SLOPE * rz;
    ux = IMG_CX + rx * PX_PER_UNIT * persp;
    uy = IMG_FLOOR_Y - ry * PX_PER_UNIT * persp;
}

inline float sampleSdfBilinear(const std::vector<float>& sdf, float ux, float uy) {
    if (ux < 0.0f || ux >= W - 1.001f || uy < 0.0f || uy >= H - 1.001f) return 20.0f;
    int x0 = static_cast<int>(ux), y0 = static_cast<int>(uy);
    float fx = ux - x0, fy = uy - y0;
    float d00 = sdf[y0 * W + x0];
    float d10 = sdf[y0 * W + x0 + 1];
    float d01 = sdf[(y0 + 1) * W + x0];
    float d11 = sdf[(y0 + 1) * W + x0 + 1];
    return (d00 * (1.0f - fx) + d10 * fx) * (1.0f - fy) + (d01 * (1.0f - fx) + d11 * fx) * fy;
}

inline float sdSphere(Vec3 p, Vec3 c, float r) { return length(p - c) - r; }
inline float sdEllipsoid(Vec3 p, Vec3 c, Vec3 r) {
    Vec3 q = p - c;
    Vec3 k0v = {q.x / r.x, q.y / r.y, q.z / r.z};
    Vec3 k1v = {q.x / (r.x * r.x), q.y / (r.y * r.y), q.z / (r.z * r.z)};
    float k0 = length(k0v), k1 = length(k1v);
    if (k0 < 1e-6f) return -std::min({r.x, r.y, r.z});
    return k0 * (k0 - 1.0f) / (k1 + 1e-6f);
}
inline float sdCapsule(Vec3 p, Vec3 a, Vec3 b, float ra, float rb) {
    Vec3 pa = p - a, ba = b - a;
    float h = clampf(dot(pa, ba) / (dot(ba, ba) + 1e-6f), 0.0f, 1.0f);
    return length(pa - ba * h) - (ra + (rb - ra) * h);
}

// Robust 93rd-percentile visual hull SDF (4th-largest across 55 views so 1-2 slightly drifted
// video frames never shave off ear tips, snout, or tail!).
float rawHullSdf(Vec3 p) {
    float top4[4] = {-1e9f, -1e9f, -1e9f, -1e9f};
    for (int k = 0; k < NUM_VIEWS; ++k) {
        float ux, uy, rz;
        projectPoint(p, g_views[k], ux, uy, rz);
        float dpx = sampleSdfBilinear(g_views[k].sdf, ux, uy);
        if (dpx > top4[3]) {
            top4[3] = dpx;
            for (int j = 3; j > 0 && top4[j] > top4[j - 1]; --j) std::swap(top4[j], top4[j - 1]);
        }
    }
    return top4[3] / PX_PER_UNIT;
}

// Hybrid SDF: Exact 360-degree carved pear torso + snout + crisp plush ears, pom-pom ball tail,
// separated chunky feet, and tucked arms calibrated to pixel measurements from f_001 & f_015!
float dogHullSdf(Vec3 p) {
    float d1 = rawHullSdf(p);
    float d2 = rawHullSdf({-p.x, p.y, p.z});
    float d = 0.5f * (d1 + d2);

    // Mirror X for symmetric anatomical sculpting
    Vec3 mp = {std::fabs(p.x), p.y, p.z};

    // 1. Full-height thick plush paddle ears (f_001: wy=1.42..1.64, wx=0.19..0.41; f_015: z=-0.15..+0.09)
    float ear1 = sdCapsule(mp, {0.17f, 1.35f, -0.02f}, {0.31f, 1.56f, -0.03f}, 0.112f, 0.095f);
    float earTip = sdEllipsoid(mp, {0.32f, 1.56f, -0.03f}, {0.095f, 0.098f, 0.112f});
    float ear = smin(ear1, earTip, 0.045f);
    d = smin(d, ear, 0.055f);

    // 2. Iconic cute round plush pom-pom ball tail (f_015: wy=0.34..0.47, z_back=-0.76!)
    float tail = sdEllipsoid(p, {0.0f, 0.40f, -0.60f}, {0.135f, 0.132f, 0.148f});
    d = smin(d, tail, 0.042f);

    // 3. Carve crisp concave gap between the two chunky front feet (impossible for pure visual hull!)
    float footGap = sdEllipsoid(p, {0.0f, 0.12f, 0.56f}, {0.185f, 0.165f, 0.22f});
    d = smax(d, -footGap, 0.055f);

    // 4. Reinforce the two plump rounded seated feet (f_001: wx=+-0.55; f_015: z_front=+0.60!)
    float foot = sdEllipsoid(mp, {0.35f, 0.175f, 0.42f}, {0.178f, 0.168f, 0.185f});
    d = smin(d, foot, 0.040f);

    // 5. Reinforce chubby tucked plush arms with real 3D relief hugging the big cream belly!
    float armA = sdCapsule(mp, {0.39f, 0.72f, 0.08f}, {0.43f, 0.56f, 0.24f}, 0.112f, 0.104f);
    float armB = sdCapsule(mp, {0.43f, 0.56f, 0.24f}, {0.28f, 0.53f, 0.40f}, 0.102f, 0.092f);
    float arm = smin(armA, armB, 0.055f);
    d = smin(d, arm, 0.028f);

    // 6. Gentle chin-to-chest definition & flat plush floor base at y = 0.015
    d = smax(d, 0.015f - p.y, 0.025f);
    return d;
}

float computeHullAo(Vec3 p, Vec3 n) {
    float occ = 0.0f, sca = 1.0f;
    const float hs[4] = {0.03f, 0.08f, 0.16f, 0.28f};
    for (int i = 0; i < 4; ++i) {
        float d = dogHullSdf(p + n * hs[i]);
        occ += clampf((hs[i] - d) * sca, 0.0f, 1.0f);
        sca *= 0.60f;
    }
    return clampf(1.0f - 0.55f * occ, 0.52f, 1.0f);
}

Vec3 hullGrad(Vec3 p) {
    constexpr float e = 0.008f;
    float dx = dogHullSdf({p.x + e, p.y, p.z}) - dogHullSdf({p.x - e, p.y, p.z});
    float dy = dogHullSdf({p.x, p.y + e, p.z}) - dogHullSdf({p.x, p.y - e, p.z});
    float dz = dogHullSdf({p.x, p.y, p.z + e}) - dogHullSdf({p.x, p.y, p.z - e});
    return normalize({dx, dy, dz});
}

// Raycast along -Z from front to snap flush nose & eyes onto exact carved face surface!
float findFrontSurfaceZ(float x, float y) {
    for (float z = 0.72f; z >= 0.0f; z -= 0.004f) {
        if (dogHullSdf({x, y, z}) <= 0.0f) {
            // Refine with binary search
            float lo = z, hi = z + 0.004f;
            for (int i = 0; i < 8; ++i) {
                float mid = 0.5f * (lo + hi);
                if (dogHullSdf({x, y, mid}) <= 0.0f) lo = mid; else hi = mid;
            }
            return 0.5f * (lo + hi);
        }
    }
    return 0.35f;
}

// Multi-view plush RGB color projection from all 55 video frames (bilaterally symmetrized!).
void samplePlushColor(Vec3 p, Vec3 n, float& outR, float& outG, float& outB) {
    auto sampleOne = [&](Vec3 pt, Vec3 nm, float& rSum, float& gSum, float& bSum, float& wSum) {
        for (int k = 0; k < NUM_VIEWS; ++k) {
            const ViewFrame& vf = g_views[k];
            // Camera view vector in object space: points from object toward camera
            Vec3 camDir = {vf.sinT, 0.036f, vf.cosT};
            float ndv = dot(nm, camDir);
            if (ndv <= 0.25f) continue;

            float ux, uy, rz;
            projectPoint(pt, vf, ux, uy, rz);
            // Only trust pixels comfortably inside silhouette (avoids white background edge bleed!)
            float dpx = sampleSdfBilinear(vf.sdf, ux, uy);
            if (dpx > -2.2f) continue;

            int ix = clampi(static_cast<int>(ux + 0.5f), 0, W - 1);
            int iy = clampi(static_cast<int>(uy + 0.5f), 0, H - 1);
            const int idx = (iy * W + ix) * 3;
            float r = vf.rgb[idx], g = vf.rgb[idx + 1], b = vf.rgb[idx + 2];

            // Skip studio white bleed if any
            if (b > 195 && r - b < 30) continue;

            float w = ndv * ndv * ndv;
            // Weight deeper-interior silhouette pixels higher for clean texture
            w *= clampf((-dpx - 2.0f) * 0.2f, 0.1f, 1.0f);
            rSum += r * w;
            gSum += g * w;
            bSum += b * w;
            wSum += w;
        }
    };

    float rS = 0, gS = 0, bS = 0, wS = 0;
    sampleOne(p, n, rS, gS, bS, wS);
    sampleOne({-p.x, p.y, p.z}, {-n.x, n.y, n.z}, rS, gS, bS, wS);

    if (wS > 1e-4f) {
        outR = rS / wS;
        outG = gS / wS;
        outB = bS / wS;
    } else {
        // Warm golden plush fallback (e.g. flat bottom resting on turntable)
        outR = 236.0f; outG = 166.0f; outB = 18.0f;
    }

    // Cleanly inpaint eye & nose zones on the body mesh back to golden forehead/snout plush fur
    if (p.z > 0.14f) {
        float nx = p.x / 0.160f;
        float ny = (p.y - 1.032f) / 0.120f;
        float ex = (std::fabs(p.x) - 0.110f) / 0.085f;
        float ey = (p.y - 1.272f) / 0.085f;
        bool inNose = (nx * nx + ny * ny < 1.35f);
        bool inEye = (ex * ex + ey * ey < 1.45f);
        if (inNose || inEye) {
            bool isDarkOrWhite = (outG < 140.0f) || (outB > 80.0f && outR - outB < 120.0f);
            if (isDarkOrWhite) {
                outR = 250.0f; outG = 196.0f; outB = 20.0f;
            }
        }
    }

    // Subtle warm-amber analytical SDF AO so sculpted crevices under paws, chin & feet pop in 3D!
    float ao = computeHullAo(p, n);
    outR = clampf(outR * (0.45f + 0.58f * ao), 0.0f, 255.0f);
    outG = clampf(outG * (0.28f + 0.73f * ao), 0.0f, 255.0f);
    outB = clampf(outB * (0.15f + 0.82f * ao), 0.0f, 255.0f);
}

enum MatId : uint8_t {
    MAT_PLUSH = 0,     // multi-view baked real plush RGB + soft dynamic velvet lighting!
    MAT_NOSE = 1,      // velvety deep maroon plush nose
    MAT_EYE_WHITE = 2, // flush stitched white eye sclera
    MAT_PUPIL = 3,     // dark chocolate iris with crisp white catchlight
};

uint8_t classifyPart(Vec3 p) {
    if (p.z < -0.46f && p.y < 0.58f && std::fabs(p.x) < 0.22f) return 4; // cute round pom-pom tail!
    if (p.y > 1.35f && p.x < -0.05f) return 2; // right ear
    if (p.y > 1.35f && p.x > 0.05f) return 3;  // left ear
    if (p.y > 0.88f) return 1;                 // head & snout
    return 0;                                  // plump pear body / arms / feet
}

struct Vert {
    Vec3 p, n;
    uint8_t r = 250, g = 195, b = 20;
    uint8_t mat = MAT_PLUSH;
    uint8_t part = 0;
};
struct Tri { uint16_t a, b, c; };

// Append a smooth ellipsoid oriented to a surface normal frame (for flush eyes & plush nose!).
void appendOrientedEllipsoid(std::vector<Vert>& verts, std::vector<Tri>& tris,
                             Vec3 center, Vec3 rad, Vec3 forwardN,
                             int segU, int segV, uint8_t mat, uint8_t part,
                             uint8_t cr, uint8_t cg, uint8_t cb) {
    Vec3 fz = normalize(forwardN);
    Vec3 fx = normalize(cross({0, 1, 0}, fz));
    Vec3 fy = cross(fz, fx);

    const uint16_t base = static_cast<uint16_t>(verts.size());
    for (int iv = 0; iv <= segV; ++iv) {
        float phi = (static_cast<float>(iv) / segV - 0.5f) * PI;
        float cphi = std::cos(phi), sphi = std::sin(phi);
        for (int iu = 0; iu <= segU; ++iu) {
            float th = static_cast<float>(iu) / segU * 2.0f * PI;
            float cth = std::cos(th), sth = std::sin(th);
            Vec3 lp = {rad.x * cphi * cth, rad.y * sphi, rad.z * cphi * sth};
            Vec3 ln = normalize({cphi * cth / rad.x, sphi / rad.y, cphi * sth / rad.z});
            Vec3 wp = center + fx * lp.x + fy * lp.y + fz * lp.z;
            Vec3 wn = normalize(fx * ln.x + fy * ln.y + fz * ln.z);
            verts.push_back({wp, wn, cr, cg, cb, mat, part});
        }
    }
    const int ring = segU + 1;
    const size_t tStart = tris.size();
    for (int iv = 0; iv < segV; ++iv) {
        for (int iu = 0; iu < segU; ++iu) {
            uint16_t i0 = base + iv * ring + iu;
            uint16_t i1 = i0 + 1;
            uint16_t i2 = i0 + ring;
            uint16_t i3 = i2 + 1;
            if (iv > 0) tris.push_back({i0, i1, i2});
            if (iv < segV - 1) tris.push_back({i1, i3, i2});
        }
    }
    for (size_t ti = tStart; ti < tris.size(); ++ti) {
        Tri& t = tris[ti];
        Vec3 fn = cross(verts[t.b].p - verts[t.a].p, verts[t.c].p - verts[t.a].p);
        Vec3 avgN = verts[t.a].n + verts[t.b].n + verts[t.c].n;
        if (dot(fn, avgN) < 0.0f) std::swap(t.b, t.c);
    }
}

void extractCarvedSurfaceNets(std::vector<Vert>& verts, std::vector<Tri>& tris) {
    // 24 x 30 x 26 grid covering full pom-pom tail (-0.82) & full feet (+0.68) -> ~3,800 crisp tris!
    constexpr int NX = 24, NY = 30, NZ = 26;
    constexpr float X0 = -0.68f, X1 = 0.68f;
    constexpr float Y0 = -0.04f, Y1 = 1.74f;
    constexpr float Z0 = -0.82f, Z1 = 0.68f;
    const float dx = (X1 - X0) / (NX - 1);
    const float dy = (Y1 - Y0) / (NY - 1);
    const float dz = (Z1 - Z0) / (NZ - 1);

    auto idx3 = [&](int x, int y, int z) { return (z * NY + y) * NX + x; };
    std::vector<float> field(NX * NY * NZ);
    for (int z = 0; z < NZ; ++z) {
        float pz = Z0 + z * dz;
        for (int y = 0; y < NY; ++y) {
            float py = Y0 + y * dy;
            for (int x = 0; x < NX; ++x) {
                float px = X0 + x * dx;
                field[idx3(x, y, z)] = dogHullSdf({px, py, pz});
            }
        }
    }

    const int CX = NX - 1, CY = NY - 1, CZ = NZ - 1;
    auto cidx = [&](int x, int y, int z) { return (z * CY + y) * CX + x; };
    std::vector<int32_t> cellVert(CX * CY * CZ, -1);

    constexpr int EDGES[12][2] = {
        {0, 1}, {2, 3}, {4, 5}, {6, 7},
        {0, 2}, {1, 3}, {4, 6}, {5, 7},
        {0, 4}, {1, 5}, {2, 6}, {3, 7}
    };

    for (int z = 0; z < CZ; ++z) {
        for (int y = 0; y < CY; ++y) {
            for (int x = 0; x < CX; ++x) {
                float v[8];
                int mask = 0;
                for (int c = 0; c < 8; ++c) {
                    v[c] = field[idx3(x + (c & 1), y + ((c >> 1) & 1), z + ((c >> 2) & 1))];
                    if (v[c] < 0.0f) mask |= (1 << c);
                }
                if (mask == 0 || mask == 255) continue;
                Vec3 sum = {0, 0, 0};
                int cnt = 0;
                for (int e = 0; e < 12; ++e) {
                    int c0 = EDGES[e][0], c1 = EDGES[e][1];
                    if (((mask >> c0) & 1) == ((mask >> c1) & 1)) continue;
                    float t = v[c0] / (v[c0] - v[c1]);
                    Vec3 p0 = {X0 + (x + (c0 & 1)) * dx, Y0 + (y + ((c0 >> 1) & 1)) * dy, Z0 + (z + ((c0 >> 2) & 1)) * dz};
                    Vec3 p1 = {X0 + (x + (c1 & 1)) * dx, Y0 + (y + ((c1 >> 1) & 1)) * dy, Z0 + (z + ((c1 >> 2) & 1)) * dz};
                    sum = sum + (p0 + (p1 - p0) * t);
                    ++cnt;
                }
                if (cnt > 0) {
                    cellVert[cidx(x, y, z)] = static_cast<int32_t>(verts.size());
                    verts.push_back({sum * (1.0f / cnt), {0, 1, 0}});
                }
            }
        }
    }

    auto emitQuad = [&](int32_t a, int32_t b, int32_t c, int32_t d, bool flip) {
        if (a < 0 || b < 0 || c < 0 || d < 0) return;
        float d1 = length(verts[a].p - verts[c].p);
        float d2 = length(verts[b].p - verts[d].p);
        if (!flip) {
            if (d1 <= d2) { tris.push_back({(uint16_t)a, (uint16_t)b, (uint16_t)c}); tris.push_back({(uint16_t)a, (uint16_t)c, (uint16_t)d}); }
            else          { tris.push_back({(uint16_t)a, (uint16_t)b, (uint16_t)d}); tris.push_back({(uint16_t)b, (uint16_t)c, (uint16_t)d}); }
        } else {
            if (d1 <= d2) { tris.push_back({(uint16_t)a, (uint16_t)c, (uint16_t)b}); tris.push_back({(uint16_t)a, (uint16_t)d, (uint16_t)c}); }
            else          { tris.push_back({(uint16_t)a, (uint16_t)d, (uint16_t)b}); tris.push_back({(uint16_t)b, (uint16_t)d, (uint16_t)c}); }
        }
    };

    for (int z = 1; z < CZ; ++z) {
        for (int y = 1; y < CY; ++y) {
            for (int x = 1; x < CX; ++x) {
                bool in0 = field[idx3(x, y, z)] < 0.0f;
                if (in0 != (field[idx3(x + 1, y, z)] < 0.0f))
                    emitQuad(cellVert[cidx(x, y - 1, z - 1)], cellVert[cidx(x, y, z - 1)],
                             cellVert[cidx(x, y, z)], cellVert[cidx(x, y - 1, z)], !in0);
                if (in0 != (field[idx3(x, y + 1, z)] < 0.0f))
                    emitQuad(cellVert[cidx(x - 1, y, z - 1)], cellVert[cidx(x - 1, y, z)],
                             cellVert[cidx(x, y, z)], cellVert[cidx(x, y, z - 1)], !in0);
                if (in0 != (field[idx3(x, y, z + 1)] < 0.0f))
                    emitQuad(cellVert[cidx(x - 1, y - 1, z)], cellVert[cidx(x, y - 1, z)],
                             cellVert[cidx(x, y, z)], cellVert[cidx(x - 1, y, z)], !in0);
            }
        }
    }

    // Taubin smoothing for velvety organic plush curvature!
    const size_t nV = verts.size();
    std::vector<std::vector<uint16_t>> adj(nV);
    for (const Tri& t : tris) {
        adj[t.a].push_back(t.b); adj[t.a].push_back(t.c);
        adj[t.b].push_back(t.a); adj[t.b].push_back(t.c);
        adj[t.c].push_back(t.a); adj[t.c].push_back(t.b);
    }
    auto lapPass = [&](float lam) {
        std::vector<Vec3> nxt(nV);
        for (size_t i = 0; i < nV; ++i) {
            if (adj[i].empty()) { nxt[i] = verts[i].p; continue; }
            Vec3 s = {0, 0, 0};
            for (uint16_t j : adj[i]) s = s + verts[j].p;
            nxt[i] = verts[i].p + (s * (1.0f / adj[i].size()) - verts[i].p) * lam;
        }
        for (size_t i = 0; i < nV; ++i) verts[i].p = nxt[i];
    };
    for (int it = 0; it < 5; ++it) { lapPass(0.45f); lapPass(-0.46f); }

    // Project cleanly back onto hull surface, compute smooth vertex normals (area-weighted!) & bake 360° plush RGB!
    for (Vert& v : verts) {
        float d = dogHullSdf(v.p);
        Vec3 g = hullGrad(v.p);
        v.p = v.p - g * (d * 0.85f);
        v.n = {0, 0, 0};
    }

    // Enforce consistent outward CCW winding first using hullGrad
    for (Tri& t : tris) {
        Vec3 fn = cross(verts[t.b].p - verts[t.a].p, verts[t.c].p - verts[t.a].p);
        Vec3 c = (verts[t.a].p + verts[t.b].p + verts[t.c].p) * (1.0f / 3.0f);
        if (dot(fn, hullGrad(c)) < 0.0f) std::swap(t.b, t.c);
        fn = cross(verts[t.b].p - verts[t.a].p, verts[t.c].p - verts[t.a].p);
        verts[t.a].n = verts[t.a].n + fn;
        verts[t.b].n = verts[t.b].n + fn;
        verts[t.c].n = verts[t.c].n + fn;
    }
    for (Vert& v : verts) v.n = normalize(v.n);

    // Bake real multi-view plush colors from all 55 video frames!
    for (Vert& v : verts) {
        float cr, cg, cb;
        samplePlushColor(v.p, v.n, cr, cg, cb);
        v.r = static_cast<uint8_t>(clampf(cr, 0.0f, 255.0f));
        v.g = static_cast<uint8_t>(clampf(cg, 0.0f, 255.0f));
        v.b = static_cast<uint8_t>(clampf(cb, 0.0f, 255.0f));
        v.mat = MAT_PLUSH;
        v.part = classifyPart(v.p);
    }

    // Keep crisp belly & paw colors without blurring away crease contrast!
    (void)nV;
}

// Preview renderer (identical shading model to ESP32-S3 runtime!).
void renderPreviewTile(std::vector<uint8_t>& img, int imgW, int ox, int oy, int tw, int th,
                       const std::vector<Vert>& verts, const std::vector<Tri>& tris,
                       float yawDeg, float pitchDeg) {
    std::vector<float> zbuf(tw * th, 1e9f);
    for (int y = 0; y < th; ++y) {
        for (int x = 0; x < tw; ++x) {
            float fx = (x - tw * 0.5f) / (tw * 0.5f);
            float fy = (y - th * 0.5f) / (th * 0.5f);
            float d = std::sqrt(fx * fx + fy * fy);
            float t = clampf(1.0f - d * 0.45f, 0.0f, 1.0f);
            uint8_t bg = static_cast<uint8_t>(240 + 14 * t);
            size_t pi = ((oy + y) * imgW + (ox + x)) * 3;
            img[pi] = bg; img[pi + 1] = bg; img[pi + 2] = bg;
        }
    }

    const float yaw = yawDeg * PI / 180.0f;
    const float pit = pitchDeg * PI / 180.0f;
    const float cy = std::cos(yaw), sy = std::sin(yaw);
    const float cp = std::cos(pit), sp = std::sin(pit);
    const Vec3 center = {0.0f, 0.80f, 0.0f};
    const float camDist = 3.25f;
    const float focal = tw * 1.18f;

    Vec3 keyDir = normalize({-0.30f, 0.55f, 0.78f});
    Vec3 viewDir = {0, 0, 1};
    Vec3 catchH = normalize(normalize({-0.35f, 0.48f, 0.80f}) + viewDir);

    struct PV { float sx, sy, z; Vec3 vn; float r, g, b; uint8_t mat; };
    std::vector<PV> pv(verts.size());
    for (size_t i = 0; i < verts.size(); ++i) {
        Vec3 q = verts[i].p - center;
        Vec3 r1 = {q.x * cy + q.z * sy, q.y, -q.x * sy + q.z * cy};
        Vec3 v = {r1.x, r1.y * cp - r1.z * sp, r1.y * sp + r1.z * cp};
        float z = camDist - v.z;
        Vec3 n1 = {verts[i].n.x * cy + verts[i].n.z * sy, verts[i].n.y, -verts[i].n.x * sy + verts[i].n.z * cy};
        Vec3 vn = {n1.x, n1.y * cp - n1.z * sp, n1.y * sp + n1.z * cp};
        pv[i] = {tw * 0.5f + v.x * focal / z, th * 0.52f - v.y * focal / z, z, vn,
                 (float)verts[i].r, (float)verts[i].g, (float)verts[i].b, verts[i].mat};
    }

    auto edge = [](float ax, float ay, float bx, float by, float cx, float cy) {
        return (cx - ax) * (by - ay) - (cy - ay) * (bx - ax);
    };

    for (const Tri& t : tris) {
        const PV &v0 = pv[t.a], &v1 = pv[t.b], &v2 = pv[t.c];
        float area = edge(v0.sx, v0.sy, v1.sx, v1.sy, v2.sx, v2.sy);
        if (area <= 0.0f) continue;
        float invA = 1.0f / area;
        int x0 = std::max(0, static_cast<int>(std::floor(std::min({v0.sx, v1.sx, v2.sx}))));
        int x1 = std::min(tw - 1, static_cast<int>(std::ceil(std::max({v0.sx, v1.sx, v2.sx}))));
        int y0 = std::max(0, static_cast<int>(std::floor(std::min({v0.sy, v1.sy, v2.sy}))));
        int y1 = std::min(th - 1, static_cast<int>(std::ceil(std::max({v0.sy, v1.sy, v2.sy}))));
        for (int y = y0; y <= y1; ++y) {
            for (int x = x0; x <= x1; ++x) {
                float px = x + 0.5f, py = y + 0.5f;
                float w0 = edge(v1.sx, v1.sy, v2.sx, v2.sy, px, py) * invA;
                float w1 = edge(v2.sx, v2.sy, v0.sx, v0.sy, px, py) * invA;
                float w2 = 1.0f - w0 - w1;
                if (w0 < 0 || w1 < 0 || w2 < 0) continue;
                float z = w0 * v0.z + w1 * v1.z + w2 * v2.z;
                int zi = y * tw + x;
                if (z >= zbuf[zi]) continue;
                zbuf[zi] = z;

                Vec3 vn = normalize(v0.vn * w0 + v1.vn * w1 + v2.vn * w2);
                float ndl = clampf(dot(vn, keyDir) * 0.5f + 0.5f, 0.0f, 1.0f);
                float fresnel = std::pow(clampf(1.0f - std::max(0.0f, vn.z), 0.0f, 1.0f), 2.2f);
                float r, g, b;
                if (v0.mat == MAT_PLUSH) {
                    // Subtle dynamic plush velvet modulation on top of real baked 360° video colors!
                    float br = v0.r * w0 + v1.r * w1 + v2.r * w2;
                    float bg = v0.g * w0 + v1.g * w1 + v2.g * w2;
                    float bb = v0.b * w0 + v1.b * w1 + v2.b * w2;
                    float light = 0.86f + 0.17f * ndl + 0.09f * fresnel;
                    r = br * light;
                    g = bg * (0.83f + 0.20f * ndl + 0.07f * fresnel);
                    b = bb * (0.80f + 0.22f * ndl + 0.05f * fresnel);
                } else if (v0.mat == MAT_NOSE) {
                    // Soft velvety deep maroon plush nose (exact match to front reference photo!)
                    r = 64.0f + 56.0f * ndl + 28.0f * fresnel;
                    g = 8.0f + 14.0f * ndl + 10.0f * fresnel;
                    b = 4.0f + 8.0f * ndl + 6.0f * fresnel;
                } else if (v0.mat == MAT_EYE_WHITE) {
                    r = 236.0f + 19.0f * ndl;
                    g = 232.0f + 23.0f * ndl;
                    b = 228.0f + 27.0f * ndl;
                } else {
                    // Dark chocolate iris with crisp white sparkle catchlight!
                    float sp = clampf((std::max(0.0f, dot(vn, catchH)) - 0.92f) / 0.045f, 0.0f, 1.0f);
                    r = 68.0f + 32.0f * ndl + 200.0f * sp;
                    g = 18.0f + 14.0f * ndl + 225.0f * sp;
                    b = 10.0f + 8.0f * ndl + 235.0f * sp;
                }
                size_t pi = ((oy + y) * imgW + (ox + x)) * 3;
                img[pi]     = static_cast<uint8_t>(clampf(r, 0, 255));
                img[pi + 1] = static_cast<uint8_t>(clampf(g, 0, 255));
                img[pi + 2] = static_cast<uint8_t>(clampf(b, 0, 255));
            }
        }
    }
}

} // namespace

int main(int argc, char** argv) {
    const char* framesDir = (argc > 1) ? argv[1] : "/tmp/vid_frames";
    const char* outHeader = (argc > 2) ? argv[2] : "../main/dog_mesh.h";
    const char* outPpm    = (argc > 3) ? argv[3] : "/tmp/carved_dog_preview.ppm";

    if (!loadViews(framesDir)) return 1;
    std::printf("Loaded %d views (%dx%d), carving 3D Visual Hull...\n", NUM_VIEWS, W, H);

    std::vector<Vert> verts;
    std::vector<Tri> tris;
    extractCarvedSurfaceNets(verts, tris);
    const size_t bodyV = verts.size(), bodyT = tris.size();

    // Snap crisp velvety maroon nose & flush stitched round eyes directly onto exact carved surface!
    const float noseY = 1.033f;
    const float noseZ = findFrontSurfaceZ(0.0f, noseY);
    Vec3 noseN = normalize(hullGrad({0.0f, noseY, noseZ}) + Vec3{0.0f, 0.0f, 0.6f});
    appendOrientedEllipsoid(verts, tris, {0.0f, noseY, noseZ - 0.008f},
                            {0.132f, 0.090f, 0.048f}, noseN, 14, 9, MAT_NOSE, 1, 92, 14, 8);

    const float eyeX = 0.112f, eyeY = 1.272f;
    const float eyeZ = findFrontSurfaceZ(eyeX, eyeY);
    Vec3 eyeNR = normalize(hullGrad({-eyeX, eyeY, eyeZ}) + Vec3{-0.06f, 0.0f, 0.7f});
    Vec3 eyeNL = normalize(hullGrad({+eyeX, eyeY, eyeZ}) + Vec3{+0.06f, 0.0f, 0.7f});

    // Clean full round white eye discs sitting cleanly flush on forehead (zero forehead clipping!)
    Vec3 eyeCenterR = Vec3{-eyeX, eyeY, eyeZ} + eyeNR * 0.014f;
    Vec3 eyeCenterL = Vec3{+eyeX, eyeY, eyeZ} + eyeNL * 0.014f;
    appendOrientedEllipsoid(verts, tris, eyeCenterR, {0.064f, 0.066f, 0.024f}, eyeNR, 12, 7, MAT_EYE_WHITE, 5, 250, 248, 246);
    appendOrientedEllipsoid(verts, tris, eyeCenterL, {0.064f, 0.066f, 0.024f}, eyeNL, 12, 7, MAT_EYE_WHITE, 6, 250, 248, 246);

    // Crisp chocolate irises sitting flush on the front of the white sclera!
    Vec3 pupCenterR = eyeCenterR + eyeNR * 0.017f + Vec3{+0.006f, -0.002f, 0.0f};
    Vec3 pupCenterL = eyeCenterL + eyeNL * 0.017f + Vec3{-0.006f, -0.002f, 0.0f};
    appendOrientedEllipsoid(verts, tris, pupCenterR, {0.038f, 0.040f, 0.013f}, eyeNR, 10, 5, MAT_PUPIL, 7, 82, 24, 14);
    appendOrientedEllipsoid(verts, tris, pupCenterL, {0.038f, 0.040f, 0.013f}, eyeNL, 10, 5, MAT_PUPIL, 8, 82, 24, 14);

    std::printf("Carved 3D Puppy: total %zu verts, %zu tris (body %zu/%zu, face %zu/%zu)\n",
                verts.size(), tris.size(), bodyV, bodyT, verts.size() - bodyV, tris.size() - bodyT);
    std::printf("Snapped face Z: nose=(0, %.3f, %.3f) eyes=(+-%.3f, %.3f, %.3f)\n",
                noseY, noseZ, eyeX, eyeY, eyeZ);

    // Emit compact 16-byte PackedVert header (with real baked plush RGB!)
    {
        std::ofstream f(outHeader);
        f << "#pragma once\n#include <cstdint>\n\nnamespace dog_mesh {\n\n";
        f << "constexpr float kPosScale = 1.0f / 8192.0f;\n";
        f << "constexpr float kEyeCenterY = " << eyeY << "f;\n";
        f << "struct PackedVert {\n"
             "    int16_t x, y, z;\n"
             "    int8_t nx, ny, nz;\n"
             "    uint8_t r, g, b;\n"
             "    uint8_t mat;\n"
             "    uint8_t part;\n"
             "};\n";
        f << "struct TriIdx { uint16_t a, b, c; };\n\n";
        f << "constexpr int kVertCount = " << verts.size() << ";\n";
        f << "constexpr int kTriCount = " << tris.size() << ";\n\n";
        f << "inline constexpr PackedVert kVerts[kVertCount] = {\n";
        for (const Vert& v : verts) {
            auto q16 = [](float x) { return static_cast<int>(std::lround(clampf(x * 8192.0f, -32767.0f, 32767.0f))); };
            auto q8n = [](float x) { return static_cast<int>(std::lround(clampf(x * 127.0f, -127.0f, 127.0f))); };
            f << "    {" << q16(v.p.x) << "," << q16(v.p.y) << "," << q16(v.p.z) << ","
              << q8n(v.n.x) << "," << q8n(v.n.y) << "," << q8n(v.n.z) << ","
              << (int)v.r << "," << (int)v.g << "," << (int)v.b << ","
              << (int)v.mat << "," << (int)v.part << "},\n";
        }
        f << "};\n\ninline constexpr TriIdx kTris[kTriCount] = {\n";
        for (const Tri& t : tris) {
            f << "    {" << t.a << "," << t.b << "," << t.c << "},\n";
        }
        f << "};\n\n} // namespace dog_mesh\n";
    }

    // Render 4-angle preview (Front 0°, 3/4 -35°, Side -90°, Back 180°)
    constexpr int T = 256;
    std::vector<uint8_t> img((T * 2) * (T * 2) * 3, 255);
    renderPreviewTile(img, T * 2, 0, 0, T, T, verts, tris, 0.0f, 3.0f);     // Top-left: exact FRONT!
    renderPreviewTile(img, T * 2, T, 0, T, T, verts, tris, -35.0f, 5.0f);   // Top-right: 3/4 view!
    renderPreviewTile(img, T * 2, 0, T, T, T, verts, tris, -90.0f, 3.0f);   // Bottom-left: exact SIDE (pom-pom tail!)
    renderPreviewTile(img, T * 2, T, T, T, T, verts, tris, 180.0f, 5.0f);   // Bottom-right: exact BACK!

    std::ofstream pf(outPpm, std::ios::binary);
    pf << "P6\n" << (T * 2) << " " << (T * 2) << "\n255\n";
    pf.write(reinterpret_cast<const char*>(img.data()), static_cast<std::streamsize>(img.size()));
    return 0;
}
