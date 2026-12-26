// Boundary-Preserving QEM Decimator + 3D Geodesic Paint Baker + Studio AO Baker
// Converts high-res 摆件.stl (1.5M tris) into a razor-sharp ~5,200-tri ESP32-S3 mesh header
// (dog_mesh.h) AND renders a 4-view preview using the EXACT ClayEngine shading math!

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <map>
#include <queue>
#include <unordered_map>
#include <vector>

namespace {

constexpr float PI = 3.14159265358979323846f;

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
    return l > 1e-8f ? v * (1.0f / l) : Vec3{0, 1, 0};
}
inline float clampf(float v, float lo, float hi) { return v < lo ? lo : (v > hi ? hi : v); }
inline int clampi(int v, int lo, int hi) { return v < lo ? lo : (v > hi ? hi : v); }
inline float smoothstep(float e0, float e1, float x) {
    float t = clampf((x - e0) / (e1 - e0), 0.0f, 1.0f);
    return t * t * (3.0f - 2.0f * t);
}

#pragma pack(push, 1)
struct StlTriRaw {
    float n[3];
    float v[3][3];
    uint16_t attr;
};
#pragma pack(pop)
static_assert(sizeof(StlTriRaw) == 50);

struct IndexedTri { uint32_t a, b, c; };

// 1. Fast weld of STL triangle soup into indexed mesh (exact same transform as render_stl_geodesic.cpp!)
void weldStl(const std::vector<StlTriRaw>& raw, std::vector<Vec3>& verts, std::vector<IndexedTri>& tris) {
    const uint32_t ntri = static_cast<uint32_t>(raw.size());
    Vec3 mn = {1e30f, 1e30f, 1e30f}, mx = {-1e30f, -1e30f, -1e30f};
    std::vector<Vec3> rawP(ntri * 3);
    for (uint32_t i = 0; i < ntri; ++i) {
        for (int k = 0; k < 3; ++k) {
            Vec3 p = {raw[i].v[k][0], raw[i].v[k][2], -raw[i].v[k][1]}; // Z-up -> Y-up
            rawP[i * 3 + k] = p;
            mn.x = std::min(mn.x, p.x); mx.x = std::max(mx.x, p.x);
            mn.y = std::min(mn.y, p.y); mx.y = std::max(mx.y, p.y);
            mn.z = std::min(mn.z, p.z); mx.z = std::max(mx.z, p.z);
        }
    }
    Vec3 center = (mn + mx) * 0.5f;
    float scale = 1.65f / std::max({mx.x - mn.x, mx.y - mn.y, mx.z - mn.z});
    for (Vec3& p : rawP) p = (p - center) * scale;

    struct KeyIdx {
        int32_t kx, ky, kz;
        uint32_t corner;
        bool operator<(const KeyIdx& o) const {
            if (kx != o.kx) return kx < o.kx;
            if (ky != o.ky) return ky < o.ky;
            return kz < o.kz;
        }
        bool same(const KeyIdx& o) const { return kx == o.kx && ky == o.ky && kz == o.kz; }
    };

    std::vector<KeyIdx> keys(ntri * 3);
    for (uint32_t c = 0; c < ntri * 3; ++c) {
        keys[c] = {
            static_cast<int32_t>(std::lround(rawP[c].x * 20000.0f)),
            static_cast<int32_t>(std::lround(rawP[c].y * 20000.0f)),
            static_cast<int32_t>(std::lround(rawP[c].z * 20000.0f)),
            c
        };
    }
    std::sort(keys.begin(), keys.end());

    std::vector<uint32_t> cornerToVert(ntri * 3);
    verts.clear();
    verts.reserve(ntri / 2 + 100);
    for (size_t i = 0; i < keys.size(); ) {
        uint32_t vid = static_cast<uint32_t>(verts.size());
        verts.push_back(rawP[keys[i].corner]);
        size_t j = i;
        while (j < keys.size() && keys[i].same(keys[j])) {
            cornerToVert[keys[j].corner] = vid;
            ++j;
        }
        i = j;
    }

    tris.clear();
    tris.reserve(ntri);
    for (uint32_t i = 0; i < ntri; ++i) {
        uint32_t a = cornerToVert[i * 3], b = cornerToVert[i * 3 + 1], c = cornerToVert[i * 3 + 2];
        if (a != b && b != c && c != a) tris.push_back({a, b, c});
    }
}

struct FaceCalib {
    Vec3 eyeR, eyeL, nose;
    Vec3 eyeRN = {0, 0, 1}, eyeLN = {0, 0, 1};
    float eyeRr = 0.080f, eyeLr = 0.080f;
    float noseRx = 0.162f, noseRy = 0.108f;
};

// Exact front-view depth calibration matching render_stl_geodesic.cpp!
FaceCalib calibrateFace(const std::vector<Vec3>& verts, const std::vector<IndexedTri>& tris) {
    constexpr int W = 800, H = 800;
    std::vector<float> zbuf(W * H, 1e9f);
    std::vector<Vec3> pbuf(W * H, {0, 0, 0});

    const float pit = 6.0f * PI / 180.0f;
    const float cp = std::cos(pit), sp = std::sin(pit);
    const float camDist = 3.25f;
    const float focal = W * 1.15f;

    struct PV { float sx, sy, z; };
    std::vector<PV> pv(verts.size());
    for (size_t i = 0; i < verts.size(); ++i) {
        const Vec3& q = verts[i];
        Vec3 v = {q.x, q.y * cp - q.z * sp, q.y * sp + q.z * cp};
        float z = camDist - v.z;
        float invZ = (z > 0.1f) ? (focal / z) : 0.0f;
        pv[i] = {W * 0.5f + v.x * invZ, H * 0.51f - v.y * invZ, z};
    }
    auto edge = [](float ax, float ay, float bx, float by, float cx, float cy) {
        return (cx - ax) * (by - ay) - (cy - ay) * (bx - ax);
    };

    for (const auto& t : tris) {
        const PV &va = pv[t.a], &vb = pv[t.b], &vc = pv[t.c];
        if (va.z < 0.2f || vb.z < 0.2f || vc.z < 0.2f) continue;
        float area = edge(va.sx, va.sy, vb.sx, vb.sy, vc.sx, vc.sy);
        if (area <= 0.0f) continue;
        int x0 = std::max(0, static_cast<int>(std::floor(std::min({va.sx, vb.sx, vc.sx}))));
        int x1 = std::min(W - 1, static_cast<int>(std::ceil(std::max({va.sx, vb.sx, vc.sx}))));
        int y0 = std::max(0, static_cast<int>(std::floor(std::min({va.sy, vb.sy, vc.sy}))));
        int y1 = std::min(H - 1, static_cast<int>(std::ceil(std::max({va.sy, vb.sy, vc.sy}))));
        float invA = 1.0f / area;
        for (int y = y0; y <= y1; ++y) {
            for (int x = x0; x <= x1; ++x) {
                float px = x + 0.5f, py = y + 0.5f;
                float w0 = edge(vb.sx, vb.sy, vc.sx, vc.sy, px, py) * invA;
                float w1 = edge(vc.sx, vc.sy, va.sx, va.sy, px, py) * invA;
                float w2 = 1.0f - w0 - w1;
                if (w0 < 0 || w1 < 0 || w2 < 0) continue;
                float z = w0 * va.z + w1 * vb.z + w2 * vc.z;
                int idx = y * W + x;
                if (z < zbuf[idx]) {
                    zbuf[idx] = z;
                    pbuf[idx] = verts[t.a] * w0 + verts[t.b] * w1 + verts[t.c] * w2;
                }
            }
        }
    }

    auto sampleAt = [&](int px400, int py400) -> Vec3 {
        int ix = std::clamp(px400 * W / 400, 0, W - 1);
        int iy = std::clamp(py400 * H / 400, 0, H - 1);
        return pbuf[iy * W + ix];
    };
    FaceCalib cal{};
    // Find exact head horizontal center at forehead height (y ~ 0.47) so eyes sit dead-center on the face!
    float headMinX = 9.0f, headMaxX = -9.0f;
    for (const Vec3& v : verts) {
        if (v.y > 0.42f && v.y < 0.52f && v.z > 0.15f) {
            headMinX = std::min(headMinX, v.x);
            headMaxX = std::max(headMaxX, v.x);
        }
    }
    const float headCx = 0.5f * (headMinX + headMaxX);
    cal.nose = sampleAt(205, 174);
    cal.nose.x -= 0.018f; // gently center nose horizontally under symmetric eyes while hugging sculpted ridge
    cal.nose.y -= 0.004f;

    // Pick front-facing surface vertex closest in (x, y) to (tx, ty) (never drifting inward!)
    auto sampleFrontXY = [&](float tx, float ty) -> Vec3 {
        float bestD2 = 1e9f;
        Vec3 bestP = {tx, ty, 0.55f};
        for (const Vec3& v : verts) {
            if (v.z < 0.36f) continue;
            float dx = v.x - tx, dy = v.y - ty;
            float d2 = dx * dx + dy * dy;
            if (d2 < bestD2) {
                bestD2 = d2;
                bestP = v;
            }
        }
        return bestP;
    };
    const float eyeMidX = headCx;
    const float eyeSepHalf = 0.096f;
    const float eyeY = 0.468f;
    cal.eyeR = sampleFrontXY(eyeMidX - eyeSepHalf, eyeY);
    cal.eyeL = sampleFrontXY(eyeMidX + eyeSepHalf, eyeY);
    cal.eyeRr = 0.072f;
    cal.eyeLr = 0.072f;
    std::printf("Head X=[%.3f, %.3f] cx=%.3f | Symmetric eyes: eyeR=(%.3f,%.3f,%.3f) eyeL=(%.3f,%.3f,%.3f) nose=(%.3f,%.3f,%.3f)\n",
                headMinX, headMaxX, headCx,
                cal.eyeR.x, cal.eyeR.y, cal.eyeR.z, cal.eyeL.x, cal.eyeL.y, cal.eyeL.z,
                cal.nose.x, cal.nose.y, cal.nose.z);
    return cal;
}

// Smooth out old off-center eye bumps, symmetrize forehead Z left-to-right, and sculpt clean 3D spherical eye domes!
void recenterForeheadEyes(std::vector<Vec3>& verts, const std::vector<IndexedTri>& tris, FaceCalib& cal) {
    const size_t nV = verts.size();
    std::vector<uint32_t> deg(nV, 0);
    for (const auto& t : tris) { deg[t.a] += 2; deg[t.b] += 2; deg[t.c] += 2; }
    std::vector<uint32_t> adjOff(nV + 1, 0);
    for (size_t i = 0; i < nV; ++i) adjOff[i + 1] = adjOff[i] + deg[i];
    std::vector<uint32_t> adj(adjOff[nV]);
    std::vector<uint32_t> wp = adjOff;
    for (const auto& t : tris) {
        adj[wp[t.a]++] = t.b; adj[wp[t.a]++] = t.c;
        adj[wp[t.b]++] = t.a; adj[wp[t.b]++] = t.c;
        adj[wp[t.c]++] = t.a; adj[wp[t.c]++] = t.b;
    }

    // Active-set mask covering the ENTIRE old off-center eye region on the front forehead
    std::vector<float> mask(nV, 0.0f);
    std::vector<uint32_t> active;
    active.reserve(40000);
    for (size_t i = 0; i < nV; ++i) {
        const Vec3& p = verts[i];
        if (p.z < 0.34f || p.y < 0.33f || p.y > 0.62f) continue;
        float mx = smoothstep(-0.24f, -0.17f, p.x) * (1.0f - smoothstep(0.20f, 0.27f, p.x));
        float my = smoothstep(0.34f, 0.39f, p.y) * (1.0f - smoothstep(0.56f, 0.61f, p.y));
        float mz = smoothstep(0.35f, 0.43f, p.z);
        float m = mx * my * mz;
        if (m > 1e-4f) {
            mask[i] = m;
            active.push_back(static_cast<uint32_t>(i));
        }
    }

    // 1. 600 harmonic smoothing passes over active forehead verts completely erase old asymmetric eye bumps
    std::vector<Vec3> tmp(active.size());
    for (int it = 0; it < 600; ++it) {
        for (size_t ai = 0; ai < active.size(); ++ai) {
            uint32_t i = active[ai];
            uint32_t s = adjOff[i], e = adjOff[i + 1];
            if (s == e) { tmp[ai] = verts[i]; continue; }
            Vec3 avg = {0, 0, 0};
            for (uint32_t k = s; k < e; ++k) avg = avg + verts[adj[k]];
            avg = avg * (1.0f / static_cast<float>(e - s));
            tmp[ai] = verts[i] + (avg - verts[i]) * (0.65f * mask[i]);
        }
        for (size_t ai = 0; ai < active.size(); ++ai) verts[active[ai]] = tmp[ai];
    }

    // 2. Symmetrize forehead Z left-to-right on a clean 2D height grid so left & right eyes have IDENTICAL Z & slope!
    {
        constexpr int GX = 64, GY = 48;
        const float xMin = -0.26f, xMax = 0.26f, yMin = 0.34f, yMax = 0.62f;
        std::vector<float> zSum(GX * GY, 0.0f);
        std::vector<int> zCnt(GX * GY, 0);
        for (uint32_t i : active) {
            const Vec3& p = verts[i];
            int ix = clampi(static_cast<int>((p.x - xMin) / (xMax - xMin) * (GX - 1) + 0.5f), 0, GX - 1);
            int iy = clampi(static_cast<int>((p.y - yMin) / (yMax - yMin) * (GY - 1) + 0.5f), 0, GY - 1);
            zSum[iy * GX + ix] += p.z;
            ++zCnt[iy * GX + ix];
        }
        std::vector<float> zGrid(GX * GY, 0.0f);
        for (int k = 0; k < GX * GY; ++k) if (zCnt[k] > 0) zGrid[k] = zSum[k] / zCnt[k];

        for (uint32_t i : active) {
            Vec3& p = verts[i];
            int ix  = clampi(static_cast<int>(( p.x - xMin) / (xMax - xMin) * (GX - 1) + 0.5f), 0, GX - 1);
            int imx = clampi(static_cast<int>((-p.x - xMin) / (xMax - xMin) * (GX - 1) + 0.5f), 0, GX - 1);
            int iy  = clampi(static_cast<int>(( p.y - yMin) / (yMax - yMin) * (GY - 1) + 0.5f), 0, GY - 1);
            if (zCnt[iy * GX + ix] > 0 && zCnt[iy * GX + imx] > 0) {
                float symZ = 0.5f * (zGrid[iy * GX + ix] + zGrid[iy * GX + imx]);
                p.z += (symZ - p.z) * mask[i];
            }
        }
        // 40 gentle passes to make the symmetrized forehead glass-smooth
        for (int it = 0; it < 40; ++it) {
            for (size_t ai = 0; ai < active.size(); ++ai) {
                uint32_t i = active[ai];
                uint32_t s = adjOff[i], e = adjOff[i + 1];
                if (s == e) { tmp[ai] = verts[i]; continue; }
                Vec3 avg = {0, 0, 0};
                for (uint32_t k = s; k < e; ++k) avg = avg + verts[adj[k]];
                avg = avg * (1.0f / static_cast<float>(e - s));
                tmp[ai] = verts[i] + (avg - verts[i]) * (0.5f * mask[i]);
            }
            for (size_t ai = 0; ai < active.size(); ++ai) verts[active[ai]] = tmp[ai];
        }
    }

    // Re-sample exact front surface point & smooth normal at FIXED symmetric eye positions!
    auto sampleExactXY = [&](float tx, float ty) -> Vec3 {
        float bestD2 = 1e9f;
        Vec3 bestP = {tx, ty, 0.55f};
        for (const Vec3& v : verts) {
            if (v.z < 0.36f) continue;
            float dx = v.x - tx, dy = v.y - ty;
            float d2 = dx * dx + dy * dy;
            if (d2 < bestD2) {
                bestD2 = d2;
                bestP = v;
            }
        }
        return bestP;
    };
    const float targetRx = cal.eyeR.x, targetRy = cal.eyeR.y;
    const float targetLx = cal.eyeL.x, targetLy = cal.eyeL.y;
    cal.eyeR = sampleExactXY(targetRx, targetRy);
    cal.eyeL = sampleExactXY(targetLx, targetLy);

    // Forward-facing mirror-symmetric eyeball axes (~14 deg natural gentle tilt -> equal top/bottom white rim, zero frog-eyes from above!)
    cal.eyeRN = normalize({-0.14f, 0.24f, 0.960f});
    cal.eyeLN = normalize({+0.14f, 0.24f, 0.960f});

    // Leave forehead completely smooth golden-yellow (true 3D spherical button eyes are embedded cleanly after decimation!)
    std::printf("Symmetrized clean forehead (%zu verts): eyeR=(%.3f,%.3f,%.3f) | eyeL=(%.3f,%.3f,%.3f)\n",
                active.size(),
                cal.eyeR.x, cal.eyeR.y, cal.eyeR.z,
                cal.eyeL.x, cal.eyeL.y, cal.eyeL.z);
}

// 2. Compute exact approved vertex class + smooth high-res normals + curvature magnitude on full 750k welded mesh!
// 0 = golden yellow body, 1 = cream belly, 2 = black nose, 3 = white eye, 4 = black pupil
void classifyHighResMesh(const std::vector<Vec3>& verts, const std::vector<IndexedTri>& tris,
                         const FaceCalib& cal, std::vector<uint8_t>& vertCls,
                         std::vector<uint8_t>& triCls,
                         std::vector<Vec3>& outHiNormals,
                         std::vector<float>& outHiCurv) {
    const size_t nV = verts.size();
    std::vector<Vec3> normals(nV, {0, 0, 0});
    std::vector<uint32_t> deg(nV, 0);
    for (const auto& t : tris) {
        Vec3 fn = cross(verts[t.b] - verts[t.a], verts[t.c] - verts[t.a]);
        normals[t.a] = normals[t.a] + fn;
        normals[t.b] = normals[t.b] + fn;
        normals[t.c] = normals[t.c] + fn;
        deg[t.a] += 2; deg[t.b] += 2; deg[t.c] += 2;
    }
    for (Vec3& n : normals) n = normalize(n);

    std::vector<uint32_t> adjOff(nV + 1, 0);
    for (size_t i = 0; i < nV; ++i) adjOff[i + 1] = adjOff[i] + deg[i];
    std::vector<uint32_t> adj(adjOff[nV]);
    std::vector<uint32_t> wp = adjOff;
    for (const auto& t : tris) {
        adj[wp[t.a]++] = t.b; adj[wp[t.a]++] = t.c;
        adj[wp[t.b]++] = t.a; adj[wp[t.b]++] = t.c;
        adj[wp[t.c]++] = t.a; adj[wp[t.c]++] = t.b;
    }

    // Exact 20-ring concave crease metric from approved render_stl_geodesic.cpp!
    std::vector<Vec3> sm = verts, nxt(nV);
    for (int it = 0; it < 20; ++it) {
        for (size_t i = 0; i < nV; ++i) {
            uint32_t s = adjOff[i], e = adjOff[i + 1];
            if (s == e) { nxt[i] = sm[i]; continue; }
            Vec3 avg = {0, 0, 0};
            for (uint32_t k = s; k < e; ++k) avg = avg + sm[adj[k]];
            nxt[i] = avg * (1.0f / static_cast<float>(e - s));
        }
        sm.swap(nxt);
    }

    std::vector<float> conc(nV, 0.0f), concSm(nV, 0.0f);
    for (size_t i = 0; i < nV; ++i) conc[i] = dot(sm[i] - verts[i], normals[i]);
    for (size_t i = 0; i < nV; ++i) {
        uint32_t s = adjOff[i], e = adjOff[i + 1];
        if (s == e) { concSm[i] = conc[i]; continue; }
        float sum = conc[i] * 2.0f;
        for (uint32_t k = s; k < e; ++k) sum += conc[adj[k]];
        concSm[i] = sum / static_cast<float>(e - s + 2);
    }

    // Seed belly at (0, -0.37, 0.79)
    uint32_t seed = 0;
    float bestD = 1e9f;
    for (size_t i = 0; i < nV; ++i) {
        float d = length(verts[i] - Vec3{0.0f, -0.37f, 0.79f});
        if (d < bestD) { bestD = d; seed = static_cast<uint32_t>(i); }
    }

    auto insideOval = [&](const Vec3& p) -> bool {
        if (p.z < 0.55f) return false;
        const float yc = -0.370f;
        const float ry = 0.320f;
        float by = (p.y - yc) / ry;
        if (by < -1.0f || by > 1.0f) return false;
        float rx = 0.322f - 0.025f * smoothstep(-0.32f, -0.62f, p.y);
        float bx = p.x / rx;
        return (bx * bx + by * by) <= 1.0f;
    };

    auto insideBellyDomain = [&](uint32_t i) -> bool {
        const Vec3& p = verts[i];
        if (!insideOval(p)) return false;
        float thresh = (p.y > -0.12f && std::fabs(p.x) < 0.18f) ? 0.00035f : 0.00010f;
        if (concSm[i] > thresh) return false;
        return true;
    };

    std::vector<uint8_t> bellyVis(nV, 0);
    std::queue<uint32_t> q;
    bellyVis[seed] = 1;
    q.push(seed);
    while (!q.empty()) {
        uint32_t u = q.front(); q.pop();
        for (uint32_t k = adjOff[u]; k < adjOff[u + 1]; ++k) {
            uint32_t v = adj[k];
            if (!bellyVis[v] && insideBellyDomain(v)) {
                bellyVis[v] = 1;
                q.push(v);
            }
        }
    }
    for (int step = 0; step < 2; ++step) {
        std::vector<uint32_t> add;
        for (size_t i = 0; i < nV; ++i) {
            if (!bellyVis[i]) continue;
            for (uint32_t k = adjOff[i]; k < adjOff[i + 1]; ++k) {
                uint32_t v = adj[k];
                if (bellyVis[v]) continue;
                const Vec3& p = verts[v];
                if (!insideOval(p)) continue;
                if (concSm[v] > 0.0f && normals[v].y > -0.20f && normals[v].z > 0.35f) add.push_back(v);
            }
        }
        for (uint32_t v : add) bellyVis[v] = 1;
    }

    // Classify body, cream belly, and clean level black nose (eyes are added as true 3D forward-facing button spheres!)
    const float na = 0.05f;
    const float cna = std::cos(na), sna = std::sin(na);

    vertCls.assign(nV, 0);
    for (size_t i = 0; i < nV; ++i) {
        const Vec3& mp = verts[i];
        Vec3 dn = mp - cal.nose;
        float dnx = dn.x * cna - dn.y * sna;
        float dny = dn.x * sna + dn.y * cna;
        float noseD = (dnx * dnx) / (cal.noseRx * cal.noseRx)
                    + (dny * dny) / (cal.noseRy * cal.noseRy)
                    + (dn.z * dn.z) / (cal.noseRx * cal.noseRx * 1.6f);

        if (noseD < 1.0f && mp.z > cal.nose.z - 0.11f) vertCls[i] = 2;
        else if (bellyVis[i]) vertCls[i] = 1;
        else vertCls[i] = 0;
    }

    // Majority cleanup on triangle classes to eliminate tiny 1-tri pinholes
    triCls.resize(tris.size(), 0);
    for (size_t ti = 0; ti < tris.size(); ++ti) {
        uint8_t ca = vertCls[tris[ti].a], cb = vertCls[tris[ti].b], cc = vertCls[tris[ti].c];
        if (ca == cb || ca == cc) triCls[ti] = ca;
        else if (cb == cc) triCls[ti] = cb;
        else triCls[ti] = std::max({ca, cb, cc});
    }

    size_t cnt[5] = {};
    for (uint8_t c : triCls) ++cnt[c];
    std::printf("High-res tris by class: body=%zu belly=%zu nose=%zu eye=%zu pupil=%zu\n",
                cnt[0], cnt[1], cnt[2], cnt[3], cnt[4]);

    // Export high-res smooth normals & unsigned curvature for curvature-adaptive QEM + normal transfer!
    outHiNormals.swap(normals);
    outHiCurv.resize(nV);
    for (size_t i = 0; i < nV; ++i) outHiCurv[i] = std::fabs(concSm[i]);
}

// 3. Symmetric 4x4 Quadric Matrix (Garland-Heckbert QEM)
struct SymMat4 {
    double m[10] = {}; // [a00, a01, a02, a03, a11, a12, a13, a22, a23, a33]

    void addPlane(double a, double b, double c, double d, double w = 1.0) {
        m[0] += w * a * a; m[1] += w * a * b; m[2] += w * a * c; m[3] += w * a * d;
        m[4] += w * b * b; m[5] += w * b * c; m[6] += w * b * d;
        m[7] += w * c * c; m[8] += w * c * d;
        m[9] += w * d * d;
    }
    SymMat4 operator+(const SymMat4& o) const {
        SymMat4 r;
        for (int i = 0; i < 10; ++i) r.m[i] = m[i] + o.m[i];
        return r;
    }
    void operator+=(const SymMat4& o) {
        for (int i = 0; i < 10; ++i) m[i] += o.m[i];
    }
    double eval(double x, double y, double z) const {
        double v = m[0]*x*x + 2*m[1]*x*y + 2*m[2]*x*z + 2*m[3]*x
                 + m[4]*y*y + 2*m[5]*y*z + 2*m[6]*y
                 + m[7]*z*z + 2*m[8]*z + m[9];
        return v > 0.0 ? v : 0.0;
    }
    bool solveOptimal(Vec3& out) const {
        double a00 = m[0], a01 = m[1], a02 = m[2];
        double a11 = m[4], a12 = m[5], a22 = m[7];
        double det = a00 * (a11 * a22 - a12 * a12)
                   - a01 * (a01 * a22 - a12 * a02)
                   + a02 * (a01 * a12 - a11 * a02);
        if (std::fabs(det) < 1e-12) return false;
        double invD = 1.0 / det;
        double b0 = -m[3], b1 = -m[6], b2 = -m[8];
        double c00 = (a11 * a22 - a12 * a12);
        double c01 = (a02 * a12 - a01 * a22);
        double c02 = (a01 * a12 - a02 * a11);
        double c11 = (a00 * a22 - a02 * a02);
        double c12 = (a02 * a01 - a00 * a12);
        double c22 = (a00 * a11 - a01 * a01);
        out.x = static_cast<float>((c00 * b0 + c01 * b1 + c02 * b2) * invD);
        out.y = static_cast<float>((c01 * b0 + c11 * b1 + c12 * b2) * invD);
        out.z = static_cast<float>((c02 * b0 + c12 * b1 + c22 * b2) * invD);
        return std::isfinite(out.x) && std::isfinite(out.y) && std::isfinite(out.z);
    }
};

// Curvature-Adaptive Boundary- & Feature-Preserving QEM Decimation (750k verts -> targetTris!)
void decimateQEM(std::vector<Vec3>& verts, std::vector<IndexedTri>& tris, std::vector<uint8_t>& triCls,
                 const std::vector<float>& hiCurv, int targetTris) {
    const size_t nV = verts.size();
    const size_t nT = tris.size();

    // Per-vertex incident triangle lists + per-vertex class bitmask
    std::vector<std::vector<uint32_t>> vTris(nV);
    std::vector<uint8_t> vClsMask(nV, 0);
    std::vector<SymMat4> Q(nV);
    std::vector<uint8_t> triDead(nT, 0);
    std::vector<Vec3> triN(nT);

    // Count edges to detect paint-boundary edges and mesh-boundary edges
    auto edgeKey = [](uint32_t a, uint32_t b) -> uint64_t {
        if (a > b) std::swap(a, b);
        return (static_cast<uint64_t>(a) << 32) | b;
    };

    // Pass 1: face plane quadrics + incident lists + edge->class tracking
    std::unordered_map<uint64_t, uint32_t> edgeFirstTri;
    edgeFirstTri.reserve(nT * 2);

    struct BndEdge { uint32_t u, v; Vec3 n; uint8_t cmask; };
    std::vector<BndEdge> bndEdges;
    std::vector<uint8_t> isBndVert(nV, 0);
    std::vector<uint8_t> isLockedVert(nV, 0);

    for (uint32_t ti = 0; ti < nT; ++ti) {
        const auto& t = tris[ti];
        vTris[t.a].push_back(ti);
        vTris[t.b].push_back(ti);
        vTris[t.c].push_back(ti);
        uint8_t bit = static_cast<uint8_t>(1u << triCls[ti]);
        vClsMask[t.a] |= bit;
        vClsMask[t.b] |= bit;
        vClsMask[t.c] |= bit;

        Vec3 ab = verts[t.b] - verts[t.a];
        Vec3 ac = verts[t.c] - verts[t.a];
        Vec3 cr = cross(ab, ac);
        float len = length(cr);
        Vec3 fn = (len > 1e-10f) ? (cr * (1.0f / len)) : Vec3{0, 1, 0};
        triN[ti] = fn;
        double d = -static_cast<double>(dot(fn, verts[t.a]));
        // Curvature-adaptive quadric weighting: allocate denser polygons to high-curvature arcs
        // (ear tips, snout curve, tail arc, fingers, toes, belly rim) and coarser polygons to flat zones!
        double avgC = (static_cast<double>(hiCurv[t.a]) + hiCurv[t.b] + hiCurv[t.c]) * (1.0 / 3.0);
        double w = 1.0 + std::min(16.0, avgC * 12000.0);
        if (triCls[ti] >= 2) w *= 4.0; // extra detail for sculpted nose!
        else if (verts[t.a].y > 0.25f && verts[t.a].z > 0.35f) w *= 1.8; // face / snout region
        else if (std::fabs(verts[t.a].x) > 0.14f && verts[t.a].y > -0.35f && verts[t.a].y < -0.08f && verts[t.a].z > 0.55f) w *= 2.2; // paws/fingers!
        else if (verts[t.a].y > 0.52f) w *= 2.0; // rounded ear silhouettes!
        else if (verts[t.a].z < -0.35f) w *= 2.0; // smooth curved tail arc!
        Q[t.a].addPlane(fn.x, fn.y, fn.z, d, w);
        Q[t.b].addPlane(fn.x, fn.y, fn.z, d, w);
        Q[t.c].addPlane(fn.x, fn.y, fn.z, d, w);

        uint32_t ePair[3][2] = {{t.a, t.b}, {t.b, t.c}, {t.c, t.a}};
        for (int k = 0; k < 3; ++k) {
            uint64_t ek = edgeKey(ePair[k][0], ePair[k][1]);
            auto it = edgeFirstTri.find(ek);
            if (it == edgeFirstTri.end()) {
                edgeFirstTri.emplace(ek, ti);
            } else {
                uint32_t tj = it->second;
                if (triCls[tj] != triCls[ti]) {
                    uint8_t cm = static_cast<uint8_t>((1u << triCls[ti]) | (1u << triCls[tj]));
                    Vec3 avgN = normalize(triN[ti] + triN[tj]);
                    bndEdges.push_back({ePair[k][0], ePair[k][1], avgN, cm});
                    isBndVert[ePair[k][0]] = 1;
                    isBndVert[ePair[k][1]] = 1;
                }
            }
        }
    }
    edgeFirstTri.clear();

    // Smooth paint-boundary curves gently along the boundary tangents BEFORE decimation
    // (eliminates 750k pixel-staircase jaggedness so curves decimate to silky smooth arcs!)
    {
        std::vector<std::vector<uint32_t>> bndAdj(nV);
        for (const auto& be : bndEdges) {
            bndAdj[be.u].push_back(be.v);
            bndAdj[be.v].push_back(be.u);
        }
        for (size_t i = 0; i < nV; ++i) {
            int pop = __builtin_popcount(vClsMask[i]);
            if (pop >= 3 || (isBndVert[i] && bndAdj[i].size() != 2)) isLockedVert[i] = 1;
        }
        std::vector<Vec3> tmpP = verts;
        for (int it = 0; it < 4; ++it) {
            for (size_t i = 0; i < nV; ++i) {
                if (!isBndVert[i] || isLockedVert[i] || bndAdj[i].size() != 2) continue;
                Vec3 mid = (verts[bndAdj[i][0]] + verts[bndAdj[i][1]]) * 0.5f;
                // Keep movement tangential so we never shrink or dent the 3D mesh!
                Vec3 n = {0, 0, 0};
                for (uint32_t ti : vTris[i]) n = n + triN[ti];
                n = normalize(n);
                Vec3 delta = (mid - verts[i]) * 0.45f;
                delta = delta - n * dot(delta, n);
                tmpP[i] = verts[i] + delta;
            }
            verts = tmpP;
        }
        // Recompute perpendicular boundary planes after tangential curve smoothing!
        for (const auto& be : bndEdges) {
            Vec3 eDir = verts[be.v] - verts[be.u];
            float eLen = length(eDir);
            if (eLen < 1e-9f) continue;
            Vec3 bn = normalize(cross(eDir, be.n));
            double bd = -static_cast<double>(dot(bn, verts[be.u]));
            // Strong boundary preservation plane keeps eye/pupil/nose/belly ovals razor-smooth!
            double bw = ((be.cmask & 0x1Cu) != 0) ? 250.0 : 80.0;
            Q[be.u].addPlane(bn.x, bn.y, bn.z, bd, bw);
            Q[be.v].addPlane(bn.x, bn.y, bn.z, bd, bw);
        }
    }

    // Track vertex death & timestamp versions for lazy priority-queue invalidation
    std::vector<uint8_t> vDead(nV, 0);
    std::vector<uint32_t> vVer(nV, 0);

    struct HeapEntry {
        double cost;
        uint32_t u, v;
        uint32_t vu, vv;
        Vec3 optPos;
        bool operator>(const HeapEntry& o) const { return cost > o.cost; }
    };
    std::priority_queue<HeapEntry, std::vector<HeapEntry>, std::greater<HeapEntry>> pq;

    auto evalEdge = [&](uint32_t u, uint32_t v, double& outCost, Vec3& outPos) -> bool {
        if (vDead[u] || vDead[v] || u == v) return false;
        if (isLockedVert[u] && isLockedVert[v]) return false;

        // Check boundary constraints:
        // - If both are boundary vertices, they must have identical class bitmasks AND share a paint-boundary edge!
        // - If only one is a boundary vertex, never move the boundary vertex onto an interior vertex!
        bool bu = (isBndVert[u] != 0), bv = (isBndVert[v] != 0);
        if (bu && bv) {
            if (vClsMask[u] != vClsMask[v]) return false;
            // Verify edge (u, v) is actually shared by two triangles of different classes
            uint8_t sharedCls = 0;
            for (uint32_t ti : vTris[u]) {
                if (triDead[ti]) continue;
                const auto& t = tris[ti];
                if (t.a == v || t.b == v || t.c == v) sharedCls |= static_cast<uint8_t>(1u << triCls[ti]);
            }
            if (__builtin_popcount(sharedCls) < 2) return false;
        }

        SymMat4 q = Q[u] + Q[v];
        const Vec3 &pu = verts[u], &pv = verts[v];
        Vec3 pm = (pu + pv) * 0.5f;

        if (isLockedVert[u] || (bu && !bv)) {
            outPos = pu;
            outCost = q.eval(pu.x, pu.y, pu.z);
        } else if (isLockedVert[v] || (bv && !bu)) {
            outPos = pv;
            outCost = q.eval(pv.x, pv.y, pv.z);
        } else {
            Vec3 cand;
            bool ok = q.solveOptimal(cand);
            float eLen = length(pv - pu);
            if (ok && length(cand - pm) <= eLen * 1.25f) {
                outPos = cand;
                outCost = q.eval(cand.x, cand.y, cand.z);
            } else {
                double cu = q.eval(pu.x, pu.y, pu.z);
                double cv = q.eval(pv.x, pv.y, pv.z);
                double cm = q.eval(pm.x, pm.y, pm.z);
                if (cm <= cu && cm <= cv) { outPos = pm; outCost = cm; }
                else if (cu <= cv) { outPos = pu; outCost = cu; }
                else { outPos = pv; outCost = cv; }
            }
        }
        // Slight penalty for long edges to keep triangles well-proportioned!
        float eLen = length(pv - pu);
        outCost += static_cast<double>(eLen * eLen) * 1e-6;
        return true;
    };

    // Seed heap with all unique edges!
    {
        std::vector<uint64_t> allEdges;
        allEdges.reserve(nT * 3);
        for (const auto& t : tris) {
            allEdges.push_back(edgeKey(t.a, t.b));
            allEdges.push_back(edgeKey(t.b, t.c));
            allEdges.push_back(edgeKey(t.c, t.a));
        }
        std::sort(allEdges.begin(), allEdges.end());
        allEdges.erase(std::unique(allEdges.begin(), allEdges.end()), allEdges.end());
        for (uint64_t ek : allEdges) {
            uint32_t u = static_cast<uint32_t>(ek >> 32);
            uint32_t v = static_cast<uint32_t>(ek & 0xFFFFFFFFu);
            double cost; Vec3 pos;
            if (evalEdge(u, v, cost, pos)) {
                pq.push({cost, u, v, 0, 0, pos});
            }
        }
    }

    int liveTris = static_cast<int>(nT);
    std::vector<uint32_t> neigh;
    neigh.reserve(64);

    while (liveTris > targetTris && !pq.empty()) {
        HeapEntry top = pq.top();
        pq.pop();
        uint32_t u = top.u, v = top.v;
        if (vDead[u] || vDead[v] || vVer[u] != top.vu || vVer[v] != top.vv) continue;

        // Re-check boundary invariant in case status changed
        bool bu = (isBndVert[u] != 0), bv = (isBndVert[v] != 0);
        if (isLockedVert[u] && isLockedVert[v]) continue;
        if (bv && !bu) std::swap(u, v); // always keep boundary vertex in u
        else if (isLockedVert[v] && !isLockedVert[u]) std::swap(u, v);

        const Vec3 newP = top.optPos;

        // Topology / Link condition + normal flip + sliver check!
        // Collect unique 1-ring vertices of u and v (excluding u, v) to verify link condition
        // (number of common neighbors must equal number of shared triangles — prevents non-manifold pinch!)
        auto getRing = [&](uint32_t x, std::vector<uint32_t>& out) {
            out.clear();
            for (uint32_t ti : vTris[x]) {
                if (triDead[ti]) continue;
                const auto& t = tris[ti];
                if (t.a != x) out.push_back(t.a);
                if (t.b != x) out.push_back(t.b);
                if (t.c != x) out.push_back(t.c);
            }
            std::sort(out.begin(), out.end());
            out.erase(std::unique(out.begin(), out.end()), out.end());
        };
        static std::vector<uint32_t> ru, rv;
        getRing(u, ru);
        getRing(v, rv);
        int common = 0;
        size_t iu = 0, iv = 0;
        while (iu < ru.size() && iv < rv.size()) {
            if (ru[iu] == rv[iv]) { ++common; ++iu; ++iv; }
            else if (ru[iu] < rv[iv]) ++iu;
            else ++iv;
        }
        int sharedTris = 0;
        for (uint32_t ti : vTris[u]) {
            if (triDead[ti]) continue;
            const auto& t = tris[ti];
            if (t.a == v || t.b == v || t.c == v) ++sharedTris;
        }
        if (sharedTris == 0 || common != sharedTris) continue;

        // Check normal flip & degenerate triangles on all surviving incident triangles of u and v
        bool flip = false;
        auto checkIncident = [&](uint32_t x) {
            for (uint32_t ti : vTris[x]) {
                if (triDead[ti]) continue;
                const auto& t = tris[ti];
                if ((t.a == u || t.b == u || t.c == u) && (t.a == v || t.b == v || t.c == v)) continue;
                Vec3 pa = (t.a == u || t.a == v) ? newP : verts[t.a];
                Vec3 pb = (t.b == u || t.b == v) ? newP : verts[t.b];
                Vec3 pc = (t.c == u || t.c == v) ? newP : verts[t.c];
                Vec3 cr = cross(pb - pa, pc - pa);
                float area2 = length(cr);
                if (area2 < 1e-11f) { flip = true; return; }
                Vec3 nn = cr * (1.0f / area2);
                if (dot(nn, triN[ti]) < 0.20f) { flip = true; return; }
            }
        };
        checkIncident(u);
        if (!flip) checkIncident(v);
        if (flip) continue;

        // Perform collapse: merge v into u!
        verts[u] = newP;
        Q[u] += Q[v];
        vClsMask[u] |= vClsMask[v];
        isBndVert[u] |= isBndVert[v];
        isLockedVert[u] |= isLockedVert[v];
        vDead[v] = 1;
        ++vVer[u];

        // Kill shared triangles and retarget v's surviving triangles to u
        for (uint32_t ti : vTris[v]) {
            if (triDead[ti]) continue;
            auto& t = tris[ti];
            if (t.a == u || t.b == u || t.c == u) {
                triDead[ti] = 1;
                --liveTris;
            } else {
                if (t.a == v) t.a = u;
                if (t.b == v) t.b = u;
                if (t.c == v) t.c = u;
                vTris[u].push_back(ti);
            }
        }
        vTris[v].clear();

        // Compact vTris[u] & update incident triangle normals
        size_t widx = 0;
        neigh.clear();
        for (uint32_t ti : vTris[u]) {
            if (triDead[ti]) continue;
            const auto& t = tris[ti];
            if (t.a == t.b || t.b == t.c || t.c == t.a) {
                triDead[ti] = 1;
                --liveTris;
                continue;
            }
            triN[ti] = normalize(cross(verts[t.b] - verts[t.a], verts[t.c] - verts[t.a]));
            vTris[u][widx++] = ti;
            if (t.a != u) neigh.push_back(t.a);
            if (t.b != u) neigh.push_back(t.b);
            if (t.c != u) neigh.push_back(t.c);
        }
        vTris[u].resize(widx);

        std::sort(neigh.begin(), neigh.end());
        neigh.erase(std::unique(neigh.begin(), neigh.end()), neigh.end());
        for (uint32_t w : neigh) {
            double cost; Vec3 pos;
            if (evalEdge(u, w, cost, pos)) {
                pq.push({cost, u, w, vVer[u], vVer[w], pos});
            }
        }
    }

    // Compact live vertices and triangles
    std::vector<uint32_t> remap(nV, UINT32_MAX);
    std::vector<Vec3> newVerts;
    std::vector<IndexedTri> newTris;
    std::vector<uint8_t> newCls;
    newVerts.reserve(targetTris);
    newTris.reserve(liveTris + 16);
    newCls.reserve(liveTris + 16);

    for (size_t ti = 0; ti < nT; ++ti) {
        if (triDead[ti]) continue;
        const auto& t = tris[ti];
        uint32_t idx[3] = {t.a, t.b, t.c};
        for (int k = 0; k < 3; ++k) {
            if (remap[idx[k]] == UINT32_MAX) {
                remap[idx[k]] = static_cast<uint32_t>(newVerts.size());
                newVerts.push_back(verts[idx[k]]);
            }
            idx[k] = remap[idx[k]];
        }
        newTris.push_back({idx[0], idx[1], idx[2]});
        newCls.push_back(triCls[ti]);
    }

    verts.swap(newVerts);
    tris.swap(newTris);
    triCls.swap(newCls);

    size_t cnt[5] = {};
    for (uint8_t c : triCls) ++cnt[c];
    std::printf("Decimated mesh: %zu verts, %zu tris (body=%zu belly=%zu nose=%zu eye=%zu pupil=%zu)\n",
                verts.size(), tris.size(), cnt[0], cnt[1], cnt[2], cnt[3], cnt[4]);
}

// 4. Bake true 3D multi-view studio Ambient Occlusion (64 Fibonacci directions, upward sky weighted!)
std::vector<float> bakeStudioAO(const std::vector<Vec3>& verts, const std::vector<Vec3>& normals,
                                const std::vector<IndexedTri>& tris) {
    const size_t nV = verts.size();
    std::vector<float> aoSum(nV, 0.0f);
    std::vector<float> aoWt(nV, 0.0f);

    constexpr int S = 192;
    constexpr int kDirs = 64;
    std::vector<float> zbuf(S * S);

    auto edge = [](float ax, float ay, float bx, float by, float cx, float cy) {
        return (cx - ax) * (by - ay) - (cy - ay) * (bx - ax);
    };

    const float goldenAngle = PI * (3.0f - std::sqrt(5.0f));
    for (int di = 0; di < kDirs; ++di) {
        // Fibonacci sphere over upper + equatorial directions (y from -0.25 to +0.98)
        float fy = 0.98f - (static_cast<float>(di) + 0.5f) / kDirs * 1.22f;
        float r = std::sqrt(std::max(0.0f, 1.0f - fy * fy));
        float theta = goldenAngle * di;
        Vec3 dir = normalize({r * std::cos(theta), fy, r * std::sin(theta)});
        Vec3 up = (std::fabs(dir.y) < 0.92f) ? Vec3{0, 1, 0} : Vec3{1, 0, 0};
        Vec3 right = normalize(cross(up, dir));
        Vec3 orthoUp = cross(dir, right);

        // Orthographic projection into [0..S-1] covering [-1.05..+1.05]
        const float sc = S * 0.45f;
        struct PV { float sx, sy, depth; };
        std::vector<PV> pv(nV);
        for (size_t i = 0; i < nV; ++i) {
            pv[i] = {
                S * 0.5f + dot(verts[i], right) * sc,
                S * 0.5f - dot(verts[i], orthoUp) * sc,
                -dot(verts[i], dir) // smaller = closer to light!
            };
        }

        std::fill(zbuf.begin(), zbuf.end(), 1e9f);
        for (const auto& t : tris) {
            const PV &va = pv[t.a], &vb = pv[t.b], &vc = pv[t.c];
            float area = edge(va.sx, va.sy, vb.sx, vb.sy, vc.sx, vc.sy);
            if (std::fabs(area) < 1e-5f) continue;
            float invA = 1.0f / area;
            int x0 = std::max(0, static_cast<int>(std::floor(std::min({va.sx, vb.sx, vc.sx}))));
            int x1 = std::min(S - 1, static_cast<int>(std::ceil(std::max({va.sx, vb.sx, vc.sx}))));
            int y0 = std::max(0, static_cast<int>(std::floor(std::min({va.sy, vb.sy, vc.sy}))));
            int y1 = std::min(S - 1, static_cast<int>(std::ceil(std::max({va.sy, vb.sy, vc.sy}))));
            for (int y = y0; y <= y1; ++y) {
                for (int x = x0; x <= x1; ++x) {
                    float px = x + 0.5f, py = y + 0.5f;
                    float w0 = edge(vb.sx, vb.sy, vc.sx, vc.sy, px, py) * invA;
                    float w1 = edge(vc.sx, vc.sy, va.sx, va.sy, px, py) * invA;
                    float w2 = 1.0f - w0 - w1;
                    if (area < 0) { w0 = -w0; w1 = -w1; w2 = -w2; }
                    if (w0 < 0 || w1 < 0 || w2 < 0) continue;
                    float z = w0 * va.depth + w1 * vb.depth + w2 * vc.depth;
                    if (z < zbuf[y * S + x]) zbuf[y * S + x] = z;
                }
            }
        }

        for (size_t i = 0; i < nV; ++i) {
            float ndl = dot(normals[i], dir);
            if (ndl <= 0.05f) continue;
            int ix = clampi(static_cast<int>(pv[i].sx), 0, S - 1);
            int iy = clampi(static_cast<int>(pv[i].sy), 0, S - 1);
            // Soft 3x3 shadow tap for noise-free cavity AO
            float vis = 0.0f;
            for (int oy = -1; oy <= 1; ++oy) {
                for (int ox = -1; ox <= 1; ++ox) {
                    int nx = clampi(ix + ox, 0, S - 1);
                    int ny = clampi(iy + oy, 0, S - 1);
                    float dz = pv[i].depth - zbuf[ny * S + nx];
                    vis += (dz < 0.022f) ? 1.0f : 0.0f;
                }
            }
            aoSum[i] += ndl * (vis / 9.0f);
            aoWt[i] += ndl;
        }
    }

    std::vector<float> ao(nV, 1.0f);
    for (size_t i = 0; i < nV; ++i) {
        float raw = (aoWt[i] > 1e-4f) ? (aoSum[i] / aoWt[i]) : 1.0f;
        // Gentle studio floor contact darkening under feet/bottom, lifted so crevices stay sunny & warm!
        float floorFade = smoothstep(-0.84f, -0.66f, verts[i].y);
        ao[i] = clampf(raw * (0.86f + 0.14f * floorFade), 0.48f, 1.0f);
    }

    // 1-ring smooth for silky studio AO gradients
    std::vector<std::vector<uint32_t>> adj(nV);
    for (const auto& t : tris) {
        adj[t.a].push_back(t.b); adj[t.a].push_back(t.c);
        adj[t.b].push_back(t.a); adj[t.b].push_back(t.c);
        adj[t.c].push_back(t.a); adj[t.c].push_back(t.b);
    }
    std::vector<float> smAo(nV);
    for (size_t i = 0; i < nV; ++i) {
        float sum = ao[i] * 2.0f;
        for (uint32_t j : adj[i]) sum += ao[j];
        smAo[i] = sum / static_cast<float>(adj[i].size() + 2);
    }
    return smAo;
}

// 5. Final 12-byte aligned PackedVert matching optimized yellow_dog_3d/main/dog_mesh.h
struct OutVert {
    int16_t x, y, z;
    int8_t nx, ny, nz;
    uint8_t ao;   // 0..255 baked studio AO (maps [0.48..1.00])
    uint8_t mat;  // 0=yellow, 1=black nose, 2=white eye, 3=black pupil, 4=cream belly
    uint8_t part; // 0=body, 2=left ear, 3=right ear, 4=tail
};

// 6. Exact ClayEngine 4-view software preview (simulates the EXACT 8-level 32x32 Bayer RGB565 MatCap!)
void renderClayPreview(const std::vector<OutVert>& verts, const std::vector<IndexedTri>& tris,
                       const char* ppmPath, const char* faceStripPath = nullptr) {
    constexpr int T = 400;
    constexpr int W = T * 2, H = T * 2;
    std::vector<uint8_t> img(W * H * 3, 255);

    constexpr int M = 32;
    constexpr int kAoLevels = 8;
    constexpr uint8_t kBayer4[16] = {
         0,  8,  2, 10,
        12,  4, 14,  6,
         3, 11,  1,  9,
        15,  7, 13,  5,
    };

    Vec3 keyDir = normalize({-0.38f, 0.62f, 0.68f});
    Vec3 fillDir = normalize({0.65f, -0.10f, 0.55f});
    Vec3 viewDir = {0, 0, 1};
    Vec3 hKey = normalize(keyDir + viewDir);

    auto quant565 = [](float r, float g, float b) -> std::array<uint8_t, 3> {
        int ri = clampi(static_cast<int>(r + 0.5f), 0, 255) & 0xF8;
        int gi = clampi(static_cast<int>(g + 0.5f), 0, 255) & 0xFC;
        int bi = clampi(static_cast<int>(b + 0.5f), 0, 255) & 0xF8;
        return {static_cast<uint8_t>(ri | (ri >> 5)),
                static_cast<uint8_t>(gi | (gi >> 6)),
                static_cast<uint8_t>(bi | (bi >> 5))};
    };

    std::vector<std::array<uint8_t, 3>> mYellow(kAoLevels * M * M), mCream(kAoLevels * M * M);
    std::vector<std::array<uint8_t, 3>> mNose(M * M), mEye(M * M), mPupil(M * M);

    for (int vy = 0; vy < M; ++vy) {
        float ny = 1.0f - (vy + 0.5f) * (2.0f / M);
        for (int vx = 0; vx < M; ++vx) {
            float nx = (vx + 0.5f) * (2.0f / M) - 1.0f;
            float r2 = nx * nx + ny * ny;
            float nz = (r2 < 0.999f) ? std::sqrt(1.0f - r2) : 0.0f;
            Vec3 n = normalize({nx, ny, nz});
            float hl = clampf(dot(n, keyDir) * 0.52f + 0.54f, 0.0f, 1.0f);
            hl = hl * hl * 0.85f + hl * 0.15f;
            float fill = clampf(dot(n, fillDir) * 0.5f + 0.5f, 0.0f, 1.0f);
            float fres = std::pow(clampf(1.0f - std::max(0.0f, n.z), 0.0f, 1.0f), 2.3f);
            float spec = std::pow(std::max(0.0f, dot(n, hKey)), 10.0f);
            int idx = vy * M + vx;

            float lr = clampf(0.86f + 0.15f * hl + 0.10f * fres, 0.0f, 1.18f);
            float lg = clampf(0.72f + 0.30f * hl + 0.05f * fill + 0.08f * fres, 0.0f, 1.18f);
            float lb = clampf(0.54f + 0.48f * hl + 0.08f * fres, 0.0f, 1.18f);

            for (int al = 0; al < kAoLevels; ++al) {
                float a = 0.48f + (static_cast<float>(al) / (kAoLevels - 1)) * 0.52f;
                float aoR = 0.74f + 0.26f * a;
                float aoG = 0.62f + 0.38f * a;
                float aoB = 0.52f + 0.48f * a;
                mYellow[al * M * M + idx] = quant565(255.0f * aoR * lr, 210.0f * aoG * lg, 16.0f * aoB * lb);

                float cR = 0.80f + 0.20f * a;
                float cG = 0.74f + 0.26f * a;
                float cB = 0.64f + 0.36f * a;
                mCream[al * M * M + idx] = quant565(255.0f * cR * lr, 244.0f * cG * lg, 164.0f * cB * lb);
            }
            mNose[idx]  = quant565(16.0f + 22.0f * hl + spec * 14.0f + 14.0f * fres,
                                   11.0f + 15.0f * hl + spec * 14.0f + 10.0f * fres,
                                   10.0f + 14.0f * hl + spec * 14.0f + 10.0f * fres);
            mEye[idx]   = quant565(234.0f + 21.0f * hl, 232.0f + 23.0f * hl, 230.0f + 25.0f * hl);
            mPupil[idx] = quant565(15.0f + 16.0f * hl, 14.0f + 14.0f * hl, 15.0f + 15.0f * hl);
        }
    }

    auto drawViewInto = [&](std::vector<uint8_t>& buf, int outW, int ox, int oy, int tw, int th,
                            float yawDeg, float pitchDeg, float zoom, float yOff) {
        std::vector<float> zbuf(tw * th, 1e9f);
        for (int y = 0; y < th; ++y) {
            for (int x = 0; x < tw; ++x) {
                float fx = (x - tw * 0.5f) / (tw * 0.5f);
                float fy = (y - th * 0.5f) / (th * 0.5f);
                float vig = clampf(1.0f - std::sqrt(fx*fx + fy*fy) * 0.45f, 0.0f, 1.0f);
                float r = 234 + 20 * vig, g = 236 + 18 * vig, b = 240 + 14 * vig;
                if (zoom < 1.2f) {
                    float sx = fx / 0.48f, sy = (fy - 0.55f) / 0.13f;
                    float sd = sx * sx + sy * sy;
                    if (sd < 1.0f) {
                        float sh = (1.0f - sd) * (1.0f - sd) * 0.22f;
                        r *= (1.0f - sh * 0.85f); g *= (1.0f - sh * 0.90f); b *= (1.0f - sh);
                    }
                }
                size_t pi = ((oy + y) * outW + (ox + x)) * 3;
                buf[pi] = static_cast<uint8_t>(r); buf[pi+1] = static_cast<uint8_t>(g); buf[pi+2] = static_cast<uint8_t>(b);
            }
        }

        const float yaw = yawDeg * PI / 180.0f, pit = pitchDeg * PI / 180.0f;
        const float cy = std::cos(yaw), sy = std::sin(yaw);
        const float cp = std::cos(pit), sp = std::sin(pit);
        const float camDist = 3.28f, focal = tw * 1.1125f * zoom;
        const float objCy = 0.82f + yOff;

        struct SV { float sx, sy, z, mu, mv, ao; uint8_t mat; };
        std::vector<SV> sv(verts.size());
        for (size_t i = 0; i < verts.size(); ++i) {
            float px = verts[i].x * (1.0f / 8192.0f);
            float py = verts[i].y * (1.0f / 8192.0f) - objCy;
            float pz = verts[i].z * (1.0f / 8192.0f);
            float nx = verts[i].nx * (1.0f / 127.0f);
            float ny = verts[i].ny * (1.0f / 127.0f);
            float nz = verts[i].nz * (1.0f / 127.0f);
            float r1x = px * cy + pz * sy, r1z = -px * sy + pz * cy;
            float vx = r1x, vy = py * cp - r1z * sp, vz = py * sp + r1z * cp;
            float n1x = nx * cy + nz * sy, n1z = -nx * sy + nz * cy;
            float vnx = n1x, vny = ny * cp - n1z * sp;
            float z = camDist - vz;
            float invZ = focal / z;
            sv[i] = {
                tw * 0.5f + vx * invZ, th * 0.515f - vy * invZ, z,
                clampf((vnx * 0.5f + 0.5f) * 30.0f, 0.0f, 30.0f),
                clampf((0.5f - vny * 0.5f) * 30.0f, 0.0f, 30.0f),
                static_cast<float>(verts[i].ao) * (6.99f / 255.0f),
                verts[i].mat
            };
        }
        auto edge = [](float ax, float ay, float bx, float by, float cx, float cy) {
            return (cx - ax) * (by - ay) - (cy - ay) * (bx - ax);
        };
        for (const auto& t : tris) {
            const SV &a = sv[t.a], &b = sv[t.b], &c = sv[t.c];
            float area = edge(a.sx, a.sy, b.sx, b.sy, c.sx, c.sy);
            if (area <= 0.0f) continue;
            float invA = 1.0f / area;
            int x0 = std::max(0, static_cast<int>(std::floor(std::min({a.sx, b.sx, c.sx}))));
            int x1 = std::min(tw - 1, static_cast<int>(std::ceil(std::max({a.sx, b.sx, c.sx}))));
            int y0 = std::max(0, static_cast<int>(std::floor(std::min({a.sy, b.sy, c.sy}))));
            int y1 = std::min(th - 1, static_cast<int>(std::ceil(std::max({a.sy, b.sy, c.sy}))));
            for (int y = y0; y <= y1; ++y) {
                for (int x = x0; x <= x1; ++x) {
                    float px = x + 0.5f, py = y + 0.5f;
                    float w0 = edge(b.sx, b.sy, c.sx, c.sy, px, py) * invA;
                    float w1 = edge(c.sx, c.sy, a.sx, a.sy, px, py) * invA;
                    float w2 = 1.0f - w0 - w1;
                    if (w0 < 0 || w1 < 0 || w2 < 0) continue;
                    float z = w0 * a.z + w1 * b.z + w2 * c.z;
                    if (z < zbuf[y * tw + x]) {
                        zbuf[y * tw + x] = z;
                        float d = static_cast<float>(kBayer4[((y & 3) << 2) | (x & 3)]) * (1.0f / 16.0f);
                        int u = clampi(static_cast<int>(w0 * a.mu + w1 * b.mu + w2 * c.mu + d), 0, M - 1);
                        int v = clampi(static_cast<int>(w0 * a.mv + w1 * b.mv + w2 * c.mv + d), 0, M - 1);
                        int al = clampi(static_cast<int>(w0 * a.ao + w1 * b.ao + w2 * c.ao + d), 0, kAoLevels - 1);
                        int mi = (v << 5) | u;
                        std::array<uint8_t, 3> col;
                        if (a.mat == 0) col = mYellow[(al << 10) | mi];
                        else if (a.mat == 4) col = mCream[(al << 10) | mi];
                        else if (a.mat == 1) col = mNose[mi];
                        else if (a.mat == 2) col = mEye[mi];
                        else col = mPupil[mi];
                        size_t pi = ((oy + y) * outW + (ox + x)) * 3;
                        buf[pi] = col[0]; buf[pi + 1] = col[1]; buf[pi + 2] = col[2];
                    }
                }
            }
        }
    };

    drawViewInto(img, W, 0, 0, T, T, 0.0f, 6.0f, 1.0f, 0.0f);
    drawViewInto(img, W, T, 0, T, T, -35.0f, 10.0f, 1.0f, 0.0f);
    drawViewInto(img, W, 0, T, T, T, -90.0f, 6.0f, 1.0f, 0.0f);
    drawViewInto(img, W, T, T, T, T, 180.0f, 8.0f, 1.0f, 0.0f);

    std::ofstream pf(ppmPath, std::ios::binary);
    pf << "P6\n" << W << " " << H << "\n255\n";
    pf.write(reinterpret_cast<const char*>(img.data()), static_cast<std::streamsize>(img.size()));

    if (faceStripPath) {
        constexpr int FT = 240;
        std::vector<uint8_t> fimg((FT * 3) * (FT * 2) * 3, 255);
        drawViewInto(fimg, FT * 3, 0,      0,  FT, FT,   0.0f,  6.0f, 2.2f, 0.44f);
        drawViewInto(fimg, FT * 3, FT,     0,  FT, FT, -35.0f, 10.0f, 2.2f, 0.44f);
        drawViewInto(fimg, FT * 3, FT * 2, 0,  FT, FT, +35.0f, 10.0f, 2.2f, 0.44f);
        drawViewInto(fimg, FT * 3, 0,      FT, FT, FT, -65.0f,  8.0f, 2.2f, 0.44f);
        drawViewInto(fimg, FT * 3, FT,     FT, FT, FT, +65.0f,  8.0f, 2.2f, 0.44f);
        drawViewInto(fimg, FT * 3, FT * 2, FT, FT, FT, -90.0f,  6.0f, 2.2f, 0.44f);
        std::ofstream ff(faceStripPath, std::ios::binary);
        ff << "P6\n" << (FT * 3) << " " << (FT * 2) << "\n255\n";
        ff.write(reinterpret_cast<const char*>(fimg.data()), static_cast<std::streamsize>(fimg.size()));
    }
}

} // namespace

int main(int argc, char** argv) {
    if (argc < 4) {
        std::fprintf(stderr, "Usage: %s <input.stl> <out_dog_mesh.h> <out_preview.ppm> [target_tris=5200]\n", argv[0]);
        return 1;
    }
    const int targetTris = (argc >= 5) ? std::atoi(argv[4]) : 5200;

    std::ifstream f(argv[1], std::ios::binary);
    if (!f) { std::fprintf(stderr, "Cannot open %s\n", argv[1]); return 1; }
    char hdr[80];
    uint32_t ntri = 0;
    f.read(hdr, 80);
    f.read(reinterpret_cast<char*>(&ntri), 4);
    std::vector<StlTriRaw> raw(ntri);
    f.read(reinterpret_cast<char*>(raw.data()), static_cast<std::streamsize>(ntri) * 50);

    std::vector<Vec3> verts;
    std::vector<IndexedTri> tris;
    weldStl(raw, verts, tris);
    std::printf("Welded STL: %zu verts, %zu tris\n", verts.size(), tris.size());

    FaceCalib cal = calibrateFace(verts, tris);
    recenterForeheadEyes(verts, tris, cal);
    std::vector<uint8_t> vertCls, triCls;
    std::vector<Vec3> hiNormals;
    std::vector<float> hiCurv;
    classifyHighResMesh(verts, tris, cal, vertCls, triCls, hiNormals, hiCurv);

    // Keep lightweight high-res position + normal copy for true high-res normal transfer & chord compensation!
    std::vector<Vec3> hiVerts = verts;

    decimateQEM(verts, tris, triCls, hiCurv, targetTris);

    // Compute decimated low-poly smooth normals & 1-ring adjacency for chord-height arc compensation
    std::vector<Vec3> lowNormals(verts.size(), {0, 0, 0});
    std::vector<std::vector<uint32_t>> lowAdj(verts.size());
    std::vector<uint8_t> lowClsMask(verts.size(), 0);
    for (size_t ti = 0; ti < tris.size(); ++ti) {
        const auto& t = tris[ti];
        Vec3 fn = cross(verts[t.b] - verts[t.a], verts[t.c] - verts[t.a]);
        lowNormals[t.a] = lowNormals[t.a] + fn;
        lowNormals[t.b] = lowNormals[t.b] + fn;
        lowNormals[t.c] = lowNormals[t.c] + fn;
        lowAdj[t.a].push_back(t.b); lowAdj[t.a].push_back(t.c);
        lowAdj[t.b].push_back(t.a); lowAdj[t.b].push_back(t.c);
        lowAdj[t.c].push_back(t.a); lowAdj[t.c].push_back(t.b);
        uint8_t bit = static_cast<uint8_t>(1u << triCls[ti]);
        lowClsMask[t.a] |= bit; lowClsMask[t.b] |= bit; lowClsMask[t.c] |= bit;
    }
    for (Vec3& n : lowNormals) n = normalize(n);

    // Build fast 64x64x64 spatial hash of the 750k high-res sculpt for O(1) high-res normal transfer!
    constexpr int G = 64;
    const float gMin = -1.05f, gSpan = 2.10f, gInv = static_cast<float>(G) / gSpan;
    auto cellId = [&](const Vec3& p) -> int {
        int ix = clampi(static_cast<int>((p.x - gMin) * gInv), 0, G - 1);
        int iy = clampi(static_cast<int>((p.y - gMin) * gInv), 0, G - 1);
        int iz = clampi(static_cast<int>((p.z - gMin) * gInv), 0, G - 1);
        return (iz * G + iy) * G + ix;
    };
    std::vector<uint32_t> cellCnt(G * G * G, 0);
    for (const Vec3& p : hiVerts) ++cellCnt[cellId(p)];
    std::vector<uint32_t> cellOff(G * G * G + 1, 0);
    for (int c = 0; c < G * G * G; ++c) cellOff[c + 1] = cellOff[c] + cellCnt[c];
    std::vector<uint32_t> cellPts(hiVerts.size());
    std::vector<uint32_t> cellWp = cellOff;
    for (uint32_t i = 0; i < hiVerts.size(); ++i) cellPts[cellWp[cellId(hiVerts[i])]++] = i;

    std::vector<Vec3> normals(verts.size());
    int compensatedVerts = 0;
    for (size_t i = 0; i < verts.size(); ++i) {
        const Vec3& p = verts[i];
        int cx = clampi(static_cast<int>((p.x - gMin) * gInv), 0, G - 1);
        int cy = clampi(static_cast<int>((p.y - gMin) * gInv), 0, G - 1);
        int cz = clampi(static_cast<int>((p.z - gMin) * gInv), 0, G - 1);
        float bestD2 = 1e9f;
        Vec3 bestN = lowNormals[i];
        for (int dz = -1; dz <= 1; ++dz) {
            int nz = cz + dz; if (nz < 0 || nz >= G) continue;
            for (int dy = -1; dy <= 1; ++dy) {
                int ny = cy + dy; if (ny < 0 || ny >= G) continue;
                for (int dx = -1; dx <= 1; ++dx) {
                    int nx = cx + dx; if (nx < 0 || nx >= G) continue;
                    int cid = (nz * G + ny) * G + nx;
                    for (uint32_t k = cellOff[cid]; k < cellOff[cid + 1]; ++k) {
                        uint32_t hi = cellPts[k];
                        Vec3 d = hiVerts[hi] - p;
                        float d2 = dot(d, d);
                        if (d2 < bestD2) { bestD2 = d2; bestN = hiNormals[hi]; }
                    }
                }
            }
        }
        // High-res normal transfer (75% original 1.5M sculpt normal + 25% decimated normal -> zero polygon faceting!)
        normals[i] = normalize(bestN * 0.75f + lowNormals[i] * 0.25f);

        // Chord-height arc volume compensation: gently expand convex low-poly vertices outward along normal
        // to offset polygon-chord shrinkage on rounded ear tips, tail curve, snout, paws & toes!
        if (!lowAdj[i].empty() && __builtin_popcount(lowClsMask[i]) == 1) {
            Vec3 avgNb = {0, 0, 0};
            for (uint32_t nb : lowAdj[i]) avgNb = avgNb + verts[nb];
            avgNb = avgNb * (1.0f / static_cast<float>(lowAdj[i].size()));
            float chordSag = dot(p - avgNb, normals[i]);
            if (chordSag > 0.0005f) {
                float push = clampf(chordSag * 0.28f, 0.0f, 0.0055f);
                verts[i] = p + normals[i] * push;
                ++compensatedVerts;
            }
        }
    }
    std::printf("Applied 1.5M high-res normal transfer + chord-height arc compensation (%d convex verts)\n",
                compensatedVerts);

    // Bake true 3D multi-view studio AO!
    std::vector<float> ao = bakeStudioAO(verts, normals, tris);

    // Find floor Y so feet rest cleanly at y = 0.02 in ClayEngine coordinates!
    float minY = 1e9f, maxY = -1e9f;
    for (const Vec3& v : verts) {
        minY = std::min(minY, v.y);
        maxY = std::max(maxY, v.y);
    }
    const float yShift = 0.02f - minY;
    std::printf("Y range centered=[%.3f, %.3f] -> floor-aligned=[%.3f, %.3f] (yShift=%.3f)\n",
                minY, maxY, minY + yShift, maxY + yShift, yShift);

    // Split vertices along paint-class boundaries so every color edge is 100% RAZOR SHARP!
    std::map<std::pair<uint32_t, uint8_t>, uint32_t> splitMap;
    std::vector<OutVert> outVerts;
    std::vector<IndexedTri> outTris;
    outVerts.reserve(verts.size() + 600);
    outTris.reserve(tris.size());

    auto getOrMakeVert = [&](uint32_t vid, uint8_t cls) -> uint32_t {
        auto key = std::make_pair(vid, cls);
        auto it = splitMap.find(key);
        if (it != splitMap.end()) return it->second;

        const Vec3& p = verts[vid];
        const Vec3& n = normals[vid];
        const float a = ao[vid];

        float py = p.y + yShift;
        OutVert ov{};
        ov.x = static_cast<int16_t>(clampi(static_cast<int>(std::lround(p.x * 8192.0f)), -32767, 32767));
        ov.y = static_cast<int16_t>(clampi(static_cast<int>(std::lround(py  * 8192.0f)), -32767, 32767));
        ov.z = static_cast<int16_t>(clampi(static_cast<int>(std::lround(p.z * 8192.0f)), -32767, 32767));
        ov.nx = static_cast<int8_t>(clampi(static_cast<int>(std::lround(n.x * 127.0f)), -127, 127));
        ov.ny = static_cast<int8_t>(clampi(static_cast<int>(std::lround(n.y * 127.0f)), -127, 127));
        ov.nz = static_cast<int8_t>(clampi(static_cast<int>(std::lround(n.z * 127.0f)), -127, 127));

        // Encode normalized AO [0.48..1.00] -> [0..255] + crisp material ID!
        ov.ao = static_cast<uint8_t>(clampi(static_cast<int>(((a - 0.48f) / 0.52f) * 255.0f + 0.5f), 0, 255));
        if (cls == 0) ov.mat = 0;      // Sunny Golden Yellow figurine body
        else if (cls == 1) ov.mat = 4; // Warm Buttercream belly oval
        else if (cls == 2) ov.mat = 1; // Velvet matte black nose
        else if (cls == 3) ov.mat = 2; // Crisp pure white eye sclera
        else ov.mat = 3;               // Pure solid black pupil

        // Smooth animation region tags (tip-weighted in ClayEngine so zero seams!)
        if (p.z < -0.25f && p.y < 0.05f) {
            ov.part = 4; // curved tail
        } else if (p.y > 0.45f && p.x < -0.04f) {
            ov.part = 2; // left ear
        } else if (p.y > 0.45f && p.x > 0.04f) {
            ov.part = 3; // right ear
        } else {
            ov.part = 0; // solid body & face
        }

        uint32_t newId = static_cast<uint32_t>(outVerts.size());
        outVerts.push_back(ov);
        splitMap.emplace(key, newId);
        return newId;
    };

    for (size_t ti = 0; ti < tris.size(); ++ti) {
        uint8_t c = triCls[ti];
        uint32_t a = getOrMakeVert(tris[ti].a, c);
        uint32_t b = getOrMakeVert(tris[ti].b, c);
        uint32_t d = getOrMakeVert(tris[ti].c, c);
        outTris.push_back({a, b, d});
    }

    // Append TWO true 3D forward-facing spherical button eyes + concentric pure-black pupils!
    // Embedded cleanly into the symmetrized forehead -> PERFECT circles from front, 3/4, side, AND top-down!
    auto appendButtonEye = [&](Vec3 surfCenter, Vec3 fwd, float R) {
        // Embed sphere center cleanly so ALL 360 deg of the white rim clear the snout slope equally (zero bottom clipping!)
        Vec3 c = surfCenter - fwd * (R * 0.12f);
        Vec3 right = normalize(cross(Vec3{0, 1, 0}, fwd));
        Vec3 up = cross(fwd, right);
        constexpr int kSeg = 20; // ultra-round 20-gon circular eye domes!
        constexpr float kZDepth = 0.62f; // sleek plush/vinyl button dome proportion

        auto pushEyeVert = [&](Vec3 pos, Vec3 n, uint8_t mat) -> uint32_t {
            OutVert ov{};
            float py = pos.y + yShift;
            ov.x  = static_cast<int16_t>(clampi(static_cast<int>(std::lround(pos.x * 8192.0f)), -32767, 32767));
            ov.y  = static_cast<int16_t>(clampi(static_cast<int>(std::lround(py    * 8192.0f)), -32767, 32767));
            ov.z  = static_cast<int16_t>(clampi(static_cast<int>(std::lround(pos.z * 8192.0f)), -32767, 32767));
            ov.nx = static_cast<int8_t>(clampi(static_cast<int>(std::lround(n.x * 127.0f)), -127, 127));
            ov.ny = static_cast<int8_t>(clampi(static_cast<int>(std::lround(n.y * 127.0f)), -127, 127));
            ov.nz = static_cast<int8_t>(clampi(static_cast<int>(std::lround(n.z * 127.0f)), -127, 127));
            ov.ao = 255;
            ov.mat = mat;
            ov.part = 0;
            uint32_t id = static_cast<uint32_t>(outVerts.size());
            outVerts.push_back(ov);
            return id;
        };

        auto makeRing = [&](float thetaDeg, uint8_t mat, std::vector<uint32_t>& ring) {
            ring.resize(kSeg);
            float th = thetaDeg * PI / 180.0f;
            float st = std::sin(th), ct = std::cos(th);
            for (int k = 0; k < kSeg; ++k) {
                float ph = (2.0f * PI * k) / kSeg;
                Vec3 dir = right * (st * std::cos(ph)) + up * (st * std::sin(ph)) + fwd * (ct * kZDepth);
                Vec3 pos = c + dir * R;
                Vec3 n = normalize(right * (st * std::cos(ph)) + up * (st * std::sin(ph)) + fwd * (ct / kZDepth));
                ring[k] = pushEyeVert(pos, n, mat);
            }
        };

        auto stitchRing = [&](const std::vector<uint32_t>& r0, const std::vector<uint32_t>& r1) {
            for (int k = 0; k < kSeg; ++k) {
                int kn = (k + 1) % kSeg;
                // Outward CCW winding when looking against fwd (+Z)
                outTris.push_back({r0[k], r1[k], r1[kn]});
                outTris.push_back({r0[k], r1[kn], r0[kn]});
            }
        };

        // Pure black concentric pupil (0 deg .. 36 deg -> ~59% radius of eyeball, dead center inside white ring!)
        uint32_t pole = pushEyeVert(c + fwd * (R * kZDepth), fwd, 3);
        std::vector<uint32_t> p1, p2, w0, w1, w2, w3;
        makeRing(18.0f, 3, p1);
        makeRing(36.0f, 3, p2);
        for (int k = 0; k < kSeg; ++k) {
            int kn = (k + 1) % kSeg;
            outTris.push_back({pole, p1[k], p1[kn]});
        }
        stitchRing(p1, p2);

        // Crisp white sclera hemisphere (36 deg -> 128 deg, tucked deep behind sloped forehead with zero seam gaps!)
        makeRing(36.0f, 2, w0);
        makeRing(62.0f, 2, w1);
        makeRing(90.0f, 2, w2);
        makeRing(128.0f, 2, w3);
        stitchRing(w0, w1);
        stitchRing(w1, w2);
        stitchRing(w2, w3);
    };

    appendButtonEye(cal.eyeR, cal.eyeRN, cal.eyeRr);
    appendButtonEye(cal.eyeL, cal.eyeLN, cal.eyeLr);

    std::printf("Final split-seam + 3D button eyes mesh: %zu verts, %zu tris (flash ~%.1f KB)\n",
                outVerts.size(), outTris.size(),
                (outVerts.size() * 12.0 + outTris.size() * 6.0) / 1024.0);

    // Emit compact 12-byte aligned dog_mesh.h
    std::ofstream hf(argv[2]);
    hf << "#pragma once\n#include <cstdint>\n\nnamespace dog_mesh {\n\n";
    hf << "constexpr float kPosScale = 1.0f / 8192.0f;\n";
    hf << "constexpr float kEyeCenterY = " << (cal.eyeR.y + yShift) << "f;\n";
    hf << "struct alignas(4) PackedVert {\n"
          "    int16_t x, y, z;\n"
          "    int8_t nx, ny, nz;\n"
          "    uint8_t ao;\n"
          "    uint8_t mat;\n"
          "    uint8_t part;\n"
          "};\n"
          "struct TriIdx { uint16_t a, b, c; };\n\n";
    hf << "constexpr int kVertCount = " << outVerts.size() << ";\n";
    hf << "constexpr int kTriCount = " << outTris.size() << ";\n\n";
    hf << "inline constexpr PackedVert kVerts[kVertCount] = {\n";
    for (const auto& v : outVerts) {
        hf << "    {" << v.x << "," << v.y << "," << v.z << ","
           << static_cast<int>(v.nx) << "," << static_cast<int>(v.ny) << "," << static_cast<int>(v.nz) << ","
           << static_cast<int>(v.ao) << "," << static_cast<int>(v.mat) << "," << static_cast<int>(v.part) << "},\n";
    }
    hf << "};\n\ninline constexpr TriIdx kTris[kTriCount] = {\n";
    for (const auto& t : outTris) {
        hf << "    {" << t.a << "," << t.b << "," << t.c << "},\n";
    }
    hf << "};\n\n} // namespace dog_mesh\n";
    hf.close();

    // Render 4-view preview + optional 6-angle zoomed face check!
    renderClayPreview(outVerts, outTris, argv[3], (argc >= 6) ? argv[5] : nullptr);
    std::printf("Wrote %s and preview %s\n", argv[2], argv[3]);
    return 0;
}
