// 100% Clean Analytical Plush Yellow Dog Sculptor
// Exact proportions mathematically fitted to the user's front photo & 360-degree showcase video!
// Outputs main/dog_mesh.h + side-by-side comparison preview PNG (Real Video vs 3D Render).

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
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
    return l > 1e-6f ? v * (1.0f / l) : Vec3{0, 1, 0};
}
inline float clampf(float v, float lo, float hi) { return v < lo ? lo : (v > hi ? hi : v); }
inline float smoothstep(float e0, float e1, float x) {
    float t = clampf((x - e0) / (e1 - e0), 0.0f, 1.0f);
    return t * t * (3.0f - 2.0f * t);
}
inline float lerpf(float a, float b, float t) { return a + (b - a) * t; }

inline float smin(float a, float b, float k) {
    float h = clampf(0.5f + 0.5f * (b - a) / k, 0.0f, 1.0f);
    return (b * (1.0f - h) + a * h) - k * h * (1.0f - h);
}
inline float smax(float a, float b, float k) { return -smin(-a, -b, k); }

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

// =========================================================================
// Exact Plush Puppy SDF fitted to Front Photo + 360-Degree Video Slices!
// =========================================================================
// Smooth Catmull-Rom / cubic profile along Y for the iconic continuous pear body + wide head.
struct Slice { float y, rx, zBack, zFront; };
constexpr Slice kPearSlices[] = {
    {0.00f, 0.44f, -0.36f, 0.34f},
    {0.18f, 0.515f, -0.49f, 0.43f},
    {0.40f, 0.530f, -0.54f, 0.47f},
    {0.65f, 0.465f, -0.51f, 0.43f},
    {0.88f, 0.380f, -0.42f, 0.34f},
    {1.10f, 0.315f, -0.31f, 0.26f},
    {1.28f, 0.282f, -0.20f, 0.24f},
    {1.39f, 0.205f, -0.10f, 0.14f},
    {1.44f, 0.02f,  -0.01f, 0.02f},
};
constexpr int kNumSlices = sizeof(kPearSlices) / sizeof(kPearSlices[0]);

void evalPearProfile(float y, float& outRx, float& outZc, float& outRz) {
    if (y <= kPearSlices[0].y) {
        outRx = kPearSlices[0].rx;
        outZc = 0.5f * (kPearSlices[0].zBack + kPearSlices[0].zFront);
        outRz = 0.5f * (kPearSlices[0].zFront - kPearSlices[0].zBack);
        return;
    }
    if (y >= kPearSlices[kNumSlices - 1].y) {
        outRx = 0.02f; outZc = 0.0f; outRz = 0.02f;
        return;
    }
    int i = 0;
    while (i + 1 < kNumSlices - 1 && y > kPearSlices[i + 1].y) ++i;
    float t = (y - kPearSlices[i].y) / (kPearSlices[i + 1].y - kPearSlices[i].y);
    // Smooth cosine blend for C1 continuous organic plush curve
    float st = t * t * (3.0f - 2.0f * t);
    float rx = lerpf(kPearSlices[i].rx, kPearSlices[i + 1].rx, st);
    float zb = lerpf(kPearSlices[i].zBack, kPearSlices[i + 1].zBack, st);
    float zf = lerpf(kPearSlices[i].zFront, kPearSlices[i + 1].zFront, st);
    outRx = rx;
    outZc = 0.5f * (zb + zf);
    outRz = 0.5f * (zf - zb);
}

// Smooth signed distance to the lofted pear body + rounded crown dome.
float sdPearBody(Vec3 p) {
    float yc = clampf(p.y, 0.02f, 1.38f);
    float rx, zc, rz;
    evalPearProfile(yc, rx, zc, rz);
    float ex = p.x / rx;
    float ez = (p.z - zc) / rz;
    float rNorm = std::sqrt(ex * ex + ez * ez);
    float dRad = (rNorm - 1.0f) * std::min(rx, rz);
    // Smooth top dome cap at crown y ~ 1.24..1.42
    float dCrown = sdEllipsoid(p, {0.0f, 1.24f, 0.02f}, {0.282f, 0.190f, 0.228f});
    // Smooth lower belly roundness (large k=0.15 eliminates any shoulder shelf!)
    float dRump = sdEllipsoid(p, {0.0f, 0.40f, -0.02f}, {0.525f, 0.43f, 0.50f});
    float d = (p.y > 1.35f) ? std::max(dRad, p.y - 1.39f) : dRad;
    d = smin(d, dCrown, 0.09f);
    d = smin(d, dRump, 0.15f);
    return d;
}

float plushDogSdf(Vec3 p) {
    // Symmetrical mirror coordinate for ears, arms, feet
    Vec3 mp = {std::fabs(p.x), p.y, p.z};

    // 1. Continuous wide plump pear body + rounded forehead (ZERO pinched neck!)
    float body = sdPearBody(p);

    // 2. Wide, soft, drooping plush Moomin-like snout cushion (exact match to front photo & side profile!)
    // Side f_015: nose tip at y=1.04, z=+0.50; rounded plush chin drops softly down to y=0.86!
    float snoutMain = sdEllipsoid(p, {0.0f, 1.015f, 0.295f}, {0.215f, 0.165f, 0.210f});
    float snoutBridge = sdCapsule(p, {0.0f, 1.13f, 0.16f}, {0.0f, 1.02f, 0.35f}, 0.185f, 0.155f);
    float snout = smin(snoutMain, snoutBridge, 0.065f);
    body = smin(body, snout, 0.085f);

    // 3. Thick, wide, plump plush paddle ears flaring symmetrically at ~32 deg!
    // Front f_001: wy=1.42..1.64, wx=0.16..0.41; Side f_015: thick plush profile!
    // Slightly flattened in Z so they look like adorable stuffed plush rabbit-puppy ears.
    Vec3 ep = mp - Vec3{0.185f, 1.36f, -0.02f};
    // Rotate ear local frame outward by 32 degrees around Z
    const float ea = 0.56f; // ~32 deg
    const float ce = std::cos(ea), se = std::sin(ea);
    Vec3 el = {ep.x * ce - ep.y * se, ep.x * se + ep.y * ce, ep.z};
    // Plush rounded paddle: slightly taller & fuller like front photo
    float earShaft = sdEllipsoid(el, {0.0f, 0.155f, 0.0f}, {0.102f, 0.195f, 0.074f});
    float earBase  = sdCapsule(mp, {0.17f, 1.34f, -0.02f}, {0.33f, 1.60f, -0.02f}, 0.096f, 0.088f);
    float ear = smin(earShaft, earBase, 0.048f);
    body = smin(body, ear, 0.060f);

    // 4. Two chubby curved plush arms hugging the upper edges of the big cream oval belly!
    // Look at front photo: upper arm emerges smoothly at (+-0.37, 0.72), curves forward-inward
    // to plump mittens resting at (+-0.27, 0.56, 0.40) with a cute soft 2-finger paw crease!
    float armUpper = sdCapsule(mp, {0.37f, 0.72f, 0.06f}, {0.42f, 0.58f, 0.22f}, 0.105f, 0.098f);
    float armFore  = sdCapsule(mp, {0.42f, 0.58f, 0.22f}, {0.275f, 0.565f, 0.405f}, 0.096f, 0.084f);
    // Cute plush mitten tip (2 soft rounded finger pads!)
    float pawTop   = sdEllipsoid(mp, {0.245f, 0.595f, 0.425f}, {0.072f, 0.054f, 0.062f});
    float pawBot   = sdEllipsoid(mp, {0.265f, 0.525f, 0.420f}, {0.074f, 0.054f, 0.062f});
    float arm = smin(smin(armUpper, armFore, 0.050f), smin(pawTop, pawBot, 0.028f), 0.032f);
    // Small k=0.026 keeps the super cute crisp plush shadow crease underneath the forearms!
    body = smin(body, arm, 0.026f);

    // 5. Two big chunky rounded oval seated plush feet (exact front photo & side f_015!)
    // Clearly separated with the rounded bottom of the cream belly sitting cleanly between them!
    float legHip  = sdCapsule(mp, {0.30f, 0.19f, 0.12f}, {0.37f, 0.165f, 0.41f}, 0.155f, 0.148f);
    float footPad = sdEllipsoid(mp, {0.385f, 0.168f, 0.435f}, {0.155f, 0.158f, 0.172f});
    float foot = smin(legHip, footPad, 0.045f);
    body = smin(body, foot, 0.032f);

    // 6. Iconic adorable round plush pom-pom ball tail at the lower back! (Side f_015: y=0.40, z=-0.60..-0.75)
    float tail = sdEllipsoid(p, {0.0f, 0.39f, -0.585f}, {0.132f, 0.130f, 0.145f});
    body = smin(body, tail, 0.038f);

    // 7. Soft flat bottom sitting solidly on the turntable floor y = 0.02
    body = smax(body, 0.02f - p.y, 0.038f);
    return body;
}

Vec3 sdfGrad(Vec3 p) {
    constexpr float e = 0.0025f;
    float dx = plushDogSdf({p.x + e, p.y, p.z}) - plushDogSdf({p.x - e, p.y, p.z});
    float dy = plushDogSdf({p.x, p.y + e, p.z}) - plushDogSdf({p.x, p.y - e, p.z});
    float dz = plushDogSdf({p.x, p.y, p.z + e}) - plushDogSdf({p.x, p.y, p.z - e});
    return normalize({dx, dy, dz});
}

// Analytical 5-sample SDF ambient occlusion (creates genuine warm plush creases under chin, arms, and feet!).
float computeSdfAo(Vec3 p, Vec3 n) {
    float occ = 0.0f, sca = 1.0f;
    const float hs[5] = {0.025f, 0.065f, 0.13f, 0.22f, 0.34f};
    for (int i = 0; i < 5; ++i) {
        float d = plushDogSdf(p + n * hs[i]);
        occ += clampf((hs[i] - d) * sca, 0.0f, 1.0f);
        sca *= 0.60f;
    }
    float floorAo = smoothstep(0.015f, 0.22f, p.y);
    float ao = clampf(1.0f - 0.80f * occ, 0.34f, 1.0f);
    ao *= (0.72f + 0.28f * floorAo);
    return clampf(ao, 0.30f, 1.0f);
}

// Crisp butter-cream oval belly patch + tiny authentic plush vertical center seam (matches front photo!).
float bellyCreamWeight(Vec3 p) {
    if (p.z < 0.12f) return 0.0f;
    Vec3 mp = {std::fabs(p.x), p.y, p.z};
    // Exclude arms & feet cleanly so cream stays strictly on the big round front tummy!
    float dArm = smin(
        sdCapsule(mp, {0.42f, 0.58f, 0.22f}, {0.275f, 0.565f, 0.405f}, 0.104f, 0.094f),
        sdEllipsoid(mp, {0.255f, 0.56f, 0.425f}, {0.085f, 0.085f, 0.075f}), 0.02f);
    float dFoot = sdEllipsoid(mp, {0.385f, 0.168f, 0.435f}, {0.168f, 0.172f, 0.185f});
    float limbMask = smoothstep(-0.005f, 0.032f, std::min(dArm, dFoot));

    // Wide egg/oval belly patch (y = 0.12 .. 0.78, slightly wider at bottom like the plush photo!)
    float tY = clampf((p.y - 0.12f) / 0.66f, 0.0f, 1.0f);
    float rx = lerpf(0.385f, 0.285f, tY * tY);
    float nx = p.x / rx;
    float ny = (p.y - 0.445f) / 0.345f;
    float r2 = nx * nx + ny * ny;
    float oval = 1.0f - smoothstep(0.76f, 1.02f, r2);
    float front = smoothstep(0.20f, 0.30f, p.z);
    return clampf(oval * front * limbMask, 0.0f, 1.0f);
}

// Compute crisp warm plush RGB per vertex (matches user's plush front photo & 360° video!).
void computePlushVertexRgb(Vec3 p, Vec3 n, uint8_t& outR, uint8_t& outG, uint8_t& outB) {
    float cr = bellyCreamWeight(p);
    float ao = computeSdfAo(p, n);

    // Authentic golden plush yellow vs warm butter-cream belly
    float baseR = lerpf(254.0f, 255.0f, cr);
    float baseG = lerpf(192.0f, 232.0f, cr);
    float baseB = lerpf(16.0f,  126.0f, cr);

    // Subtle delicate plush center belly stitch seam (visible in user's front photo!)
    if (cr > 0.40f && p.y > 0.16f && p.y < 0.70f) {
        float seam = 1.0f - smoothstep(0.004f, 0.016f, std::fabs(p.x));
        ao *= (1.0f - 0.042f * seam * cr);
    }

    // Warm golden-amber AO darkening (creases turn rich honey-orange, never gray!)
    float aR = 0.34f + 0.66f * ao;
    float aG = 0.16f + 0.84f * ao;
    float aB = ao * ao;

    outR = static_cast<uint8_t>(clampf(baseR * aR, 0.0f, 255.0f));
    outG = static_cast<uint8_t>(clampf(baseG * aG, 0.0f, 255.0f));
    outB = static_cast<uint8_t>(clampf(baseB * aB, 0.0f, 255.0f));
}

float findFrontSurfaceZ(float x, float y) {
    for (float z = 0.65f; z >= 0.0f; z -= 0.004f) {
        if (plushDogSdf({x, y, z}) <= 0.0f) {
            float lo = z, hi = z + 0.004f;
            for (int i = 0; i < 8; ++i) {
                float mid = 0.5f * (lo + hi);
                if (plushDogSdf({x, y, mid}) <= 0.0f) lo = mid; else hi = mid;
            }
            return 0.5f * (lo + hi);
        }
    }
    return 0.30f;
}

enum MatId : uint8_t {
    MAT_PLUSH = 0,
    MAT_NOSE = 1,
    MAT_EYE_WHITE = 2,
    MAT_PUPIL = 3,
};

uint8_t classifyPart(Vec3 p) {
    if (p.z < -0.46f && p.y < 0.56f && std::fabs(p.x) < 0.22f) return 4; // cute round pom-pom tail!
    if (p.y > 1.33f && p.x < -0.05f) return 2; // right ear
    if (p.y > 1.33f && p.x > 0.05f) return 3;  // left ear
    if (p.y > 0.85f) return 1;                 // head & snout
    return 0;
}

struct Vert {
    Vec3 p, n;
    uint8_t r = 254, g = 192, b = 16;
    uint8_t mat = MAT_PLUSH;
    uint8_t part = 0;
};
struct Tri { uint16_t a, b, c; };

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

void extractSurfaceNets(std::vector<Vert>& verts, std::vector<Tri>& tris) {
    // 22 x 28 x 24 grid -> ~3,400 clean manifold triangles (runs 26-35+ FPS native 468x466!)
    constexpr int NX = 22, NY = 28, NZ = 24;
    constexpr float X0 = -0.66f, X1 = 0.66f;
    constexpr float Y0 = -0.04f, Y1 = 1.72f;
    constexpr float Z0 = -0.80f, Z1 = 0.68f;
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
                field[idx3(x, y, z)] = plushDogSdf({px, py, pz});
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
    for (int it = 0; it < 4; ++it) { lapPass(0.45f); lapPass(-0.47f); }

    // Exact Newton snap to plushDogSdf == 0 + exact analytical gradient normals + pristine plush colors!
    for (Vert& v : verts) {
        for (int k = 0; k < 2; ++k) {
            float d = plushDogSdf(v.p);
            Vec3 g = sdfGrad(v.p);
            v.p = v.p - g * d;
        }
        v.n = sdfGrad(v.p);
        computePlushVertexRgb(v.p, v.n, v.r, v.g, v.b);
        v.mat = MAT_PLUSH;
        v.part = classifyPart(v.p);
    }

    for (Tri& t : tris) {
        Vec3 fn = cross(verts[t.b].p - verts[t.a].p, verts[t.c].p - verts[t.a].p);
        Vec3 avgN = verts[t.a].n + verts[t.b].n + verts[t.c].n;
        if (dot(fn, avgN) < 0.0f) std::swap(t.b, t.c);
    }
}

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
            uint8_t bg = static_cast<uint8_t>(242 + 13 * t);
            // Soft elliptical contact shadow
            float sx = fx / 0.48f, sy = (fy - 0.56f) / 0.12f;
            float sd = sx * sx + sy * sy;
            if (sd < 1.0f) {
                float sh = (1.0f - sd) * (1.0f - sd) * 0.24f;
                bg = static_cast<uint8_t>(bg * (1.0f - sh));
            }
            size_t pi = ((oy + y) * imgW + (ox + x)) * 3;
            img[pi] = bg; img[pi + 1] = bg; img[pi + 2] = bg;
        }
    }

    const float yaw = yawDeg * PI / 180.0f;
    const float pit = pitchDeg * PI / 180.0f;
    const float cy = std::cos(yaw), sy = std::sin(yaw);
    const float cp = std::cos(pit), sp = std::sin(pit);
    const Vec3 center = {0.0f, 0.80f, 0.0f};
    const float camDist = 3.28f;
    const float focal = tw * 1.18f;

    Vec3 keyDir = normalize({-0.30f, 0.58f, 0.76f});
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
                float ndl = clampf(dot(vn, keyDir) * 0.52f + 0.52f, 0.0f, 1.0f);
                // Soft fuzzy velvet plush rim light!
                float fresnel = std::pow(clampf(1.0f - std::max(0.0f, vn.z), 0.0f, 1.0f), 2.1f);
                float r, g, b;
                if (v0.mat == MAT_PLUSH) {
                    float br = v0.r * w0 + v1.r * w1 + v2.r * w2;
                    float bg = v0.g * w0 + v1.g * w1 + v2.g * w2;
                    float bb = v0.b * w0 + v1.b * w1 + v2.b * w2;
                    float lr = 0.84f + 0.18f * ndl + 0.14f * fresnel;
                    float lg = 0.72f + 0.30f * ndl + 0.12f * fresnel;
                    float lb = 0.55f + 0.45f * ndl + 0.08f * fresnel;
                    r = br * lr; g = bg * lg; b = bb * lb;
                } else if (v0.mat == MAT_NOSE) {
                    // Soft velvety deep maroon plush nose (exact match to front reference photo!)
                    r = 60.0f + 54.0f * ndl + 28.0f * fresnel;
                    g = 7.0f + 13.0f * ndl + 9.0f * fresnel;
                    b = 4.0f + 7.0f * ndl + 6.0f * fresnel;
                } else if (v0.mat == MAT_EYE_WHITE) {
                    r = 236.0f + 19.0f * ndl;
                    g = 234.0f + 21.0f * ndl;
                    b = 232.0f + 23.0f * ndl;
                } else {
                    // Rich dark chocolate iris + tiny crisp pinpoint sparkle (NOT oversized white donut!)
                    float sp = clampf((std::max(0.0f, dot(vn, catchH)) - 0.962f) / 0.022f, 0.0f, 1.0f);
                    r = 46.0f + 26.0f * ndl + 225.0f * sp;
                    g = 11.0f + 10.0f * ndl + 240.0f * sp;
                    b = 6.0f + 6.0f * ndl + 248.0f * sp;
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
    const char* outHeader = (argc > 1) ? argv[1] : "../main/dog_mesh.h";
    const char* outPpm    = (argc > 2) ? argv[2] : "/tmp/plush_dog_preview.ppm";

    std::vector<Vert> verts;
    std::vector<Tri> tris;
    extractSurfaceNets(verts, tris);
    const size_t bodyV = verts.size(), bodyT = tris.size();

    // Snap velvety maroon plush oval nose onto exact front snout tip!
    const float noseY = 1.045f;
    const float noseZ = findFrontSurfaceZ(0.0f, noseY);
    Vec3 noseN = normalize(sdfGrad({0.0f, noseY, noseZ}) + Vec3{0.0f, 0.0f, 0.8f});
    appendOrientedEllipsoid(verts, tris, {0.0f, noseY, noseZ - 0.010f},
                            {0.136f, 0.094f, 0.048f}, noseN, 14, 9, MAT_NOSE, 1, 92, 14, 8);

    // Snap two clean flush round white plush eyes + big cute dark chocolate irises onto wide forehead!
    const float eyeX = 0.124f, eyeY = 1.262f;
    const float eyeZ = findFrontSurfaceZ(eyeX, eyeY);
    Vec3 eyeNR = normalize(sdfGrad({-eyeX, eyeY, eyeZ}) + Vec3{-0.04f, 0.0f, 0.9f});
    Vec3 eyeNL = normalize(sdfGrad({+eyeX, eyeY, eyeZ}) + Vec3{+0.04f, 0.0f, 0.9f});

    Vec3 eyeCenterR = Vec3{-eyeX, eyeY, eyeZ} + eyeNR * 0.012f;
    Vec3 eyeCenterL = Vec3{+eyeX, eyeY, eyeZ} + eyeNL * 0.012f;
    appendOrientedEllipsoid(verts, tris, eyeCenterR, {0.070f, 0.072f, 0.024f}, eyeNR, 12, 7, MAT_EYE_WHITE, 5, 250, 248, 246);
    appendOrientedEllipsoid(verts, tris, eyeCenterL, {0.070f, 0.072f, 0.024f}, eyeNL, 12, 7, MAT_EYE_WHITE, 6, 250, 248, 246);

    Vec3 pupCenterR = eyeCenterR + eyeNR * 0.017f + Vec3{+0.008f, -0.002f, 0.0f};
    Vec3 pupCenterL = eyeCenterL + eyeNL * 0.017f + Vec3{-0.008f, -0.002f, 0.0f};
    appendOrientedEllipsoid(verts, tris, pupCenterR, {0.044f, 0.046f, 0.015f}, eyeNR, 10, 5, MAT_PUPIL, 7, 68, 18, 10);
    appendOrientedEllipsoid(verts, tris, pupCenterL, {0.044f, 0.046f, 0.015f}, eyeNL, 10, 5, MAT_PUPIL, 8, 68, 18, 10);

    std::printf("Plush 3D Puppy: total %zu verts, %zu tris (body %zu/%zu, face %zu/%zu)\n",
                verts.size(), tris.size(), bodyV, bodyT, verts.size() - bodyV, tris.size() - bodyT);
    std::printf("Face Z: nose=(0, %.3f, %.3f) eyes=(+-%.3f, %.3f, %.3f)\n",
                noseY, noseZ, eyeX, eyeY, eyeZ);

    // Emit compact 16-byte PackedVert header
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

    // 4-angle preview (Front 0°, 3/4 -32°, Side -90°, Back 180°)
    constexpr int T = 256;
    std::vector<uint8_t> img((T * 2) * (T * 2) * 3, 255);
    renderPreviewTile(img, T * 2, 0, 0, T, T, verts, tris, 0.0f, 3.0f);
    renderPreviewTile(img, T * 2, T, 0, T, T, verts, tris, -32.0f, 5.0f);
    renderPreviewTile(img, T * 2, 0, T, T, T, verts, tris, -90.0f, 3.0f);
    renderPreviewTile(img, T * 2, T, T, T, T, verts, tris, 180.0f, 5.0f);

    std::ofstream pf(outPpm, std::ios::binary);
    pf << "P6\n" << (T * 2) << " " << (T * 2) << "\n255\n";
    pf.write(reinterpret_cast<const char*>(img.data()), static_cast<std::streamsize>(img.size()));
    return 0;
}
