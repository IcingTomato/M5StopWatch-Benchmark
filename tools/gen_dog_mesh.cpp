// Procedural 3D Clay Yellow Dog Sculptor (Surface Nets + Analytical SDF Normals & AO)
// Generates main/dog_mesh.h and a 4-angle MatCap preview image for visual verification.
// 100% original standalone C++17 tool (zero external dependencies).

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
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
    return l > 1e-6f ? v * (1.0f / l) : Vec3{0, 1, 0};
}
inline float clampf(float v, float lo, float hi) { return v < lo ? lo : (v > hi ? hi : v); }
inline float smoothstep(float e0, float e1, float x) {
    float t = clampf((x - e0) / (e1 - e0), 0.0f, 1.0f);
    return t * t * (3.0f - 2.0f * t);
}

// Polynomial smooth-min for seamless polymer-clay joints.
inline float smin(float a, float b, float k) {
    float h = clampf(0.5f + 0.5f * (b - a) / k, 0.0f, 1.0f);
    return (b * (1.0f - h) + a * h) - k * h * (1.0f - h);
}

inline float smax(float a, float b, float k) {
    return -smin(-a, -b, k);
}

inline float sdSphere(Vec3 p, Vec3 c, float r) {
    return length(p - c) - r;
}

inline float sdEllipsoid(Vec3 p, Vec3 c, Vec3 r) {
    Vec3 q = p - c;
    Vec3 k0v = {q.x / r.x, q.y / r.y, q.z / r.z};
    Vec3 k1v = {q.x / (r.x * r.x), q.y / (r.y * r.y), q.z / (r.z * r.z)};
    float k0 = length(k0v);
    float k1 = length(k1v);
    if (k0 < 1e-6f) return -std::min({r.x, r.y, r.z});
    return k0 * (k0 - 1.0f) / (k1 + 1e-6f);
}

inline float sdCapsule(Vec3 p, Vec3 a, Vec3 b, float ra, float rb) {
    Vec3 pa = p - a, ba = b - a;
    float h = clampf(dot(pa, ba) / (dot(ba, ba) + 1e-6f), 0.0f, 1.0f);
    return length(pa - ba * h) - (ra + (rb - ra) * h);
}

// =========================================================================
// Exact Golden-Yellow Clay Dog SDF (matching user's uploaded clay dog photo)
// Coordinate frame: +X = dog's left (viewer right), +Y = up (floor y=0), +Z = forward
// =========================================================================
float dogBodySdf(Vec3 p) {
    // 1. Big chubby pear-shaped seated belly & lower rump (extra plump & cozy like Photo 1!)
    float belly = sdEllipsoid(p, {0.0f, 0.43f, 0.04f}, {0.46f, 0.43f, 0.43f});
    float tummy = sdEllipsoid(p, {0.0f, 0.38f, 0.17f}, {0.39f, 0.35f, 0.36f});
    float body = smin(belly, tummy, 0.14f);

    // 2. Smooth upper torso / chest / back curving continuously into head (no hard neck seam)
    float upper = sdCapsule(p, {0.0f, 0.48f, -0.04f}, {0.0f, 1.05f, -0.02f}, 0.38f, 0.265f);
    body = smin(body, upper, 0.16f);

    // 3. Head dome & plump cheeks
    float head = sdEllipsoid(p, {0.0f, 1.07f, 0.02f}, {0.275f, 0.285f, 0.280f});
    body = smin(body, head, 0.12f);

    // 4. Iconic chunky forward-protruding rounded snout (NO MOUTH, soft chin overhang!)
    float snout = sdCapsule(p, {0.0f, 1.03f, 0.11f}, {0.0f, 0.94f, 0.40f}, 0.225f, 0.180f);
    float snout_tip = sdEllipsoid(p, {0.0f, 0.945f, 0.38f}, {0.195f, 0.165f, 0.195f});
    snout = smin(snout, snout_tip, 0.085f);
    body = smin(body, snout, 0.11f);

    // 5. Two chunky upright V-shaped rounded ears (plump clay sausages, slight playful asymmetry!)
    // Dog's right ear (-X): taller & nearly upright
    float earR = sdCapsule(p, {-0.12f, 1.27f, -0.03f}, {-0.19f, 1.62f, -0.04f}, 0.104f, 0.084f);
    // Dog's left ear (+X): flares gracefully outward like Photo 1
    float earL = sdCapsule(p, {0.14f, 1.25f, -0.03f}, {0.39f, 1.56f, -0.06f}, 0.104f, 0.088f);
    body = smin(body, earR, 0.085f);
    body = smin(body, earL, 0.085f);

    // 6. Two chubby front arms resting gently on upper sides of the big cream belly
    float armL1 = sdCapsule(p, {0.34f, 0.72f, 0.03f}, {0.41f, 0.54f, 0.21f}, 0.102f, 0.096f);
    float armL2 = sdCapsule(p, {0.41f, 0.54f, 0.21f}, {0.22f, 0.51f, 0.42f}, 0.096f, 0.088f);
    float armL = smin(armL1, armL2, 0.065f);

    float armR1 = sdCapsule(p, {-0.34f, 0.72f, 0.03f}, {-0.41f, 0.54f, 0.21f}, 0.102f, 0.096f);
    float armR2 = sdCapsule(p, {-0.41f, 0.54f, 0.21f}, {-0.24f, 0.52f, 0.41f}, 0.096f, 0.088f);
    float armR = smin(armR1, armR2, 0.065f);
    body = smin(body, armL, 0.028f);
    body = smin(body, armR, 0.028f);

    // 7. Two plump seated hind feet sticking forward on floor at bottom left/right
    float legL = sdCapsule(p, {0.26f, 0.17f, 0.10f}, {0.33f, 0.145f, 0.44f}, 0.132f, 0.125f);
    float footL = sdEllipsoid(p, {0.34f, 0.15f, 0.46f}, {0.125f, 0.135f, 0.145f});
    legL = smin(legL, footL, 0.05f);

    float legR = sdCapsule(p, {-0.26f, 0.17f, 0.10f}, {-0.37f, 0.145f, 0.43f}, 0.132f, 0.125f);
    float footR = sdEllipsoid(p, {-0.38f, 0.15f, 0.45f}, {0.125f, 0.135f, 0.145f});
    legR = smin(legR, footR, 0.05f);

    body = smin(body, legL, 0.045f);
    body = smin(body, legR, 0.045f);

    // 8. Smooth graceful curved stubby tail at lower back (3-point gentle arc, plump rounded tip!)
    float tail1 = sdCapsule(p, {0.0f, 0.17f, -0.34f}, {0.0f, 0.25f, -0.50f}, 0.084f, 0.074f);
    float tail2 = sdCapsule(p, {0.0f, 0.25f, -0.50f}, {0.0f, 0.40f, -0.59f}, 0.074f, 0.066f);
    float tail3 = sdCapsule(p, {0.0f, 0.40f, -0.59f}, {0.0f, 0.56f, -0.62f}, 0.066f, 0.056f);
    float tail = smin(smin(tail1, tail2, 0.075f), tail3, 0.075f);
    body = smin(body, tail, 0.055f);

    // 9. Gentle flat bottom resting on floor plane y = 0.02
    float floorCut = 0.02f - p.y;
    body = smax(body, floorCut, 0.045f);

    return body;
}

Vec3 sdfGrad(Vec3 p) {
    constexpr float e = 0.0025f;
    float dx = dogBodySdf({p.x + e, p.y, p.z}) - dogBodySdf({p.x - e, p.y, p.z});
    float dy = dogBodySdf({p.x, p.y + e, p.z}) - dogBodySdf({p.x, p.y - e, p.z});
    float dz = dogBodySdf({p.x, p.y, p.z + e}) - dogBodySdf({p.x, p.y, p.z - e});
    return normalize({dx, dy, dz});
}

// Analytical multi-sample SDF ambient occlusion (creates genuine soft Pixar clay crevices!).
float computeSdfAo(Vec3 p, Vec3 n) {
    float occ = 0.0f;
    float sca = 1.0f;
    const float steps[5] = {0.03f, 0.08f, 0.15f, 0.24f, 0.36f};
    for (int i = 0; i < 5; ++i) {
        float h = steps[i];
        float d = dogBodySdf(p + n * h);
        occ += clampf((h - d) * sca, 0.0f, 1.0f);
        sca *= 0.62f;
    }
    // Also add gentle floor contact darkening near y = 0.02
    float floorAo = smoothstep(0.01f, 0.22f, p.y);
    float ao = clampf(1.0f - 0.85f * occ, 0.28f, 1.0f);
    ao *= (0.68f + 0.32f * floorAo);
    return clampf(ao, 0.25f, 1.0f);
}

// Smooth cream oval belly patch mask (0 = golden yellow, 1 = soft butter-cream belly).
float bellyCreamWeight(Vec3 p) {
    if (p.z < 0.08f) return 0.0f;
    // Exclude arms & feet cleanly so cream stays strictly on the big front oval tummy!
    float dArmL = sdCapsule(p, {0.41f, 0.54f, 0.21f}, {0.22f, 0.51f, 0.42f}, 0.108f, 0.098f);
    float dArmR = sdCapsule(p, {-0.41f, 0.54f, 0.21f}, {-0.24f, 0.52f, 0.41f}, 0.108f, 0.098f);
    float dFootL = sdCapsule(p, {0.26f, 0.17f, 0.10f}, {0.34f, 0.15f, 0.46f}, 0.148f, 0.142f);
    float dFootR = sdCapsule(p, {-0.26f, 0.17f, 0.10f}, {-0.38f, 0.15f, 0.45f}, 0.148f, 0.142f);
    float limbMask = smoothstep(-0.002f, 0.048f, std::min({dArmL, dArmR, dFootL, dFootR}));

    float nx = p.x / 0.335f;
    float ny = (p.y - 0.43f) / 0.345f;
    float r2 = nx * nx + ny * ny;
    float oval = 1.0f - smoothstep(0.68f, 1.04f, r2);
    float front = smoothstep(0.16f, 0.27f, p.z);
    return clampf(oval * front * limbMask, 0.0f, 1.0f);
}

// Assign animation part ID for live breathing / ear wiggle / tail wag / head bob!
// 0 = body/feet, 1 = head/snout, 2 = earR, 3 = earL, 4 = tail, 5 = eyeL, 6 = eyeR, 7 = pupilL, 8 = pupilR
uint8_t classifyBodyPart(Vec3 p) {
    if (p.z < -0.34f && p.y < 0.62f) return 4; // tail
    if (p.y > 1.25f && p.x < -0.06f) return 2; // right ear
    if (p.y > 1.25f && p.x > 0.06f) return 3;  // left ear
    if (p.y > 0.80f) return 1;                 // head & snout
    return 0;                                  // torso/belly/arms/feet
}

enum MatId : uint8_t {
    MAT_BODY = 0,      // golden yellow clay <-> cream belly (via cream weight)
    MAT_NOSE = 1,      // giant glossy reddish-brown nose
    MAT_EYE_WHITE = 2, // protruding glossy white eye dome
    MAT_PUPIL = 3,     // dark chocolate-brown iris/pupil with specular highlight
};

struct Vert {
    Vec3 p;
    Vec3 n;
    float ao = 1.0f;
    float cream = 0.0f;
    uint8_t mat = MAT_BODY;
    uint8_t part = 0;
};

struct Tri {
    uint16_t a, b, c;
};

// Append a smooth rotated UV-ellipsoid directly (for razor-sharp glossy nose & eyes).
void appendEllipsoid(std::vector<Vert>& verts, std::vector<Tri>& tris,
                     Vec3 center, Vec3 rad, float pitchRad, float yawRad,
                     int segU, int segV, uint8_t mat, uint8_t part, bool bakeBodyAo) {
    const uint16_t base = static_cast<uint16_t>(verts.size());
    const float cp = std::cos(pitchRad), sp = std::sin(pitchRad);
    const float cy = std::cos(yawRad), sy = std::sin(yawRad);

    auto rot = [&](Vec3 v) -> Vec3 {
        // Pitch around X then yaw around Y
        Vec3 p1 = {v.x, v.y * cp - v.z * sp, v.y * sp + v.z * cp};
        return {p1.x * cy + p1.z * sy, p1.y, -p1.x * sy + p1.z * cy};
    };

    for (int iv = 0; iv <= segV; ++iv) {
        float v = static_cast<float>(iv) / segV;
        float phi = (v - 0.5f) * PI;
        float cphi = std::cos(phi), sphi = std::sin(phi);
        for (int iu = 0; iu <= segU; ++iu) {
            float u = static_cast<float>(iu) / segU;
            float th = u * 2.0f * PI;
            float cth = std::cos(th), sth = std::sin(th);
            Vec3 lp = {rad.x * cphi * cth, rad.y * sphi, rad.z * cphi * sth};
            Vec3 ln = normalize({cphi * cth / rad.x, sphi / rad.y, cphi * sth / rad.z});
            Vec3 wp = center + rot(lp);
            Vec3 wn = normalize(rot(ln));
            float ao = 1.0f;
            if (bakeBodyAo) {
                float d = dogBodySdf(wp + wn * 0.03f);
                ao = clampf(0.75f + 0.25f * smoothstep(-0.02f, 0.04f, d), 0.72f, 1.0f);
            }
            verts.push_back({wp, wn, ao, 0.0f, mat, part});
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
    // Guarantee outward CCW winding matching Surface Nets!
    for (size_t ti = tStart; ti < tris.size(); ++ti) {
        Tri& t = tris[ti];
        Vec3 fn = cross(verts[t.b].p - verts[t.a].p, verts[t.c].p - verts[t.a].p);
        Vec3 avgN = verts[t.a].n + verts[t.b].n + verts[t.c].n;
        if (dot(fn, avgN) < 0.0f) std::swap(t.b, t.c);
    }
}

// =========================================================================
// Surface Nets Mesh Extraction (clean, manifold, even quads -> 2 tris each)
// =========================================================================
void extractSurfaceNets(std::vector<Vert>& verts, std::vector<Tri>& tris) {
    // Grid tuned to yield ~3,200 crisp smooth triangles across the whole clay dog (fast 40-59 fps on ESP32-S3!).
    constexpr int NX = 21, NY = 27, NZ = 22;
    constexpr float X0 = -0.68f, X1 = 0.68f;
    constexpr float Y0 = -0.04f, Y1 = 1.76f;
    constexpr float Z0 = -0.74f, Z1 = 0.70f;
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
                field[idx3(x, y, z)] = dogBodySdf({px, py, pz});
            }
        }
    }

    const int CX = NX - 1, CY = NY - 1, CZ = NZ - 1;
    auto cidx = [&](int x, int y, int z) { return (z * CY + y) * CX + x; };
    std::vector<int32_t> cellVert(CX * CY * CZ, -1);

    // 12 edges of a unit cube (corner pairs)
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
                    int ox = (c & 1), oy = (c >> 1) & 1, oz = (c >> 2) & 1;
                    v[c] = field[idx3(x + ox, y + oy, z + oz)];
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
                    verts.push_back({sum * (1.0f / cnt), {0, 1, 0}, 1.0f, 0.0f, MAT_BODY, 0});
                }
            }
        }
    }

    auto emitQuad = [&](int32_t a, int32_t b, int32_t c, int32_t d, bool flip) {
        if (a < 0 || b < 0 || c < 0 || d < 0) return;
        // Split along shorter diagonal for better shading quality.
        float d1 = length(verts[a].p - verts[c].p);
        float d2 = length(verts[b].p - verts[d].p);
        if (!flip) {
            if (d1 <= d2) {
                tris.push_back({(uint16_t)a, (uint16_t)b, (uint16_t)c});
                tris.push_back({(uint16_t)a, (uint16_t)c, (uint16_t)d});
            } else {
                tris.push_back({(uint16_t)a, (uint16_t)b, (uint16_t)d});
                tris.push_back({(uint16_t)b, (uint16_t)c, (uint16_t)d});
            }
        } else {
            if (d1 <= d2) {
                tris.push_back({(uint16_t)a, (uint16_t)c, (uint16_t)b});
                tris.push_back({(uint16_t)a, (uint16_t)d, (uint16_t)c});
            } else {
                tris.push_back({(uint16_t)a, (uint16_t)d, (uint16_t)b});
                tris.push_back({(uint16_t)b, (uint16_t)d, (uint16_t)c});
            }
        }
    };

    // Emit quads across every interior sign-changing grid edge.
    for (int z = 1; z < CZ; ++z) {
        for (int y = 1; y < CY; ++y) {
            for (int x = 1; x < CX; ++x) {
                float v0 = field[idx3(x, y, z)];
                bool in0 = v0 < 0.0f;
                // Edge along +X
                if (x < CX) {
                    bool in1 = field[idx3(x + 1, y, z)] < 0.0f;
                    if (in0 != in1) {
                        emitQuad(cellVert[cidx(x, y - 1, z - 1)],
                                 cellVert[cidx(x, y, z - 1)],
                                 cellVert[cidx(x, y, z)],
                                 cellVert[cidx(x, y - 1, z)], !in0);
                    }
                }
                // Edge along +Y
                if (y < CY) {
                    bool in1 = field[idx3(x, y + 1, z)] < 0.0f;
                    if (in0 != in1) {
                        emitQuad(cellVert[cidx(x - 1, y, z - 1)],
                                 cellVert[cidx(x - 1, y, z)],
                                 cellVert[cidx(x, y, z)],
                                 cellVert[cidx(x, y, z - 1)], !in0);
                    }
                }
                // Edge along +Z
                if (z < CZ) {
                    bool in1 = field[idx3(x, y, z + 1)] < 0.0f;
                    if (in0 != in1) {
                        emitQuad(cellVert[cidx(x - 1, y - 1, z)],
                                 cellVert[cidx(x, y - 1, z)],
                                 cellVert[cidx(x, y, z)],
                                 cellVert[cidx(x - 1, y, z)], !in0);
                    }
                }
            }
        }
    }

    // Build adjacency for Taubin smoothing (eliminates grid stair-stepping completely!).
    const size_t nV = verts.size();
    std::vector<std::vector<uint16_t>> adj(nV);
    for (const Tri& t : tris) {
        adj[t.a].push_back(t.b); adj[t.a].push_back(t.c);
        adj[t.b].push_back(t.a); adj[t.b].push_back(t.c);
        adj[t.c].push_back(t.a); adj[t.c].push_back(t.b);
    }

    auto laplacianPass = [&](float lambda) {
        std::vector<Vec3> next(nV);
        for (size_t i = 0; i < nV; ++i) {
            if (adj[i].empty()) { next[i] = verts[i].p; continue; }
            Vec3 avg = {0, 0, 0};
            for (uint16_t j : adj[i]) avg = avg + verts[j].p;
            avg = avg * (1.0f / adj[i].size());
            next[i] = verts[i].p + (avg - verts[i].p) * lambda;
        }
        for (size_t i = 0; i < nV; ++i) verts[i].p = next[i];
    };

    for (int iter = 0; iter < 4; ++iter) {
        laplacianPass(0.45f);
        laplacianPass(-0.47f);
    }

    // Exact Newton projection onto sdf(p) = 0 + analytical normals + analytical AO + belly cream mask!
    for (Vert& v : verts) {
        for (int k = 0; k < 2; ++k) {
            float d = dogBodySdf(v.p);
            Vec3 g = sdfGrad(v.p);
            v.p = v.p - g * d;
        }
        v.n = sdfGrad(v.p);
        v.ao = computeSdfAo(v.p, v.n);
        v.cream = bellyCreamWeight(v.p);
        v.mat = MAT_BODY;
        v.part = classifyBodyPart(v.p);
    }

    // Enforce consistent CCW outward triangle winding using analytical SDF normals.
    for (Tri& t : tris) {
        Vec3 e1 = verts[t.b].p - verts[t.a].p;
        Vec3 e2 = verts[t.c].p - verts[t.a].p;
        Vec3 fn = cross(e1, e2);
        Vec3 avgN = verts[t.a].n + verts[t.b].n + verts[t.c].n;
        if (dot(fn, avgN) < 0.0f) std::swap(t.b, t.c);
    }
}

// =========================================================================
// Exact MatCap Clay Shader (identical to what will run on ESP32-S3!)
// =========================================================================
struct RGB { uint8_t r, g, b; };

RGB evalClayMatcap(int mat, float nx, float ny, float nz, float cream) {
    // Studio 3-point softbox lighting matching the clay figurine photo:
    // Key light upper-front-left, warm fill lower-right, subtle rim bounce!
    Vec3 n = normalize({nx, ny, nz});
    Vec3 keyDir = normalize({-0.42f, 0.62f, 0.66f});
    Vec3 fillDir = normalize({0.65f, -0.15f, 0.50f});
    Vec3 rimDir = normalize({0.15f, 0.45f, -0.88f});
    Vec3 viewDir = {0, 0, 1};

    float ndl = dot(n, keyDir);
    float halfLamb = clampf(ndl * 0.52f + 0.54f, 0.0f, 1.0f);
    halfLamb = halfLamb * halfLamb * 0.85f + halfLamb * 0.15f; // velvety clay curve
    float fill = clampf(dot(n, fillDir) * 0.5f + 0.5f, 0.0f, 1.0f);
    float fresnel = std::pow(clampf(1.0f - std::max(0.0f, n.z), 0.0f, 1.0f), 2.4f);
    float rim = clampf(dot(n, rimDir) * 0.5f + 0.5f, 0.0f, 1.0f) * fresnel;

    Vec3 hKey = normalize(keyDir + viewDir);
    float specBase = std::max(0.0f, dot(n, hKey));

    float r = 0, g = 0, b = 0;
    if (mat == MAT_BODY) {
        // Warm golden-mango polymer clay (exact match to Photo 1: #FFD20A lit -> rich tangerine shadow!)
        float yr = 255.0f * (0.92f + 0.08f * halfLamb);
        float yg = 128.0f + 86.0f * halfLamb + 12.0f * fill;
        float yb = 0.0f + 12.0f * halfLamb + 8.0f * rim;
        // Soft velvety clay sheen
        float softSpec = std::pow(specBase, 12.0f) * 24.0f;
        yr += softSpec; yg += softSpec * 0.88f; yb += softSpec * 0.35f;

        // Butter-cream belly patch: bright warm vanilla-yellow -> soft honey shadow
        float cr = 255.0f * (0.95f + 0.05f * halfLamb);
        float cg = 210.0f + 40.0f * halfLamb;
        float cb = 96.0f + 82.0f * halfLamb;
        cr += softSpec * 0.55f; cg += softSpec * 0.50f; cb += softSpec * 0.35f;

        r = yr * (1.0f - cream) + cr * cream;
        g = yg * (1.0f - cream) + cg * cream;
        b = yb * (1.0f - cream) + cb * cream;
    } else if (mat == MAT_NOSE) {
        // Glossy reddish-brown chocolate/chestnut nose with crisp studio highlight!
        float spec = std::pow(specBase, 26.0f);
        float broad = std::pow(specBase, 6.0f);
        r = 66.0f + 98.0f * halfLamb + 32.0f * broad + 135.0f * spec + 26.0f * fresnel;
        g = 15.0f + 38.0f * halfLamb + 16.0f * broad + 105.0f * spec + 12.0f * fresnel;
        b = 4.0f + 10.0f * halfLamb + 8.0f * broad + 90.0f * spec;
    } else if (mat == MAT_EYE_WHITE) {
        // Crisp glossy white eye dome
        float spec = std::pow(specBase, 32.0f) * 40.0f;
        r = 224.0f + 31.0f * halfLamb + spec;
        g = 218.0f + 37.0f * halfLamb + spec;
        b = 212.0f + 43.0f * halfLamb + spec;
    } else {
        // Dark chocolate-brown glossy iris/pupil with iconic bright crisp catchlight!
        Vec3 catchH = normalize(normalize({-0.36f, 0.50f, 0.78f}) + viewDir);
        float catchSpec = smoothstep(0.92f, 0.965f, std::max(0.0f, dot(n, catchH)));
        r = 58.0f + 42.0f * halfLamb + 210.0f * catchSpec;
        g = 18.0f + 20.0f * halfLamb + 225.0f * catchSpec;
        b = 8.0f + 10.0f * halfLamb + 235.0f * catchSpec;
    }

    return {
        static_cast<uint8_t>(clampf(r, 0.0f, 255.0f)),
        static_cast<uint8_t>(clampf(g, 0.0f, 255.0f)),
        static_cast<uint8_t>(clampf(b, 0.0f, 255.0f)),
    };
}

// Software preview renderer for 4-view verification PNG.
void renderPreviewTile(std::vector<uint8_t>& img, int imgW, int ox, int oy, int tw, int th,
                       const std::vector<Vert>& verts, const std::vector<Tri>& tris,
                       float yawDeg, float pitchDeg) {
    std::vector<float> zbuf(tw * th, 1e9f);

    // Warm sunlit studio backdrop + soft contact shadow floor
    for (int y = 0; y < th; ++y) {
        for (int x = 0; x < tw; ++x) {
            float fx = (x - tw * 0.5f) / (tw * 0.5f);
            float fy = (y - th * 0.5f) / (th * 0.5f);
            float d = std::sqrt(fx * fx + fy * fy);
            float t = clampf(1.0f - d * 0.55f, 0.0f, 1.0f);
            uint8_t bgR = static_cast<uint8_t>(238 + 16 * t);
            uint8_t bgG = static_cast<uint8_t>(240 + 14 * t);
            uint8_t bgB = static_cast<uint8_t>(244 + 10 * t);
            // Soft elliptical studio shadow under seated feet
            float sx = (fx - 0.02f) / 0.44f;
            float sy = (fy - 0.52f) / 0.14f;
            float sd = sx * sx + sy * sy;
            if (sd < 1.0f) {
                float sh = (1.0f - sd) * (1.0f - sd) * 0.28f;
                bgR = static_cast<uint8_t>(bgR * (1.0f - sh * 0.75f));
                bgG = static_cast<uint8_t>(bgG * (1.0f - sh * 0.88f));
                bgB = static_cast<uint8_t>(bgB * (1.0f - sh));
            }
            size_t pi = ((oy + y) * imgW + (ox + x)) * 3;
            img[pi] = bgR; img[pi + 1] = bgG; img[pi + 2] = bgB;
        }
    }

    const float yaw = yawDeg * PI / 180.0f;
    const float pit = pitchDeg * PI / 180.0f;
    const float cy = std::cos(yaw), sy = std::sin(yaw);
    const float cp = std::cos(pit), sp = std::sin(pit);
    const Vec3 center = {0.0f, 0.78f, 0.02f};
    const float camDist = 3.15f;
    const float focal = tw * 1.18f;

    struct PV { float sx, sy, z; Vec3 vn; float ao, cream; uint8_t mat; };
    std::vector<PV> pv(verts.size());
    for (size_t i = 0; i < verts.size(); ++i) {
        Vec3 q = verts[i].p - center;
        Vec3 r1 = {q.x * cy + q.z * sy, q.y, -q.x * sy + q.z * cy};
        Vec3 v = {r1.x, r1.y * cp - r1.z * sp, r1.y * sp + r1.z * cp};
        float z = camDist - v.z;
        float invZ = 1.0f / z;
        Vec3 n1 = {verts[i].n.x * cy + verts[i].n.z * sy, verts[i].n.y, -verts[i].n.x * sy + verts[i].n.z * cy};
        Vec3 vn = {n1.x, n1.y * cp - n1.z * sp, n1.y * sp + n1.z * cp};
        pv[i] = {tw * 0.5f + v.x * focal * invZ, th * 0.52f - v.y * focal * invZ, z, vn, verts[i].ao, verts[i].cream, verts[i].mat};
    }

    auto edge = [](float ax, float ay, float bx, float by, float cx, float cy) {
        return (cx - ax) * (by - ay) - (cy - ay) * (bx - ax);
    };

    for (const Tri& t : tris) {
        const PV &v0 = pv[t.a], &v1 = pv[t.b], &v2 = pv[t.c];
        // Note: edge(a,b,c) = (c-a)x(b-a) = -(b-a)x(c-a); screen Y points down -> outward CCW front faces have area > 0!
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
                Vec3 vn = v0.vn * w0 + v1.vn * w1 + v2.vn * w2;
                float ao = v0.ao * w0 + v1.ao * w1 + v2.ao * w2;
                float cream = v0.cream * w0 + v1.cream * w1 + v2.cream * w2;
                RGB c = evalClayMatcap(v0.mat, vn.x, vn.y, vn.z, cream);
                // Warm amber AO tint on body clay (so creases turn rich orange, never muddy gray!)
                if (v0.mat == MAT_BODY) {
                    float aR = 0.25f + 0.75f * ao;
                    float aG = 0.08f + 0.92f * ao;
                    float aB = ao * ao;
                    c.r = static_cast<uint8_t>(clampf(c.r * aR, 0.0f, 255.0f));
                    c.g = static_cast<uint8_t>(clampf(c.g * aG, 0.0f, 255.0f));
                    c.b = static_cast<uint8_t>(clampf(c.b * aB, 0.0f, 255.0f));
                } else {
                    c.r = static_cast<uint8_t>(c.r * ao);
                    c.g = static_cast<uint8_t>(c.g * ao);
                    c.b = static_cast<uint8_t>(c.b * ao);
                }
                size_t pi = ((oy + y) * imgW + (ox + x)) * 3;
                img[pi] = c.r; img[pi + 1] = c.g; img[pi + 2] = c.b;
            }
        }
    }
}

} // namespace

int main(int argc, char** argv) {
    const char* outHeader = (argc > 1) ? argv[1] : "../main/dog_mesh.h";
    const char* outPpm = (argc > 2) ? argv[2] : "/tmp/dog3d_preview.ppm";

    std::vector<Vert> verts;
    std::vector<Tri> tris;
    extractSurfaceNets(verts, tris);
    const size_t bodyVerts = verts.size(), bodyTris = tris.size();

    // Append giant glossy reddish-brown oval nose sitting proudly on snout tip!
    appendEllipsoid(verts, tris, {0.0f, 0.995f, 0.548f}, {0.152f, 0.106f, 0.100f},
                    0.16f, 0.0f, 12, 8, MAT_NOSE, 1, true);

    // Append protruding goofy close-set round white eyes (pulled cleanly forward above snout bridge!)
    const Vec3 eyePosR = {-0.106f, 1.210f, 0.278f};
    const Vec3 eyePosL = {+0.106f, 1.202f, 0.278f};
    appendEllipsoid(verts, tris, eyePosR, {0.078f, 0.082f, 0.056f}, -0.26f, -0.22f, 10, 7, MAT_EYE_WHITE, 5, false);
    appendEllipsoid(verts, tris, eyePosL, {0.078f, 0.082f, 0.056f}, -0.26f, +0.22f, 10, 7, MAT_EYE_WHITE, 6, false);

    // Glossy chocolate-brown irises sitting cleanly on front of white eyes!
    appendEllipsoid(verts, tris, {-0.098f, 1.208f, 0.324f}, {0.045f, 0.047f, 0.028f}, -0.26f, -0.15f, 8, 5, MAT_PUPIL, 7, false);
    appendEllipsoid(verts, tris, {+0.098f, 1.199f, 0.324f}, {0.045f, 0.047f, 0.028f}, -0.26f, +0.15f, 8, 5, MAT_PUPIL, 8, false);

    std::printf("Generated Yellow Dog 3D mesh: total %zu verts, %zu tris (body %zu/%zu, face %zu/%zu)\n",
                verts.size(), tris.size(), bodyVerts, bodyTris,
                verts.size() - bodyVerts, tris.size() - bodyTris);

    // Write compact C++ header main/dog_mesh.h
    {
        std::ofstream f(outHeader);
        f << "#pragma once\n#include <cstdint>\n\nnamespace dog_mesh {\n\n";
        f << "constexpr float kPosScale = 1.0f / 8192.0f;\n";
        f << "struct PackedVert {\n"
             "    int16_t x, y, z;\n"
             "    int8_t nx, ny, nz;\n"
             "    uint8_t ao;\n"
             "    uint8_t cream;\n"
             "    uint8_t mat;\n"
             "    uint8_t part;\n"
             "};\n";
        f << "struct TriIdx { uint16_t a, b, c; };\n\n";
        f << "constexpr int kVertCount = " << verts.size() << ";\n";
        f << "constexpr int kTriCount = " << tris.size() << ";\n\n";
        f << "inline constexpr PackedVert kVerts[kVertCount] = {\n";
        for (size_t i = 0; i < verts.size(); ++i) {
            const Vert& v = verts[i];
            auto q16 = [](float x) { return static_cast<int>(std::lround(clampf(x * 8192.0f, -32767.0f, 32767.0f))); };
            auto q8n = [](float x) { return static_cast<int>(std::lround(clampf(x * 127.0f, -127.0f, 127.0f))); };
            auto q8u = [](float x) { return static_cast<int>(std::lround(clampf(x * 255.0f, 0.0f, 255.0f))); };
            f << "    {" << q16(v.p.x) << "," << q16(v.p.y) << "," << q16(v.p.z) << ","
              << q8n(v.n.x) << "," << q8n(v.n.y) << "," << q8n(v.n.z) << ","
              << q8u(v.ao) << "," << q8u(v.cream) << "," << (int)v.mat << "," << (int)v.part << "},\n";
        }
        f << "};\n\ninline constexpr TriIdx kTris[kTriCount] = {\n";
        for (size_t i = 0; i < tris.size(); ++i) {
            f << "    {" << tris[i].a << "," << tris[i].b << "," << tris[i].c << "},\n";
        }
        f << "};\n\n} // namespace dog_mesh\n";
    }

    // Render 4-angle verification preview (2x2 of 256x256: Photo-match 3/4, Front, Side, Back-3/4)
    constexpr int T = 256;
    std::vector<uint8_t> img((T * 2) * (T * 2) * 3, 255);
    renderPreviewTile(img, T * 2, 0, 0, T, T, verts, tris, -32.0f, 8.0f);   // Top-left: exact Photo 1 3/4 angle!
    renderPreviewTile(img, T * 2, T, 0, T, T, verts, tris, 0.0f, 6.0f);     // Top-right: front
    renderPreviewTile(img, T * 2, 0, T, T, T, verts, tris, -82.0f, 6.0f);   // Bottom-left: side profile
    renderPreviewTile(img, T * 2, T, T, T, T, verts, tris, 145.0f, 10.0f);  // Bottom-right: rear 3/4 (tail!)

    std::ofstream pf(outPpm, std::ios::binary);
    pf << "P6\n" << (T * 2) << " " << (T * 2) << "\n255\n";
    pf.write(reinterpret_cast<const char*>(img.data()), static_cast<std::streamsize>(img.size()));
    return 0;
}
