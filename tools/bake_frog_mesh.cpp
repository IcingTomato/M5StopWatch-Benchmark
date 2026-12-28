// Curvature-Compensated Texture-Guided QEM Baker for MILK FROG (奶蛙)
// Reads Meshy textured OBJ (181K tris + UVs) + 2048x2048 PPM albedo texture,
// extracts exact body/belly/brown-limbs regions + 3D eye domes, applies:
//   1. Curvature-adaptive boundary-preserving QEM decimation (~2,260 body tris)
//   2. High-res 181K normal transfer + convex chord-height arc volume compensation
//   3. 64-direction studio cavity AO baking
//   4. True 3D 20-gon 3-ring concentric bulging frog eyes (green -> white -> black, 440 tris)
// Outputs compact 12-byte-aligned main/frog_mesh.h (~2,700 tris) + exact Gouraud previews!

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
#include <sstream>
#include <string>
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

struct IndexedTri { uint32_t a, b, c; };

bool loadPpm(const char* path, int& W, int& H, std::vector<uint8_t>& rgb) {
    std::ifstream in(path, std::ios::binary);
    if (!in) return false;
    std::string magic;
    in >> magic;
    if (magic != "P6") return false;
    auto skip = [&]() {
        while (in.peek() == ' ' || in.peek() == '\n' || in.peek() == '\r' || in.peek() == '\t' || in.peek() == '#') {
            if (in.peek() == '#') { std::string d; std::getline(in, d); }
            else in.get();
        }
    };
    int maxv = 0;
    skip(); in >> W;
    skip(); in >> H;
    skip(); in >> maxv;
    in.get();
    rgb.resize(static_cast<size_t>(W) * H * 3);
    in.read(reinterpret_cast<char*>(rgb.data()), static_cast<std::streamsize>(rgb.size()));
    return true;
}

struct FrogEye {
    Vec3 surfCenter;
    Vec3 gazeDir;
    float radius;
};

struct SymMat4 {
    double m[10] = {};
    void addPlane(double a, double b, double c, double d, double w = 1.0) {
        m[0] += w * a * a; m[1] += w * a * b; m[2] += w * a * c; m[3] += w * a * d;
        m[4] += w * b * b; m[5] += w * b * c; m[6] += w * b * d;
        m[7] += w * c * c; m[8] += w * c * d; m[9] += w * d * d;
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

// Boundary- & Feature-Preserving Curvature-Adaptive QEM Decimation
void decimateQEM(std::vector<Vec3>& verts, std::vector<IndexedTri>& tris, std::vector<uint8_t>& triCls,
                 const std::vector<float>& hiCurv, int targetTris) {
    const size_t nV = verts.size();
    const size_t nT = tris.size();

    std::vector<std::vector<uint32_t>> vTris(nV);
    std::vector<uint8_t> vClsMask(nV, 0);
    std::vector<SymMat4> Q(nV);
    std::vector<uint8_t> triDead(nT, 0);
    std::vector<Vec3> triN(nT);

    auto edgeKey = [](uint32_t a, uint32_t b) -> uint64_t {
        if (a > b) std::swap(a, b);
        return (static_cast<uint64_t>(a) << 32) | b;
    };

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

        // Silhouette-first curvature-adaptive QEM weighting:
        // No hard wrist/ankle seam anymore! Body + limbs share continuous yellow->brown gradient (`part`),
        // so QEM distributes polygons super smoothly across round head, belly, thighs, wrists & fingers!
        double avgC = (static_cast<double>(hiCurv[t.a]) + hiCurv[t.b] + hiCurv[t.c]) * (1.0 / 3.0);
        double w = 1.0;
        const Vec3& p = verts[t.a];
        bool inFingerOrToe = (p.y < -0.56f)
                          || (p.x < -0.40f && p.y > 0.14f)
                          || (p.x > 0.10f && p.x < 0.34f && p.y > -0.10f && p.y < 0.20f && p.z > 0.20f);
        if (inFingerOrToe) {
            // Keep all 4 kung-fu fingers & webbed toes crisp (~450-500 tris) without starving the round torso!
            w = 0.28 + std::min(1.0, avgC * 700.0);
        } else if (triCls[ti] == 1) {
            // Giant round warm cream belly: silky spherical arc!
            w = 28.0 + std::min(28.0, avgC * 12000.0);
        } else {
            // Round yellow head, cheeks, shoulders, back, butt, thighs, wrists & ankles!
            w = 20.0 + std::min(36.0, avgC * 14000.0);
            if (p.y > 0.35f) w *= 1.45;
        }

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

    // Tangential paint-boundary smoothing before decimation -> silky smooth belly oval & wrist/ankle rings!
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
        for (int it = 0; it < 5; ++it) {
            for (size_t i = 0; i < nV; ++i) {
                if (!isBndVert[i] || isLockedVert[i] || bndAdj[i].size() != 2) continue;
                Vec3 mid = (verts[bndAdj[i][0]] + verts[bndAdj[i][1]]) * 0.5f;
                Vec3 n = {0, 0, 0};
                for (uint32_t ti : vTris[i]) n = n + triN[ti];
                n = normalize(n);
                Vec3 delta = (mid - verts[i]) * 0.45f;
                delta = delta - n * dot(delta, n);
                tmpP[i] = verts[i] + delta;
            }
            verts = tmpP;
        }
        for (const auto& be : bndEdges) {
            Vec3 eDir = verts[be.v] - verts[be.u];
            float eLen = length(eDir);
            if (eLen < 1e-9f) continue;
            Vec3 bn = normalize(cross(eDir, be.n));
            double bd = -static_cast<double>(dot(bn, verts[be.u]));
            double bw = ((be.cmask & 2u) != 0) ? 140.0 : 90.0;
            Q[be.u].addPlane(bn.x, bn.y, bn.z, bd, bw);
            Q[be.v].addPlane(bn.x, bn.y, bn.z, bd, bw);
        }
    }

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

        bool bu = (isBndVert[u] != 0), bv = (isBndVert[v] != 0);
        if (bu && bv) {
            if (vClsMask[u] != vClsMask[v]) return false;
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
        // Strong edge-length regularizer prevents long flat polygonal chords on the big round torso/belly/back!
        float eLen = length(pv - pu);
        bool inTip = (pu.y < -0.56f) || (pu.x < -0.40f && pu.y > 0.14f);
        double reg = inTip ? 2e-6 : 6e-5;
        outCost += static_cast<double>(eLen * eLen) * reg;
        return true;
    };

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
            if (evalEdge(u, v, cost, pos)) pq.push({cost, u, v, 0, 0, pos});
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

        bool bu = (isBndVert[u] != 0), bv = (isBndVert[v] != 0);
        if (isLockedVert[u] && isLockedVert[v]) continue;
        if (bv && !bu) std::swap(u, v);
        else if (isLockedVert[v] && !isLockedVert[u]) std::swap(u, v);

        const Vec3 newP = top.optPos;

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

        verts[u] = newP;
        Q[u] += Q[v];
        vClsMask[u] |= vClsMask[v];
        isBndVert[u] |= isBndVert[v];
        isLockedVert[u] |= isLockedVert[v];
        vDead[v] = 1;
        ++vVer[u];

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
            if (evalEdge(u, w, cost, pos)) pq.push({cost, u, w, vVer[u], vVer[w], pos});
        }
    }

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

    size_t cnt[4] = {};
    for (uint8_t c : triCls) if (c < 4) ++cnt[c];
    std::printf("Decimated frog body: %zu verts, %zu tris (yellow=%zu belly=%zu brown=%zu)\n",
                verts.size(), tris.size(), cnt[0], cnt[1], cnt[2]);
}

// 64-direction Fibonacci Studio Ambient Occlusion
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
        float fy = 0.98f - (static_cast<float>(di) + 0.5f) / kDirs * 1.22f;
        float r = std::sqrt(std::max(0.0f, 1.0f - fy * fy));
        float theta = goldenAngle * di;
        Vec3 dir = normalize({r * std::cos(theta), fy, r * std::sin(theta)});
        Vec3 up = (std::fabs(dir.y) < 0.92f) ? Vec3{0, 1, 0} : Vec3{1, 0, 0};
        Vec3 right = normalize(cross(up, dir));
        Vec3 orthoUp = cross(dir, right);

        const float sc = S * 0.44f;
        struct PV { float sx, sy, depth; };
        std::vector<PV> pv(nV);
        for (size_t i = 0; i < nV; ++i) {
            pv[i] = {
                S * 0.5f + dot(verts[i], right) * sc,
                S * 0.5f - dot(verts[i], orthoUp) * sc,
                -dot(verts[i], dir)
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
        float floorFade = smoothstep(-0.84f, -0.66f, verts[i].y);
        ao[i] = clampf(raw * (0.86f + 0.14f * floorFade), 0.48f, 1.0f);
    }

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

struct OutVert {
    int16_t x, y, z;
    int8_t nx, ny, nz;
    uint8_t ao;
    uint8_t mat;  // 0=milk-frog yellow, 1=chocolate-brown limbs, 2=white eye, 3=black pupil, 4=milky-cream belly, 5=emerald frog-green iris
    uint8_t part;
};

// Exact TurboV5.2 1D Velvet Gouraud Preview Renderer (identical to ESP32-S3 & WASM!)
void renderGouraudPreview(const std::vector<OutVert>& verts, const std::vector<IndexedTri>& tris,
                          const char* ppmPath, const char* faceStripPath) {
    // 6 x 256 Frog Velvet Gouraud LUTs (matching frog_textured_render.png colors!)
    std::array<std::array<uint8_t, 3>, 256> pal[6];
    auto quant565 = [](float r, float g, float b) -> std::array<uint8_t, 3> {
        int ri = clampi(static_cast<int>(r + 0.5f), 0, 255) & 0xF8;
        int gi = clampi(static_cast<int>(g + 0.5f), 0, 255) & 0xFC;
        int bi = clampi(static_cast<int>(b + 0.5f), 0, 255) & 0xF8;
        return {static_cast<uint8_t>(ri | (ri >> 5)),
                static_cast<uint8_t>(gi | (gi >> 6)),
                static_cast<uint8_t>(bi | (bi >> 5))};
    };
    for (int i = 0; i < 256; ++i) {
        float t = static_cast<float>(i) / 255.0f;
        // 0: Seamless Frog Body + Airbrushed Limbs ramp!
        //    [0..68]   : Deep espresso tips -> rich milk-chocolate hands & webbed feet
        //    [68..136] : Smooth airbrushed caramel/ochre transition across wrists & ankles
        //    [136..255]: Warm golden-yellow shadow -> sunny banana-yellow -> soft creamy highlight
        if (i <= 68) {
            float u = static_cast<float>(i) / 68.0f;
            pal[0][i] = quant565(22.0f + 78.0f * std::pow(u, 0.85f),
                                 14.0f + 54.0f * std::pow(u, 0.88f),
                                  7.0f + 22.0f * std::pow(u, 0.95f));
        } else if (i <= 136) {
            float u = static_cast<float>(i - 68) / 68.0f;
            float s = u * u * (3.0f - 2.0f * u);
            pal[0][i] = quant565(100.0f + 98.0f * s,
                                  68.0f + 82.0f * s,
                                  29.0f + 27.0f * s);
        } else {
            float u = static_cast<float>(i - 136) / 119.0f;
            pal[0][i] = quant565(198.0f + 57.0f * std::pow(u, 0.58f),
                                 150.0f + 84.0f * std::pow(u, 0.78f),
                                  56.0f + 70.0f * std::pow(u, 1.15f));
        }
        // 1: Unused for frog (kept for mouse nose)
        pal[1][i] = quant565(24.0f + 68.0f * std::pow(t, 0.80f),
                             16.0f + 48.0f * std::pow(t, 0.85f),
                             7.0f  + 24.0f * std::pow(t, 0.95f));
        // 2: Crisp Pure White Eye Ring
        pal[2][i] = quant565(202.0f + 53.0f * t, 204.0f + 51.0f * t, 198.0f + 57.0f * t);
        // 3: Solid Matte Black Frog Pupil
        pal[3][i] = quant565(8.0f + 14.0f * t, 8.0f + 13.0f * t, 9.0f + 14.0f * t);
        // 4: Warm Creamy Apricot-Milk Belly Oval (matches reference render!)
        pal[4][i] = quant565(184.0f + 70.0f * std::pow(t, 0.58f),
                             152.0f + 78.0f * std::pow(t, 0.72f),
                             120.0f + 84.0f * std::pow(t, 0.88f));
        // 5: Iconic Emerald Frog-Green Eye Bulb
        pal[5][i] = quant565(56.0f  + 92.0f  * std::pow(t, 0.76f),
                             96.0f  + 114.0f * std::pow(t, 0.66f),
                             40.0f  + 70.0f  * std::pow(t, 0.88f));
    }

    auto drawViewInto = [&](std::vector<uint8_t>& buf, int outW, int ox, int oy, int tw, int th,
                            float yawDeg, float pitchDeg, float zoom, float yOff, bool darkBg) {
        std::vector<float> zbuf(tw * th, 1e9f);
        for (int y = 0; y < th; ++y) {
            for (int x = 0; x < tw; ++x) {
                size_t pi = ((oy + y) * outW + (ox + x)) * 3;
                if (darkBg) {
                    float dx = (x - tw * 0.5f) / (tw * 0.5f);
                    float dy = (y - th * 0.5f) / (th * 0.5f);
                    bool inCircle = (dx * dx + dy * dy <= 0.96f);
                    uint8_t bg = inCircle ? 0 : 18;
                    buf[pi] = bg; buf[pi + 1] = bg; buf[pi + 2] = inCircle ? 0 : 24;
                } else {
                    buf[pi] = 24; buf[pi + 1] = 26; buf[pi + 2] = 32;
                }
            }
        }

        const float yaw = yawDeg * PI / 180.0f, pit = pitchDeg * PI / 180.0f;
        const float cy = std::cos(yaw), sy = std::sin(yaw);
        const float cp = std::cos(pit), sp = std::sin(pit);
        const float camDist = 3.24f;
        const float focal = tw * (518.0f / 468.0f) * zoom;
        const float objCy = 0.82f + yOff;

        auto invRot = [&](Vec3 v) -> Vec3 {
            float r1x = v.x, r1y = v.y * cp + v.z * sp, r1z = -v.y * sp + v.z * cp;
            return {r1x * cy - r1z * sy, r1y, r1x * sy + r1z * cy};
        };
        Vec3 keyO  = invRot(normalize({-0.38f, 0.62f, 0.68f}));
        Vec3 fillO = invRot(normalize({ 0.65f, -0.10f, 0.55f}));
        Vec3 viewO = invRot({0, 0, 1});

        struct SV { float sx, sy, z, lit; uint8_t mat; };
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
            float z = camDist - vz;
            float invZ = focal / z;
            float ndl  = clampf((nx*keyO.x + ny*keyO.y + nz*keyO.z) * 0.52f + 0.52f, 0.0f, 1.0f);
            float fill = clampf((nx*fillO.x + ny*fillO.y + nz*fillO.z) * 0.50f + 0.50f, 0.0f, 1.0f);
            float ndv  = clampf(nx*viewO.x + ny*viewO.y + nz*viewO.z, 0.0f, 1.0f);
            float rim  = (1.0f - ndv) * (1.0f - ndv);
            float ao255 = 147.9f + static_cast<float>(verts[i].ao) * 0.42f;
            float baseLum = clampf((ndl*ndl*0.62f + ndl*0.24f + fill*0.08f + rim*0.16f) * (ao255 / 255.0f), 0.0f, 1.0f);
            float lum;
            if (verts[i].mat == 0) {
                // Seamless airbrushed yellow -> caramel -> chocolate -> espresso gradient via per-vertex `part`!
                float tb = static_cast<float>(verts[i].part) * (1.0f / 255.0f);
                float lo = 126.0f - 122.0f * tb;
                float spn = 129.0f - 65.0f * tb;
                lum = clampf(lo + spn * baseLum, 0.0f, 255.0f);
            } else {
                lum = clampf(baseLum * 255.0f, 0.0f, 255.0f);
            }
            sv[i] = {tw * 0.5f + vx * invZ, th * 0.500f - vy * invZ, z, lum, verts[i].mat};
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
                        int li = clampi(static_cast<int>(w0 * a.lit + w1 * b.lit + w2 * c.lit + 0.5f), 0, 255);
                        const auto& col = pal[a.mat < 6 ? a.mat : 0][li];
                        size_t pi = ((oy + y) * outW + (ox + x)) * 3;
                        buf[pi] = col[0]; buf[pi + 1] = col[1]; buf[pi + 2] = col[2];
                    }
                }
            }
        }
    };

    constexpr int T = 420;
    std::vector<uint8_t> img((T * 2) * (T * 2) * 3, 0);
    drawViewInto(img, T * 2, 0, 0, T, T,   0.0f,  8.0f, 1.0f, 0.0f, true);
    drawViewInto(img, T * 2, T, 0, T, T,  38.0f, 10.0f, 1.0f, 0.0f, true);
    drawViewInto(img, T * 2, 0, T, T, T,  90.0f,  8.0f, 1.0f, 0.0f, true);
    drawViewInto(img, T * 2, T, T, T, T, 180.0f,  8.0f, 1.0f, 0.0f, true);
    std::ofstream pf(ppmPath, std::ios::binary);
    pf << "P6\n" << (T * 2) << " " << (T * 2) << "\n255\n";
    pf.write(reinterpret_cast<const char*>(img.data()), static_cast<std::streamsize>(img.size()));

    if (faceStripPath) {
        constexpr int FT = 260;
        std::vector<uint8_t> fimg((FT * 3) * (FT * 2) * 3, 24);
        drawViewInto(fimg, FT * 3, 0,      0,  FT, FT,   0.0f,  6.0f, 2.2f, 0.56f, false);
        drawViewInto(fimg, FT * 3, FT,     0,  FT, FT, -35.0f, 10.0f, 2.2f, 0.56f, false);
        drawViewInto(fimg, FT * 3, FT * 2, 0,  FT, FT, +35.0f, 10.0f, 2.2f, 0.56f, false);
        drawViewInto(fimg, FT * 3, 0,      FT, FT, FT, -65.0f,  8.0f, 2.2f, 0.56f, false);
        drawViewInto(fimg, FT * 3, FT,     FT, FT, FT, +65.0f,  8.0f, 2.2f, 0.56f, false);
        drawViewInto(fimg, FT * 3, FT * 2, FT, FT, FT,   0.0f, 52.0f, 1.15f, 0.10f, false);
        std::ofstream ff(faceStripPath, std::ios::binary);
        ff << "P6\n" << (FT * 3) << " " << (FT * 2) << "\n255\n";
        ff.write(reinterpret_cast<const char*>(fimg.data()), static_cast<std::streamsize>(fimg.size()));
    }
}

} // namespace

int main(int argc, char** argv) {
    if (argc < 5) {
        std::fprintf(stderr, "Usage: %s <input.obj> <tex.ppm> <out_frog_mesh.h> <out_preview.ppm> [target_body_tris=2260] [face_strip.ppm]\n", argv[0]);
        return 1;
    }
    const int targetBodyTris = (argc >= 6) ? std::atoi(argv[5]) : 2260;

    int tw = 0, th = 0;
    std::vector<uint8_t> tex;
    if (!loadPpm(argv[2], tw, th, tex)) {
        std::fprintf(stderr, "Cannot open PPM texture %s\n", argv[2]);
        return 1;
    }

    // 1. Load OBJ + UVs and average texture RGB per vertex
    std::ifstream in(argv[1]);
    if (!in) { std::fprintf(stderr, "Cannot open OBJ %s\n", argv[1]); return 1; }

    std::vector<Vec3> rawVerts; rawVerts.reserve(100000);
    std::vector<std::array<float, 2>> uvs; uvs.reserve(110000);
    std::vector<IndexedTri> rawTris; rawTris.reserve(190000);
    std::vector<std::array<float, 3>> vRgbSum;
    std::vector<int> vRgbCnt;

    Vec3 mn{1e9f, 1e9f, 1e9f}, mx{-1e9f, -1e9f, -1e9f};
    std::string line;
    while (std::getline(in, line)) {
        if (line.size() < 2) continue;
        if (line[0] == 'v' && line[1] == ' ') {
            Vec3 p;
            std::sscanf(line.c_str() + 2, "%f %f %f", &p.x, &p.y, &p.z);
            rawVerts.push_back(p);
            mn.x = std::min(mn.x, p.x); mx.x = std::max(mx.x, p.x);
            mn.y = std::min(mn.y, p.y); mx.y = std::max(mx.y, p.y);
            mn.z = std::min(mn.z, p.z); mx.z = std::max(mx.z, p.z);
        } else if (line[0] == 'v' && line[1] == 't' && line[2] == ' ') {
            float u = 0, v = 0;
            std::sscanf(line.c_str() + 3, "%f %f", &u, &v);
            uvs.push_back({u, v});
        } else if (line[0] == 'f' && line[1] == ' ') {
            if (vRgbSum.empty()) {
                vRgbSum.assign(rawVerts.size(), {0, 0, 0});
                vRgbCnt.assign(rawVerts.size(), 0);
            }
            std::istringstream ss(line.substr(2));
            std::vector<uint32_t> vi;
            std::string tok;
            while (ss >> tok) {
                int v = 0, t = 0;
                size_t s1 = tok.find('/');
                v = std::stoi(tok.substr(0, s1));
                if (s1 != std::string::npos) {
                    size_t s2 = tok.find('/', s1 + 1);
                    std::string ts = tok.substr(s1 + 1, s2 == std::string::npos ? std::string::npos : s2 - s1 - 1);
                    if (!ts.empty()) t = std::stoi(ts);
                }
                uint32_t idx = static_cast<uint32_t>(v > 0 ? v - 1 : int(rawVerts.size()) + v);
                uint32_t tidx = static_cast<uint32_t>(t > 0 ? t - 1 : (t < 0 ? int(uvs.size()) + t : 0));
                vi.push_back(idx);
                if (tidx < uvs.size()) {
                    int tx = clampi(static_cast<int>(uvs[tidx][0] * tw), 0, tw - 1);
                    int ty = clampi(static_cast<int>((1.0f - uvs[tidx][1]) * th), 0, th - 1);
                    size_t o = (static_cast<size_t>(ty) * tw + tx) * 3;
                    vRgbSum[idx][0] += tex[o];
                    vRgbSum[idx][1] += tex[o + 1];
                    vRgbSum[idx][2] += tex[o + 2];
                    ++vRgbCnt[idx];
                }
            }
            for (size_t k = 1; k + 1 < vi.size(); ++k) {
                if (vi[0] != vi[k] && vi[k] != vi[k + 1] && vi[k + 1] != vi[0]) {
                    rawTris.push_back({vi[0], vi[k], vi[k + 1]});
                }
            }
        }
    }

    // Normalize Y height to 1.60 (centered around torso X/Z so frog spins gracefully on its spine!)
    float rawH = mx.y - mn.y;
    float scale = 1.60f / rawH;
    float midX = 0.5f * (mn.x + mx.x);
    float midY = 0.5f * (mn.y + mx.y);
    float midZ = 0.5f * (mn.z + mx.z);

    // Find torso center first
    double sumTX = 0, sumTZ = 0; int cntT = 0;
    for (const Vec3& p : rawVerts) {
        float ny = (p.y - mn.y) * scale;
        float nx = (p.x - midX) * scale;
        if (ny > 0.40f && ny < 1.25f && std::fabs(nx) < 0.45f) {
            sumTX += p.x; sumTZ += p.z; ++cntT;
        }
    }
    float torsoX = (cntT > 0) ? static_cast<float>(sumTX / cntT) : midX;
    float torsoZ = (cntT > 0) ? static_cast<float>(sumTZ / cntT) : midZ;
    // Blend 70% torso center + 30% bbox center so outstretched hand stays well inside 468x466 round AMOLED!
    float ctrX = torsoX * 0.70f + midX * 0.30f;
    float ctrZ = torsoZ * 0.70f + midZ * 0.30f;

    std::vector<Vec3> verts(rawVerts.size());
    std::vector<std::array<float, 3>> vRgb(rawVerts.size(), {220, 178, 85});
    for (size_t i = 0; i < rawVerts.size(); ++i) {
        verts[i] = {
            (rawVerts[i].x - ctrX) * scale,
            (rawVerts[i].y - midY) * scale,
            (rawVerts[i].z - ctrZ) * scale
        };
        if (vRgbCnt[i] > 0) {
            float inv = 1.0f / static_cast<float>(vRgbCnt[i]);
            vRgb[i] = {vRgbSum[i][0] * inv, vRgbSum[i][1] * inv, vRgbSum[i][2] * inv};
        }
    }
    std::vector<IndexedTri> tris = std::move(rawTris);
    std::printf("Loaded OBJ: %zu verts, %zu tris (scale=%.4f)\n", verts.size(), tris.size(), scale);

    // 2. Compute smooth high-res vertex normals + 1-ring adjacency + 20-ring curvature
    const size_t nV = verts.size();
    std::vector<Vec3> hiNormals(nV, {0, 0, 0});
    std::vector<std::vector<uint32_t>> adj(nV);
    for (const auto& t : tris) {
        Vec3 fn = cross(verts[t.b] - verts[t.a], verts[t.c] - verts[t.a]);
        hiNormals[t.a] = hiNormals[t.a] + fn;
        hiNormals[t.b] = hiNormals[t.b] + fn;
        hiNormals[t.c] = hiNormals[t.c] + fn;
        adj[t.a].push_back(t.b); adj[t.a].push_back(t.c);
        adj[t.b].push_back(t.a); adj[t.b].push_back(t.c);
        adj[t.c].push_back(t.a); adj[t.c].push_back(t.b);
    }
    for (Vec3& n : hiNormals) n = normalize(n);

    // 6-pass gentle normal smoothing on the 181K high-res mesh to eliminate Meshy micro-facets & mouth ripples
    // so transferred normals flow like silky porcelain/vinyl across head, cheeks, belly, back & thighs!
    for (int it = 0; it < 6; ++it) {
        std::vector<Vec3> nxt(nV);
        for (size_t i = 0; i < nV; ++i) {
            Vec3 s = hiNormals[i] * 2.0f;
            for (uint32_t nb : adj[i]) s = s + hiNormals[nb];
            nxt[i] = normalize(s);
        }
        hiNormals.swap(nxt);
    }

    std::vector<float> curv(nV, 0.0f);
    for (size_t i = 0; i < nV; ++i) {
        if (adj[i].empty()) continue;
        Vec3 avg = {0, 0, 0};
        for (uint32_t nb : adj[i]) avg = avg + verts[nb];
        avg = avg * (1.0f / static_cast<float>(adj[i].size()));
        curv[i] = std::fabs(dot(verts[i] - avg, hiNormals[i]));
    }
    std::vector<float> hiCurv = curv;
    for (int it = 0; it < 4; ++it) {
        std::vector<float> nxt(nV, 0.0f);
        for (size_t i = 0; i < nV; ++i) {
            float s = hiCurv[i] * 2.0f;
            for (uint32_t nb : adj[i]) s += hiCurv[nb];
            nxt[i] = s / static_cast<float>(adj[i].size() + 2);
        }
        hiCurv.swap(nxt);
    }

    // 3. Detect exact LEFT and RIGHT bulging frog eyes from textured head vertices!
    auto fitEye = [&](float loX, float hiX) -> FrogEye {
        Vec3 sumP{0, 0, 0}, sumN{0, 0, 0};
        std::vector<Vec3> greenPts;
        int cntP = 0;
        for (size_t i = 0; i < nV; ++i) {
            const Vec3& p = verts[i];
            if (p.y < 0.54f || p.x < loX || p.x > hiX || p.z < -0.05f) continue;
            float r = vRgb[i][0], g = vRgb[i][1], b = vRgb[i][2];
            if (r < 75 && g < 75 && b < 75) {
                sumP = sumP + p;
                sumN = sumN + hiNormals[i];
                ++cntP;
            } else if (g > r + 8 && g > b + 12) {
                greenPts.push_back(p);
            }
        }
        Vec3 pc = (cntP > 0) ? (sumP * (1.0f / cntP)) : Vec3{0, 0.65f, 0.15f};
        Vec3 gn = (cntP > 0) ? normalize(sumN) : Vec3{0, 0.05f, 1.0f};
        // Compute outer green rim radius projected perpendicular to gaze axis!
        std::vector<float> rads;
        for (const Vec3& gp : greenPts) {
            Vec3 d = gp - pc;
            Vec3 perp = d - gn * dot(d, gn);
            rads.push_back(length(perp));
        }
        float rad = 0.062f;
        if (!rads.empty()) {
            std::sort(rads.begin(), rads.end());
            rad = rads[static_cast<size_t>(rads.size() * 0.90f)];
        }
        std::printf("Fitted eye [%.2f..%.2f]: pupilPts=%d greenPts=%zu center=(%.3f,%.3f,%.3f) gaze=(%.3f,%.3f,%.3f) R=%.3f\n",
                    loX, hiX, cntP, greenPts.size(), pc.x, pc.y, pc.z, gn.x, gn.y, gn.z, rad);
        return {pc, gn, rad};
    };

    FrogEye eyeL = fitEye(-0.28f, 0.02f);
    FrogEye eyeR = fitEye( 0.02f, 0.28f);

    // Gently recess the underlying sculpted eye dome vertices slightly inward along gaze
    // so our razor-sharp 20-gon 3-ring concentric 3D frog eyes sit 100% flush with zero Z-fighting!
    auto recessUnderEye = [&](const FrogEye& e) {
        for (size_t i = 0; i < nV; ++i) {
            Vec3 d = verts[i] - e.surfCenter;
            float along = dot(d, e.gazeDir);
            Vec3 perp = d - e.gazeDir * along;
            float r = length(perp);
            if (r < e.radius * 1.08f && along > -e.radius * 0.9f) {
                float t = 1.0f - smoothstep(e.radius * 0.72f, e.radius * 1.08f, r);
                verts[i] = verts[i] - e.gazeDir * (t * 0.014f);
            }
        }
    };
    recessUnderEye(eyeL);
    recessUnderEye(eyeR);

    // 4. Classify high-res vertices into ONLY 2 hard-seam classes (0 = seamless body+limbs, 1 = cream belly)
    //    AND extract exact continuous per-vertex brown-tint gradient `hiBrown` [0..1] directly from the
    //    2048x2048 Meshy texture so wrists & ankles fade smoothly like an airbrush (ZERO hard cut)!
    std::vector<uint8_t> vertCls(nV, 0);
    std::vector<float> hiBrown(nV, 0.0f);
    for (size_t i = 0; i < nV; ++i) {
        const Vec3& p = verts[i];
        float r = vRgb[i][0], g = vRgb[i][1], b = vRgb[i][2];
        // Head region (y > 0.48 && |x| < 0.28): strictly pure yellow (eyes are 3D domes)
        if (p.y > 0.48f && std::fabs(p.x) < 0.28f) {
            vertCls[i] = 0;
            hiBrown[i] = 0.0f;
            continue;
        }
        // Milky cream belly oval on front torso
        if (p.y > -0.38f && p.y < 0.36f && p.z > -0.02f && p.x > -0.42f && p.x < 0.42f
            && r > 172.0f && g > 152.0f && b > 122.0f && (r - b) < 88.0f) {
            vertCls[i] = 1;
            hiBrown[i] = 0.0f;
            continue;
        }
        vertCls[i] = 0;
        // Continuous brown-fade intensity sampled directly from the 2048x2048 texture on limbs/wrists/ankles!
        // Include a generous transition zone up the forearm/shin so smooth airbrush fades are captured 100%!
        bool inLimbZone = (p.y < -0.44f)                                             // lower shins, ankles & webbed feet
                       || (p.x < -0.26f && p.y > 0.06f)                              // right forearm, wrist & kung-fu palm
                       || (p.x > 0.02f && p.x < 0.40f && p.y > -0.22f && p.y < 0.26f && p.z > 0.12f); // left wrist & fist
        if (inLimbZone) {
            // Pure yellow body in Meshy texture has lum ~ 185..210; deep espresso fingertips have lum ~ 25..65!
            float texLum = 0.299f * r + 0.587f * g + 0.114f * b;
            float br = clampf((176.0f - texLum) / (176.0f - 44.0f), 0.0f, 1.0f);
            hiBrown[i] = std::pow(br, 0.88f);
        }
    }

    // 4-pass gentle diffusion of hiBrown on the 181K mesh for silky airbrushed wrist/ankle gradients!
    for (int pass = 0; pass < 4; ++pass) {
        std::vector<float> nxt(nV, 0.0f);
        for (size_t i = 0; i < nV; ++i) {
            if (vertCls[i] != 0) continue;
            float s = hiBrown[i] * 2.0f;
            for (uint32_t nb : adj[i]) s += hiBrown[nb];
            nxt[i] = s / static_cast<float>(adj[i].size() + 2);
        }
        hiBrown.swap(nxt);
    }

    // 4-pass morphological majority smoothing for belly seam only
    for (int pass = 0; pass < 4; ++pass) {
        std::vector<uint8_t> nxt = vertCls;
        for (size_t i = 0; i < nV; ++i) {
            int c0 = (vertCls[i] == 0) ? 2 : 0;
            int c1 = (vertCls[i] == 1) ? 2 : 0;
            for (uint32_t nb : adj[i]) { if (vertCls[nb] == 1) ++c1; else ++c0; }
            nxt[i] = (c1 > c0) ? 1 : 0;
        }
        vertCls.swap(nxt);
    }

    // Keep ONLY the largest connected component for class 1 (belly) so zero stray cream specks survive!
    {
        std::vector<int> comp(nV, -1);
        int bestComp = -1, bestSz = 0, curComp = 0;
        for (size_t i = 0; i < nV; ++i) {
            if (vertCls[i] != 1 || comp[i] != -1) continue;
            std::queue<uint32_t> q;
            q.push(static_cast<uint32_t>(i));
            comp[i] = curComp;
            int sz = 0;
            while (!q.empty()) {
                uint32_t u = q.front(); q.pop(); ++sz;
                for (uint32_t nb : adj[u]) {
                    if (vertCls[nb] == 1 && comp[nb] == -1) {
                        comp[nb] = curComp;
                        q.push(nb);
                    }
                }
            }
            if (sz > bestSz) { bestSz = sz; bestComp = curComp; }
            ++curComp;
        }
        for (size_t i = 0; i < nV; ++i) {
            if (vertCls[i] == 1 && comp[i] != bestComp) vertCls[i] = 0;
        }
    }

    // Per-triangle class via majority vote
    std::vector<uint8_t> triCls(tris.size(), 0);
    for (size_t ti = 0; ti < tris.size(); ++ti) {
        uint8_t ca = vertCls[tris[ti].a], cb = vertCls[tris[ti].b], cc = vertCls[tris[ti].c];
        if (ca == cb || ca == cc) triCls[ti] = ca;
        else if (cb == cc) triCls[ti] = cb;
        else triCls[ti] = std::max({ca, cb, cc});
    }

    // Save high-res copy for 181K normal transfer!
    std::vector<Vec3> hiVerts = verts;

    // 5. Curvature-Adaptive Boundary-Preserving QEM Decimation!
    decimateQEM(verts, tris, triCls, hiCurv, targetBodyTris);

    // 6. Compute low-poly smooth normals + 1-ring adjacency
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

    // 64x64x64 spatial hash for O(1) 181K high-res normal transfer + convex chord-height arc compensation!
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
    std::vector<float> lowBrown(verts.size(), 0.0f);
    int compensated = 0;
    for (size_t i = 0; i < verts.size(); ++i) {
        const Vec3& p = verts[i];
        int cx = clampi(static_cast<int>((p.x - gMin) * gInv), 0, G - 1);
        int cy = clampi(static_cast<int>((p.y - gMin) * gInv), 0, G - 1);
        int cz = clampi(static_cast<int>((p.z - gMin) * gInv), 0, G - 1);
        float bestD2 = 1e9f;
        Vec3 bestN = lowNormals[i];
        float bestBr = 0.0f;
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
                        if (d2 < bestD2) { bestD2 = d2; bestN = hiNormals[hi]; bestBr = hiBrown[hi]; }
                    }
                }
            }
        }
        // 90% silky smoothed 181K high-res normal + 10% low-poly normal -> porcelain-smooth shading!
        normals[i] = normalize(bestN * 0.90f + lowNormals[i] * 0.10f);
        lowBrown[i] = bestBr;

        // Convex chord-height arc volume compensation (skip delicate mouth slit so cheeks stay smooth!)
        bool nearMouth = (p.y > 0.53f && p.y < 0.65f && p.z > 0.08f && std::fabs(p.x) < 0.14f);
        if (!nearMouth && !lowAdj[i].empty() && __builtin_popcount(lowClsMask[i]) == 1) {
            Vec3 avgNb = {0, 0, 0};
            for (uint32_t nb : lowAdj[i]) avgNb = avgNb + verts[nb];
            avgNb = avgNb * (1.0f / static_cast<float>(lowAdj[i].size()));
            float chordSag = dot(p - avgNb, normals[i]);
            if (chordSag > 0.0004f) {
                float push = clampf(chordSag * 0.38f, 0.0f, 0.0075f);
                verts[i] = p + normals[i] * push;
                ++compensated;
            }
        }
    }
    std::printf("Applied 181K high-res normal transfer + chord-height compensation (%d convex verts)\n", compensated);

    // 7. Bake 64-dir studio AO!
    std::vector<float> ao = bakeStudioAO(verts, normals, tris);

    float minY = 1e9f, maxY = -1e9f;
    for (const Vec3& v : verts) {
        minY = std::min(minY, v.y);
        maxY = std::max(maxY, v.y);
    }
    const float yShift = 0.03f - minY;
    std::printf("Frog Y aligned=[%.3f..%.3f] (yShift=%.3f)\n", minY + yShift, maxY + yShift, yShift);

    // 8. Split vertices along material seams so belly oval & brown hands/feet are RAZOR-SHARP!
    std::map<std::pair<uint32_t, uint8_t>, uint32_t> splitMap;
    std::vector<OutVert> outVerts;
    std::vector<IndexedTri> outTris;
    outVerts.reserve(verts.size() + 600);
    outTris.reserve(tris.size() + 500);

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
        ov.ao = static_cast<uint8_t>(clampi(static_cast<int>(((a - 0.48f) / 0.52f) * 255.0f + 0.5f), 0, 255));
        if (cls == 1) {
            ov.mat = 4;  // Warm creamy apricot-milk belly oval
            ov.part = 0;
        } else {
            ov.mat = 0;  // Seamless frog body + airbrushed yellow->caramel->chocolate->espresso limbs!
            ov.part = static_cast<uint8_t>(clampi(static_cast<int>(lowBrown[vid] * 255.0f + 0.5f), 0, 255));
        }

        uint32_t newId = static_cast<uint32_t>(outVerts.size());
        outVerts.push_back(ov);
        splitMap.emplace(key, newId);
        return newId;
    };

    for (size_t ti = 0; ti < tris.size(); ++ti) {
        uint8_t c = triCls[ti];
        outTris.push_back({
            getOrMakeVert(tris[ti].a, c),
            getOrMakeVert(tris[ti].b, c),
            getOrMakeVert(tris[ti].c, c)
        });
    }

    // 9. Append TWO true 3D 20-gon 3-ring bulging frog eyes (Emerald Green -> Crisp White -> Solid Black Pupil)!
    auto appendFrogEye = [&](const FrogEye& e) {
        const float R = e.radius * 0.96f;
        const Vec3 fwd = normalize(e.gazeDir);
        const Vec3 c = e.surfCenter - fwd * (R * 0.46f);
        const Vec3 right = normalize(cross(Vec3{0, 1, 0}, fwd));
        const Vec3 up = cross(fwd, right);
        constexpr int kSeg = 16; // sub-pixel circular at 14px eye radius, frees +88 tris for round body!
        constexpr float kZDepth = 0.82f; // plump bulging frog eye dome!

        auto pushV = [&](Vec3 pos, Vec3 n, uint8_t mat) -> uint32_t {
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
                ring[k] = pushV(pos, n, mat);
            }
        };

        auto stitch = [&](const std::vector<uint32_t>& r0, const std::vector<uint32_t>& r1) {
            for (int k = 0; k < kSeg; ++k) {
                int kn = (k + 1) % kSeg;
                outTris.push_back({r0[k], r1[k], r1[kn]});
                outTris.push_back({r0[k], r1[kn], r0[kn]});
            }
        };

        // 1) Huge round black pupil (0..38 deg)
        uint32_t pole = pushV(c + fwd * (R * kZDepth), fwd, 3);
        std::vector<uint32_t> p1, p2, w0, w1, g0, g1, g2, g3;
        makeRing(19.0f, 3, p1);
        makeRing(38.0f, 3, p2);
        for (int k = 0; k < kSeg; ++k) outTris.push_back({pole, p1[k], p1[(k + 1) % kSeg]});
        stitch(p1, p2);

        // 2) Crisp thin white ring (38..52 deg)
        makeRing(38.0f, 2, w0);
        makeRing(52.0f, 2, w1);
        stitch(w0, w1);

        // 3) Iconic emerald frog-green outer eye dome (52..126 deg, tucked cleanly into yellow head!)
        makeRing(52.0f, 5, g0);
        makeRing(76.0f, 5, g1);
        makeRing(100.0f, 5, g2);
        makeRing(126.0f, 5, g3);
        stitch(g0, g1);
        stitch(g1, g2);
        stitch(g2, g3);
    };

    appendFrogEye(eyeL);
    appendFrogEye(eyeR);

    std::printf("Final MILK FROG mesh: %zu verts, %zu tris (flash ~%.1f KB)\n",
                outVerts.size(), outTris.size(),
                (outVerts.size() * 12.0 + outTris.size() * 6.0) / 1024.0);

    // 10. Emit frog_mesh.h reusing dog_mesh::PackedVert & dog_mesh::TriIdx!
    std::ofstream hf(argv[3]);
    hf << "#pragma once\n#include \"dog_mesh.h\"\n\nnamespace frog_mesh {\n\n";
    hf << "constexpr int kVertCount = " << outVerts.size() << ";\n";
    hf << "constexpr int kTriCount = " << outTris.size() << ";\n\n";
    hf << "inline constexpr dog_mesh::PackedVert kVerts[kVertCount] = {\n";
    for (const auto& v : outVerts) {
        hf << "    {" << v.x << "," << v.y << "," << v.z << ","
           << static_cast<int>(v.nx) << "," << static_cast<int>(v.ny) << "," << static_cast<int>(v.nz) << ","
           << static_cast<int>(v.ao) << "," << static_cast<int>(v.mat) << "," << static_cast<int>(v.part) << "},\n";
    }
    hf << "};\n\ninline constexpr dog_mesh::TriIdx kTris[kTriCount] = {\n";
    for (const auto& t : outTris) {
        hf << "    {" << t.a << "," << t.b << "," << t.c << "},\n";
    }
    hf << "};\n\n} // namespace frog_mesh\n";
    hf.close();

    renderGouraudPreview(outVerts, outTris, argv[4], (argc >= 7) ? argv[6] : nullptr);
    std::printf("Wrote %s and preview %s\n", argv[3], argv[4]);
    return 0;
}
