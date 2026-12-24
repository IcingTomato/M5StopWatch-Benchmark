#pragma once

#include "co5300_raw.h"
#include <cstdint>

namespace glx {

enum class SceneId : uint8_t {
    GlxGears = 0, // Classic Mesa 1999 interlocking 3D gears
    Teapot,       // Classic Utah Teapot (Gouraud smooth shading + Z-buffer)
    CornellRt,    // Real-time dual-core ray-traced Cornell Box (reflections + shadows)
    TexCube,      // Perspective-correct textured + bump-lit rotating cube
    Count
};

const char* sceneName(SceneId id);

struct HudState {
    const char* scene_name = "GLXGEARS";
    char fps_line[24]      = "0.0 FPS";
    char info_line[36]     = "TE:OFF 720T";
    bool te_enabled        = false;
    float fps              = 0.0f;
    uint16_t history_us[48]{};
    uint8_t history_head   = 0;

    void refreshStrings(int info_val, SceneId id);
};

class OpenGlSuite {
public:
    bool init();

    void prepareFrame(SceneId id, float dt_sec, float rotx_deg, float roty_deg, float rotz_deg);
    // Optional Core 0/1 parallel work for prep phase (used by TexCube bump-map pre-shading).
    bool needsParallelPrep(SceneId id) const { return id == SceneId::TexCube && cube_vis_count_ > 0; }
    void prepParallelSlice(SceneId id, int core_idx) const;
    int metricValue(SceneId id) const; // visible tris (or ray count marker)

    // Thread-safe for disjoint row slices [row_begin, row_end) within strip g.
    void renderSlice(SceneId id, int core_idx, const raw_hw::StripGeom& g,
                     int row_begin, int row_end, uint16_t* dst,
                     const HudState& hud) const;

private:
    struct Vec3 { float x, y, z; };

    // Shared flat / Gouraud screen triangle pool
    static constexpr int kMaxVisTris = 1152;
    struct ScreenTri {
        int16_t x0, y0, x1, y1, x2, y2;
        uint16_t z0, z1, z2;
        uint8_t s0, s1, s2; // 0..255 Gouraud shade (smooth gear) or 0..63 (Teapot)
        uint8_t lut_id;     // 0 = flat/dithered tile, 1..3 = smooth dithered gear[lut_id-1]
        int16_t min_y, max_y;
        uint16_t color_be;  // tile index for gears (flat), or RGB565be color
    };

    // 1. glxgears
    static constexpr int kMaxTeeth = 20;
    static constexpr int kGearCount = 3;
    static constexpr int kMaxQuadsGear = kMaxTeeth * 9;
    struct LocalQuad { Vec3 p[4]; Vec3 n; uint8_t smooth; }; // 0=flat, 1=inner bore, 2=outer radial tip/valley
    struct GearMesh {
        float pos_x, pos_y, pos_z;
        float inner_r;
        float speed, phase_rad;
        int quad_count;
        LocalQuad quads[kMaxQuadsGear];
    };

    // 2. Utah Teapot
    static constexpr int kMaxTeapotVerts = 640;
    static constexpr int kMaxTeapotTris  = 1152;
    struct TeapotTri { uint16_t a, b, c; };

    // 3. Textured + Bump Cube
    struct CubeFace {
        uint8_t v[4];
        Vec3 n;
        Vec3 t; // tangent for bump mapping
        Vec3 b; // bitangent for bump mapping
    };
    struct ProjCubeFace {
        int16_t x[4], y[4];
        float rz[4];
        float u[4], v[4];
        float lx, ly, lz; // light dir in face tangent space!
        float base_diff;
        int16_t min_y, max_y;
    };

    void bakeGear(int idx, float inner_r, float outer_r, float width, int teeth, float tooth_depth,
                  float px, float py, float pz, float speed, float phase_deg,
                  float cr, float cg, float cb);
    void buildTeapot();
    void buildCubeTexture();

    void prepGears(float dt, float rotx, float roty, float rotz);
    void prepTeapot(float dt, float rotx, float roty, float rotz);
    void prepCornell(float dt, float rotx, float roty);
    void prepTexCube(float dt, float rotx, float roty, float rotz);

    void renderGearsSlice(int core_idx, const raw_hw::StripGeom& g, int sy, int sh, uint16_t* base) const;
    void renderTeapotSlice(int core_idx, const raw_hw::StripGeom& g, int sy, int sh, uint16_t* base) const;
    void renderCornellSlice(const raw_hw::StripGeom& g, int sy, int sh, uint16_t* base) const;
    void renderTexCubeSlice(int core_idx, const raw_hw::StripGeom& g, int sy, int sh, uint16_t* base) const;
    void renderHudSlice(const raw_hw::StripGeom& g, int sy, int sh, uint16_t* base, const HudState& hud) const;

    // Shared internal SRAM Z-buffers (2 x 468 x 17 x 2 B = 31.8 KB)
    static constexpr int kMaxSliceH = (raw_hw::kStripH + 1) / 2;
    uint16_t* zbuf_[2]{};

    // Shared triangle buffer
    ScreenTri* vis_tris_ = nullptr;
    int vis_tri_count_ = 0;

    // glxgears data
    GearMesh gears_[kGearCount]{};
    // Precomputed 2x2 ordered Bayer LUT: 3 gears x 4 phases x 256 shades x 2 B = 6 KB internal SRAM (zero float per px!).
    uint16_t* gear_lut_ = nullptr;
    float gear_angle_ = 0.0f;

    // Utah Teapot data
    Vec3* tp_pos_ = nullptr;
    Vec3* tp_nrm_ = nullptr;
    TeapotTri* tp_idx_ = nullptr;
    int tp_vert_count_ = 0;
    int tp_tri_count_ = 0;
    uint16_t tp_shade_lut_[64]{};
    float tp_spin_ = 0.0f;

    // Cornell Box dynamic ray-tracing scene state
    Vec3 rt_s0_pos_{}, rt_s1_pos_{};
    float rt_s0_r_ = 0.50f, rt_s1_r_ = 0.36f;
    Vec3 rt_cam_pos_{0, 0, -2.0f};
    float rt_cam_cy_ = 1.0f, rt_cam_sy_ = 0.0f;
    float rt_time_ = 0.0f;

    // Textured + Bump Cube data (pre-lit 64x64 per visible face -> 1 load + 1 store per pixel!)
    uint32_t cube_tex32_[64 * 64]{}; // Pre-expanded 0x07E0F81F for 1-mul RGB565 scaling
    int8_t cube_nx_[64 * 64]{};
    int8_t cube_ny_[64 * 64]{};
    uint16_t* cube_lit_tex_ = nullptr; // 3 x 4096 x 2 B = 24 KB internal SRAM
    ProjCubeFace cube_vis_[6]{};
    int cube_vis_count_ = 0;
    float cube_spin_ = 0.0f;
};

} // namespace glx
