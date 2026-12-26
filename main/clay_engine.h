#pragma once

#include <cstdint>

namespace clay3d {

struct AnimState {
    float yaw_rad = 0.0f;
    float pitch_rad = 0.14f;
};

struct FrameOverlay {
    bool show_hud = true;
    char title_text[28] = "SANKUAI MOUSE";
    char sub_text[28] = "2088 TRIS  TE:OFF";
    char fps_text[24] = "";
};

struct RenderStats {
    int visible_tris = 0;
    int binned_entries = 0;
    uint32_t prep_us = 0;
    uint32_t bg_us = 0;
    uint32_t tri_us = 0;
};

class ClayEngine {
public:
    static constexpr int kNumSubStrips = 28; // 14 CO5300 strips x 2 dynamic L/R halves

    bool init();

    // Dual-core parallel frame preparation (rigid 9-FMA vertex transform + Gouraud lighting + parallel cull!)
    void beginPrepare(const AnimState& anim);
    void transformVertsRange(int start_idx, int end_idx);
    void computeDynamicSplitX();
    int splitX() const { return split_x_; }
    void cullTrianglesRange(int worker_id, int start_tri, int end_tri);
    void finishBinning(RenderStats& out_stats);
    int vertCount() const;
    int triCount() const;

    void renderSubStrip(int core_id, int tile_idx, int x0, int y0, int w, int h,
                        int dst_stride, uint16_t* dst_be, const FrameOverlay& ov,
                        uint32_t* out_bg_us = nullptr, uint32_t* out_tri_us = nullptr) const;

private:
    void buildPalettes();

    // 5 x 256-entry pre-swapped big-endian RGB565 smooth velvet Gouraud LUTs (only 2.5 KB total in SRAM!)
    // 0=Golden Yellow, 1=Velvet Black Nose, 2=White Eye, 3=Solid Black Pupil, 4=Buttercream Belly
    uint16_t pal_[5][256] = {};
    uint8_t y_to_sub_[466] = {};

    // Mesh copies resident 100% in Internal SRAM (zero Flash cache misses!)
    void* sram_verts_ = nullptr;
    void* sram_tris_ = nullptr;

    // Per-core 16-bit strip Z-buffers (internal SRAM, 272 x 34 x 2 = 18.5 KB each).
    uint16_t* zbuf_[2] = {nullptr, nullptr};

    struct ScreenVert {
        float sx;       // exact sub-pixel screen X
        float sy;       // exact sub-pixel screen Y
        uint16_t z16;   // 0..30000 depth (smaller = closer)
        uint8_t lit;    // 0..255 smooth Gouraud velvet shading + Fresnel + baked AO!
        uint8_t mat;    // 0=yellow, 1=nose, 2=eye, 3=pupil, 4=cream
        uint32_t pad;
    };
    static_assert(sizeof(ScreenVert) == 16);

    ScreenVert* sverts_ = nullptr;
    uint16_t* bin_tri_ = nullptr;
    int bin_offset_[kNumSubStrips + 1] = {};
    int16_t sub_min_x_[kNumSubStrips] = {};
    int16_t sub_max_x_[kNumSubStrips] = {};

    struct CullBuf {
        uint16_t* tri = nullptr;
        uint8_t* s0 = nullptr;
        uint8_t* s1 = nullptr;
        int n_vis = 0;
        int cnt[kNumSubStrips] = {};
        int16_t min_x[kNumSubStrips] = {};
        int16_t max_x[kNumSubStrips] = {};
    } cull_[2];

    struct FrameXform {
        // Pre-combined scale + rotation + focal 3x3 matrix (rigid benchmark model -> 9 FMAs per vertex!)
        float m00, m01, m02;
        float m10, m11, m12, ty;
        float m20, m21, m22, tz;
        // Pre-rotated object-space key/fill/view lighting vectors (1 dot product per vertex!)
        float lk_x, lk_y, lk_z;
        float lf_x, lf_y, lf_z;
        float lv_x, lv_y, lv_z;
        int64_t t_start_us;
    } xf_{};

    int split_x_ = 234;
};

} // namespace clay3d
