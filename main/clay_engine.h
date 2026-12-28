#pragma once

#include <cstdint>

namespace clay3d {

enum class BenchmarkModel : uint8_t {
    SankuaiMouse = 0,
    MilkFrog = 1,
};

struct AnimState {
    float yaw_rad = 0.0f;
    float pitch_rad = 0.14f;
};

struct FrameOverlay {
    bool show_hud = true;
    char title_text[28] = "SANKUAI MOUSE";
    char sub_text[28] = "2700 TRIS  TE:OFF";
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
    static constexpr int kNumStrips = 14;
    static constexpr int kNumSubStrips = 28; // 14 CO5300 strips x 2 per-strip closed-loop L/R halves
    static constexpr int kMaxSubW = 304;     // allows split_x in [164..304] even on 468px equator strip!
    static constexpr int kNumModels = 2;

    bool init();
    void setStripBounds(int strip_idx, int x0, int w);
    bool setModel(BenchmarkModel model);
    BenchmarkModel model() const { return model_; }
    const char* modelTitle() const;

    // 100% Dual-core parallel frame preparation (transform -> cull -> 28-op offset -> parallel scatter!)
    void beginPrepare(const AnimState& anim);
    void transformVertsRange(int start_idx, int end_idx);
    void cullTrianglesInterleaved(int worker_id);
    void prepareBinOffsets(RenderStats& out_stats);
    void scatterBinsWorker(int worker_id);
    void finishPrepareTiming(RenderStats& out_stats) const;

    // Closed-loop per-strip load balancer: shifts split_x_[s] toward exact 50/50 Core0/Core1 timing!
    void updateStripSplit(int strip_idx, int32_t c0_us, int32_t c1_us);
    int stripSplitX(int strip_idx) const { return strip_split_x_[strip_idx]; }
    int vertCount() const { return vert_count_; }
    int triCount() const { return tri_count_; }

    void renderSubStrip(int core_id, int tile_idx, int x0, int y0, int w, int h,
                        int dst_stride, uint16_t* dst_be, const FrameOverlay& ov,
                        uint32_t* out_bg_us = nullptr, uint32_t* out_tri_us = nullptr) const;

private:
    void buildPalettes(BenchmarkModel model);

    // 6 x (16+256+16) guarded pre-swapped RGB565 velvet Gouraud LUTs (3.4 KB in SRAM, zero inner-loop clamp!)
    // Mouse: 0=GoldYellow, 1=BlackNose, 2=WhiteEye, 3=BlackPupil, 4=CreamBelly
    // Frog : 0=FrogYellow, 1=BrownLimbs, 2=WhiteEye, 3=BlackPupil, 4=MilkyBelly, 5=EmeraldIris
    uint16_t pal_raw_[6][288] = {};
    uint8_t y_to_sub_[466] = {};

    // Shared active-model SRAM buffers (100% resident in Internal SRAM; hot-swapped in 0.2 ms on model switch!)
    void* sram_verts_ = nullptr;
    void* sram_tris_ = nullptr;
    const void* flash_verts_ = nullptr;
    const void* flash_tris_ = nullptr;
    BenchmarkModel model_ = BenchmarkModel::SankuaiMouse;
    int vert_count_ = 0;
    int tri_count_ = 0;

    // Per-core 16-bit strip Z-buffers (internal SRAM, 304 x 34 x 2 = 20.6 KB each).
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
        uint8_t* min_x2 = nullptr;
        uint8_t* max_x2 = nullptr;
        int n_vis = 0;
        int cnt[kNumSubStrips] = {};
        int write_pos[kNumSubStrips] = {};
        int16_t min_x[kNumSubStrips] = {};
        int16_t max_x[kNumSubStrips] = {};
    } cull_[2];

    struct FrameXform {
        // Pre-combined scale + rotation + focal 3x3 matrix (rigid benchmark model -> 9 FMAs per vertex!)
        float m00, m01, m02;
        float m10, m11, m12, ty;
        float m20, m21, m22, tz;
        // Pre-rotated & pre-scaled object-space key/fill/view lighting vectors
        float lk_x, lk_y, lk_z;
        float lf_x, lf_y, lf_z;
        float lv_x, lv_y, lv_z;
        int64_t t_start_us;
        bool is_frog;
    } xf_{};

    int16_t strip_x0_[kNumStrips] = {};
    int16_t strip_w_[kNumStrips] = {};
    int16_t strip_split_x_[kNumStrips] = {};
    uint8_t strip_sx2_[kNumStrips] = {};
};

} // namespace clay3d
