#pragma once

#include <cstdint>

namespace clay3d {

enum class Backdrop : uint8_t {
    StudioBright = 0,  // Clean museum white studio
    OledSpotlight = 1, // Pure AMOLED black dramatic warm spotlight
    CozyPastel = 2,    // Sunny pastel room + warm tabletop floor
};

struct AnimState {
    float time_s = 0.0f;
    float yaw_rad = 0.0f;
    float pitch_rad = 0.06f;
    float gyro_yaw = 0.0f;
    float gyro_pitch = 0.0f;
    float gyro_vel = 0.0f;
    float pet_pulse = 0.0f;
    float gaze_x = 0.0f;
    float gaze_y = 0.0f;
    Backdrop backdrop = Backdrop::StudioBright;
};

struct HeartParticle {
    float x = 0.0f;
    float y = 0.0f;
    float vx = 0.0f;
    float vy = 0.0f;
    float life = 0.0f;
};

struct FrameOverlay {
    bool show_hud = true;
    bool show_banner = false;
    char fps_text[20] = "";
    char banner_text[40] = "";
    const HeartParticle* hearts = nullptr;
    int heart_count = 0;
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
    static constexpr int kNumSubStrips = 28; // 14 CO5300 strips x 2 (exact Core 0 / Core 1 halves!)

    bool init();

    // Dual-core parallel frame preparation (vertex transform + backface cull & sub-strip count)!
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
    void buildMatcaps();

    // Direct pre-swapped big-endian RGB565 32x32 MatCaps in internal SRAM (38 KB total!)
    uint16_t* mat_yellow_ = nullptr; // 8 x 32 x 32 = 16 KB
    uint16_t* mat_cream_  = nullptr; // 8 x 32 x 32 = 16 KB
    uint16_t* mat_nose_   = nullptr; // 32 x 32 = 2 KB
    uint16_t* mat_eye_    = nullptr; // 32 x 32 = 2 KB
    uint16_t* mat_pupil_  = nullptr; // 32 x 32 = 2 KB

    // Precomputed studio white radial & shadow LUTs (RGB565 big-endian, 32-bit packed pairs!)
    uint16_t studio_bg_be_[64] = {};
    uint32_t studio_bg_be32_[64] = {};
    uint16_t studio_sh_be_[64] = {};
    uint8_t y_to_sub_[466] = {};

    // Mesh copies resident in Internal SRAM (zero Flash cache misses!)
    void* sram_verts_ = nullptr;
    void* sram_tris_ = nullptr;

    // Per-core 16-bit strip Z-buffers (internal SRAM).
    uint16_t* zbuf_[2] = {nullptr, nullptr};

    struct ScreenVert {
        float sx;       // exact sub-pixel screen X
        float sy;       // exact sub-pixel screen Y
        uint16_t z16;   // 0..30000 depth (smaller = closer)
        uint8_t mu;     // 0..30 MatCap U (32x32 + XOR dither)
        uint8_t mv;     // 0..30 MatCap V
        uint8_t ao;     // 0..255 baked studio AO
        uint8_t mat;    // 0=yellow, 1=nose, 2=eye, 3=pupil, 4=cream
        uint16_t pad;
    };
    static_assert(sizeof(ScreenVert) == 16);

    ScreenVert* sverts_ = nullptr;
    uint16_t* bin_tri_ = nullptr;
    int bin_offset_[kNumSubStrips + 1] = {};
    int16_t sub_min_x_[kNumSubStrips] = {};
    int16_t sub_max_x_[kNumSubStrips] = {};

    // Per-worker cull scratch buffers (zero contention between Core 0 & Core 1!)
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
        float m00, m01, m02, tx;
        float m10, m11, m12, ty;
        float m20, m21, m22, tz;
        float n00, n01, n02;
        float n10, n11, n12;
        float cy, sy, cp, sp;
        float scaleXZ, scaleY, jumpY;
        float ear_wob, tail_wag;
        int64_t t_start_us;
    } xf_{};

    Backdrop cur_bg_ = Backdrop::StudioBright;
    int split_x_ = 234;
    int shadow_cx_ = 234;
    int shadow_cy_ = 368;
    int shadow_rx_ = 122;
    int shadow_ry_ = 36;
    float shadow_strength_ = 0.24f;
};

} // namespace clay3d
