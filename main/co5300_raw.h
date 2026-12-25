#pragma once

#include <driver/spi_master.h>
#include <cstdint>
#include <cstddef>

namespace raw_hw {

constexpr int kScreenW  = 468;
constexpr int kScreenH  = 466;
constexpr int kOffsetX  = 6;
constexpr int kOffsetY  = 0;
constexpr int kStripH   = 34;
constexpr int kNumStrips = (kScreenH + kStripH - 1) / kStripH; // 14 (468*34*2 = 31824 B <= 32764 B HW limit)
constexpr int kRingSlots = 3; // 3 x 31.8 KB = full CPU/DMA overlap, +31.8 KB free internal SRAM for clock cache & audio!

struct StripGeom {
    int16_t y0;
    int16_t h;
    int16_t x0;
    int16_t w;
};

struct FrameTiming {
    uint32_t wait_te_us;
    uint32_t queue_wait_us;
    uint32_t drain_us;
};

enum class InputEvent : uint8_t {
    None = 0,
    PrevScene,
    NextScene,
    ToggleTe,
};

struct TouchState {
    bool pressed = false;
    int16_t x = 0;
    int16_t y = 0;
    int16_t dx = 0;
    int16_t dy = 0;
};

// Big-endian RGB565 (CO5300 wire byte order, zero swapping in DMA).
static inline uint16_t __attribute__((always_inline)) rgb565be(uint8_t r, uint8_t g, uint8_t b)
{
    const uint16_t c = static_cast<uint16_t>(((r & 0xF8u) << 8) | ((g & 0xFCu) << 3) | (b >> 3));
    return static_cast<uint16_t>((c >> 8) | (c << 8));
}

static inline uint16_t __attribute__((always_inline)) rgb565_to_be(uint16_t c)
{
    return static_cast<uint16_t>((c >> 8) | (c << 8));
}

// Fast RGB565 big-endian unpack -> additive saturated pack (zero multiplies).
static inline uint16_t __attribute__((always_inline)) add_rgb565be(uint16_t dst_be, uint16_t src_be)
{
    const uint32_t d = static_cast<uint16_t>((dst_be >> 8) | (dst_be << 8));
    const uint32_t s = static_cast<uint16_t>((src_be >> 8) | (src_be << 8));
    uint32_t r = (d & 0xF800u) + (s & 0xF800u);
    uint32_t g = (d & 0x07E0u) + (s & 0x07E0u);
    uint32_t b = (d & 0x001Fu) + (s & 0x001Fu);
    if (r > 0xF800u) r = 0xF800u;
    if (g > 0x07E0u) g = 0x07E0u;
    if (b > 0x001Fu) b = 0x001Fu;
    const uint16_t out = static_cast<uint16_t>(r | g | b);
    return static_cast<uint16_t>((out >> 8) | (out << 8));
}

// Fast 50/50 blend on native RGB565, returns big-endian.
static inline uint16_t __attribute__((always_inline)) lerp50_be(uint16_t a_be, uint16_t b_be)
{
    const uint16_t a = static_cast<uint16_t>((a_be >> 8) | (a_be << 8));
    const uint16_t b = static_cast<uint16_t>((b_be >> 8) | (b_be << 8));
    const uint16_t out = static_cast<uint16_t>(((a & 0xF7DEu) + (b & 0xF7DEu)) >> 1);
    return static_cast<uint16_t>((out >> 8) | (out << 8));
}

class Co5300Raw {
public:
    bool init(int spi_clock_hz = 80000000);
    int actualSpiHz() const { return actual_spi_hz_; }
    size_t bytesPerFrame() const { return bytes_per_frame_; }
    bool teAvailable() const { return te_attached_; }
    bool hasTouch() const { return touch_dev_ != nullptr; }

    const StripGeom& strip(int index) const { return strips_[index]; }

    // Frame synchronization (optional TE lock on GPIO38 scanline 380).
    void beginFrame(bool wait_te, uint32_t& out_wait_te_us);
    int nextSlot() { return static_cast<int>((next_strip_seq_++) % kRingSlots); }
    // Obtain a free DMA slot (retiring previous queued transactions for that slot if still in flight).
    uint16_t* acquireSlot(int slot_idx, uint32_t& out_wait_us);
    // Queue CASET + RASET + RAMWR asynchronously for strip_idx into slot_idx.
    void submitStrip(int slot_idx, int strip_idx);
    // Wait for all remaining strips in flight (called only on teardown or scene diagnostics).
    void drainAll(uint32_t& out_drain_us);

    // TE edge rate (updated continuously in ISR, call once per second).
    float sampleTeHz();

    // Non-blocking button / touch polling (rate-limited for I2C touch).
    InputEvent pollInput(uint64_t now_us, TouchState& out_touch);

    void setBrightness(uint8_t val);
    void* i2cBus() const { return i2c_bus_; }
    void setSpeakerPa(bool enable);

private:
    bool initI2cPowerAndIo();
    bool initSpi(int spi_clock_hz);
    bool initPanel();
    bool initTe();
    void pulseOledReset();
    void initStrips();
    void sendCmdBlocking(uint8_t cmd, const uint8_t* data, size_t len);
    void retireSlot(int slot_idx, uint32_t& out_wait_us);

    struct Slot {
        uint16_t* pixels = nullptr;
        spi_transaction_t caset{};
        spi_transaction_t raset{};
        spi_transaction_t ramwr{};
        int pending = 0;
    };

    void* i2c_bus_ = nullptr;
    void* ioe_dev_ = nullptr;
    void* touch_dev_ = nullptr;
    void* spi_dev_ = nullptr;
    int actual_spi_hz_ = 0;
    size_t bytes_per_frame_ = 0;
    bool te_attached_ = false;
    StripGeom strips_[kNumStrips]{};
    Slot slots_[kRingSlots]{};

    uint32_t next_strip_seq_ = 0;
    int16_t last_caset_x0_ = -1;
    int16_t last_caset_w_ = -1;
    uint32_t last_te_edges_ = 0;
    uint64_t last_te_sample_us_ = 0;

    bool last_btn_a_ = false;
    bool last_btn_b_ = false;
    bool last_touch_ = false;
    int16_t last_tx_ = 0;
    int16_t last_ty_ = 0;
    uint64_t last_touch_poll_us_ = 0;
};

} // namespace raw_hw
