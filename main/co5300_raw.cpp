#include "co5300_raw.h"

#include <driver/gpio.h>
#include <driver/i2c_master.h>
#include <driver/spi_master.h>
#include <esp_heap_caps.h>
#include <esp_log.h>
#include <esp_system.h>
#include <esp_timer.h>
#include <nvs.h>
#include <nvs_flash.h>
#include <freertos/FreeRTOS.h>
#include <freertos/semphr.h>
#include <freertos/task.h>
#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstring>

namespace raw_hw {

namespace {

constexpr const char* kTag = "CO5300_RAW";

constexpr gpio_num_t kPinSclk = GPIO_NUM_40;
constexpr gpio_num_t kPinIo0  = GPIO_NUM_41;
constexpr gpio_num_t kPinIo1  = GPIO_NUM_42;
constexpr gpio_num_t kPinIo2  = GPIO_NUM_46;
constexpr gpio_num_t kPinIo3  = GPIO_NUM_45;
constexpr gpio_num_t kPinCs   = GPIO_NUM_39;
constexpr gpio_num_t kPinTe   = GPIO_NUM_38;

constexpr gpio_num_t kPinSda  = GPIO_NUM_47;
constexpr gpio_num_t kPinScl  = GPIO_NUM_48;
constexpr gpio_num_t kPinBtnA = GPIO_NUM_2;
constexpr gpio_num_t kPinBtnB = GPIO_NUM_1;

constexpr uint8_t kAddrPm1    = 0x6E;
constexpr uint8_t kAddrIoe1A  = 0x4F;
constexpr uint8_t kAddrIoe1B  = 0x6F;
constexpr uint8_t kAddrCst820 = 0x15;

// M5PM1 registers
constexpr uint8_t kPm1PwrCfg  = 0x06;
constexpr uint8_t kPm1HoldCfg = 0x07;
constexpr uint8_t kPm1I2cCfg  = 0x09;
constexpr uint8_t kPm1WdtCnt  = 0x0A;
constexpr uint8_t kPm1BtnCfg1 = 0x49;

// M5IOE1 registers (0-indexed pin numbering: PIN_n => bit n-1)
constexpr uint8_t kIoeRev       = 0x02;
constexpr uint8_t kIoeModeL     = 0x03;
constexpr uint8_t kIoeOutL      = 0x05;
constexpr uint8_t kIoeInL       = 0x07;
constexpr uint8_t kIoePuL       = 0x09;
constexpr uint8_t kIoePdL       = 0x0B;
constexpr uint8_t kIoeDrvL      = 0x13;
constexpr uint8_t kIoeI2cCfg    = 0x23;

constexpr uint16_t kBitMuxCtr  = 1u << 0; // PIN_1
constexpr uint16_t kBitAuEn    = 1u << 2; // PIN_3
constexpr uint16_t kBitTpRst   = 1u << 3; // PIN_4
constexpr uint16_t kBitOledRst = 1u << 4; // PIN_5
constexpr uint16_t kBitL3bEn   = 1u << 7; // PIN_8
constexpr uint16_t kBitMotorEn = 1u << 8; // PIN_9
constexpr uint16_t kBitSpkPa   = 1u << 9; // PIN_10

StaticSemaphore_t g_te_sem_buf;
SemaphoreHandle_t g_te_sem = nullptr;
std::atomic<uint32_t> g_te_edges{0};

void IRAM_ATTR te_isr(void*)
{
    g_te_edges.fetch_add(1, std::memory_order_relaxed);
    BaseType_t woken = pdFALSE;
    xSemaphoreGiveFromISR(g_te_sem, &woken);
    if (woken) portYIELD_FROM_ISR();
}

bool i2c_read_reg(i2c_master_dev_handle_t dev, uint8_t reg, uint8_t* out, size_t len)
{
    return i2c_master_transmit_receive(dev, &reg, 1, out, len, 20) == ESP_OK;
}

bool i2c_write_reg(i2c_master_dev_handle_t dev, uint8_t reg, const uint8_t* data, size_t len)
{
    uint8_t buf[8];
    if (len + 1 > sizeof(buf)) return false;
    buf[0] = reg;
    if (len > 0) std::memcpy(buf + 1, data, len);
    return i2c_master_transmit(dev, buf, len + 1, 20) == ESP_OK;
}

bool i2c_write_u8(i2c_master_dev_handle_t dev, uint8_t reg, uint8_t v)
{
    return i2c_write_reg(dev, reg, &v, 1);
}

bool i2c_read_u16(i2c_master_dev_handle_t dev, uint8_t reg, uint16_t& v)
{
    uint8_t b[2] = {};
    if (!i2c_read_reg(dev, reg, b, 2)) return false;
    v = static_cast<uint16_t>(b[0] | (b[1] << 8));
    return true;
}

bool i2c_write_u16(i2c_master_dev_handle_t dev, uint8_t reg, uint16_t v)
{
    const uint8_t b[2] = {static_cast<uint8_t>(v & 0xFFu), static_cast<uint8_t>(v >> 8)};
    return i2c_write_reg(dev, reg, b, 2);
}

struct BootBlackBox {
    uint32_t boot_count = 0;
    int32_t rst_reason = 0;
    uint8_t pm1_ok = 0;
    uint8_t pm1_pwr = 0;
    uint8_t pm1_hold = 0;
    uint8_t ioe_addr = 0;
    uint16_t ioe_mode = 0;
    uint16_t ioe_out = 0;
    uint16_t ioe_in = 0;
    uint8_t touch_ok = 0;
    uint8_t te_attempts = 0;
    uint8_t te_alive = 0;
    uint16_t te_edges = 0;
};

BootBlackBox g_bbox{};

void dump_and_load_prev_bbox()
{
    if (nvs_flash_init() != ESP_OK) {
        nvs_flash_erase();
        nvs_flash_init();
    }
    nvs_handle_t h = 0;
    if (nvs_open("ydog3d", NVS_READWRITE, &h) != ESP_OK) return;
    BootBlackBox prev{};
    size_t sz = sizeof(prev);
    if (nvs_get_blob(h, "bbox", &prev, &sz) == ESP_OK && sz == sizeof(prev)) {
        ESP_LOGW("BBOX", "PREV boot=#%u rst=%d pm1=%u(pwr=0x%02X hold=0x%02X) ioe=0x%02X(mode=0x%04X out=0x%04X in=0x%04X) touch=%u te_alive=%u(try=%u edges=%u)",
                 static_cast<unsigned>(prev.boot_count), static_cast<int>(prev.rst_reason),
                 prev.pm1_ok, prev.pm1_pwr, prev.pm1_hold,
                 prev.ioe_addr, prev.ioe_mode, prev.ioe_out, prev.ioe_in,
                 prev.touch_ok, prev.te_alive, prev.te_attempts, prev.te_edges);
        g_bbox.boot_count = prev.boot_count + 1;
    } else {
        g_bbox.boot_count = 1;
    }
    g_bbox.rst_reason = static_cast<int32_t>(esp_reset_reason());
    nvs_close(h);
}

void save_bbox()
{
    nvs_handle_t h = 0;
    if (nvs_open("ydog3d", NVS_READWRITE, &h) != ESP_OK) return;
    nvs_set_blob(h, "bbox", &g_bbox, sizeof(g_bbox));
    nvs_commit(h);
    nvs_close(h);
}

} // namespace

bool Co5300Raw::init(int spi_clock_hz)
{
    dump_and_load_prev_bbox();
    // Hardware buttons (active low, internal pullup).
    gpio_config_t btn_cfg = {};
    btn_cfg.pin_bit_mask = (1ULL << kPinBtnA) | (1ULL << kPinBtnB);
    btn_cfg.mode = GPIO_MODE_INPUT;
    btn_cfg.pull_up_en = GPIO_PULLUP_ENABLE;
    gpio_config(&btn_cfg);

    if (!initI2cPowerAndIo()) {
        ESP_LOGW(kTag, "I2C power/IO init partial or failed; continuing to SPI init");
    }
    initStrips();
    if (!initSpi(spi_clock_hz)) return false;
    if (!initPanel()) return false;
    initTe();

    // Self-check TE pulses after boot; recover cleanly on cold battery power-up if CO5300 missed reset/POR.
    if (te_attached_) {
        for (int attempt = 0; attempt < 3; ++attempt) {
            g_bbox.te_attempts = static_cast<uint8_t>(attempt + 1);
            const uint32_t before = g_te_edges.load(std::memory_order_relaxed);
            vTaskDelay(pdMS_TO_TICKS(80));
            const uint32_t after = g_te_edges.load(std::memory_order_relaxed);
            if (after != before) {
                g_bbox.te_alive = 1;
                g_bbox.te_edges = static_cast<uint16_t>(after - before);
                last_te_edges_ = after;
                last_te_sample_us_ = static_cast<uint64_t>(esp_timer_get_time());
                ESP_LOGI(kTag, "CO5300 TE alive (%u edges in 80 ms, attempt %d)",
                         static_cast<unsigned>(after - before), attempt + 1);
                break;
            }
            ESP_LOGW(kTag, "CO5300 TE silent on attempt %d, re-pulsing OLED_RST & re-initializing panel...", attempt + 1);
            pulseOledReset();
            initPanel();
        }
    }
    save_bbox();
    ESP_LOGI("BBOX", "CURR boot=#%u rst=%d pm1=%u(pwr=0x%02X hold=0x%02X) ioe=0x%02X(mode=0x%04X out=0x%04X in=0x%04X) touch=%u te_alive=%u(try=%u edges=%u)",
             static_cast<unsigned>(g_bbox.boot_count), static_cast<int>(g_bbox.rst_reason),
             g_bbox.pm1_ok, g_bbox.pm1_pwr, g_bbox.pm1_hold,
             g_bbox.ioe_addr, g_bbox.ioe_mode, g_bbox.ioe_out, g_bbox.ioe_in,
             g_bbox.touch_ok, g_bbox.te_alive, g_bbox.te_attempts, g_bbox.te_edges);
    return true;
}

void Co5300Raw::pulseOledReset()
{
    if (!ioe_dev_) return;
    auto ioe = static_cast<i2c_master_dev_handle_t>(ioe_dev_);
    uint16_t out = 0;
    if (!i2c_read_u16(ioe, kIoeOutL, out)) return;
    out |= kBitL3bEn | kBitAuEn;
    out &= ~kBitOledRst;
    i2c_write_u16(ioe, kIoeOutL, out);
    vTaskDelay(pdMS_TO_TICKS(25));
    out |= kBitOledRst | kBitTpRst;
    i2c_write_u16(ioe, kIoeOutL, out);
    vTaskDelay(pdMS_TO_TICKS(120));
}

bool Co5300Raw::initI2cPowerAndIo()
{
    i2c_master_bus_config_t bus_cfg = {};
    bus_cfg.i2c_port = I2C_NUM_0;
    bus_cfg.sda_io_num = kPinSda;
    bus_cfg.scl_io_num = kPinScl;
    bus_cfg.clk_source = I2C_CLK_SRC_DEFAULT;
    bus_cfg.glitch_ignore_cnt = 7;
    bus_cfg.flags.enable_internal_pullup = true;

    i2c_master_bus_handle_t bus = nullptr;
    if (i2c_new_master_bus(&bus_cfg, &bus) != ESP_OK) {
        ESP_LOGE(kTag, "i2c_new_master_bus failed");
        return false;
    }
    i2c_bus_ = bus;

    // 1. M5PM1: retry probe for cold battery boot; disable sleep/WDT, enable charge/LDO hold & disable single-click reset.
    bool pm1_found = false;
    for (int i = 0; i < 10; ++i) {
        if (i2c_master_probe(bus, kAddrPm1, 25) == ESP_OK) {
            pm1_found = true;
            break;
        }
        vTaskDelay(pdMS_TO_TICKS(25));
    }
    if (pm1_found) {
        i2c_device_config_t dev_cfg = {};
        dev_cfg.dev_addr_length = I2C_ADDR_BIT_LEN_7;
        dev_cfg.device_address = kAddrPm1;
        dev_cfg.scl_speed_hz = 100000;
        i2c_master_dev_handle_t pm1 = nullptr;
        if (i2c_master_bus_add_device(bus, &dev_cfg, &pm1) == ESP_OK) {
            uint8_t dummy = 0;
            i2c_read_reg(pm1, 0x00, &dummy, 1);
            vTaskDelay(pdMS_TO_TICKS(5));
            for (int r = 0; r < 2; ++r) {
                uint8_t i2c_cfg = 0;
                if (i2c_read_reg(pm1, kPm1I2cCfg, &i2c_cfg, 1)) {
                    i2c_cfg &= ~0x0Fu;
                    i2c_write_u8(pm1, kPm1I2cCfg, i2c_cfg);
                }
            }
            i2c_write_u8(pm1, kPm1WdtCnt, 0);
            uint8_t pwr = 0;
            if (i2c_read_reg(pm1, kPm1PwrCfg, &pwr, 1)) {
                pwr |= (1u << 0) | (1u << 2); // CHG_EN + LDO_EN
                pwr &= ~(1u << 4);            // LED_EN low (matches setPowerLed(false))
                i2c_write_u8(pm1, kPm1PwrCfg, pwr);
                g_bbox.pm1_pwr = pwr;
            }
            uint8_t hold = 0;
            if (i2c_read_reg(pm1, kPm1HoldCfg, &hold, 1)) {
                hold |= (1u << 5); // LDO 3.3V power hold
                i2c_write_u8(pm1, kPm1HoldCfg, hold);
                g_bbox.pm1_hold = hold;
            }
            g_bbox.pm1_ok = 1;
            uint8_t btn1 = 0;
            if (i2c_read_reg(pm1, kPm1BtnCfg1, &btn1, 1)) {
                btn1 |= 0x01; // disable single-click reset (matches hal_pmic.cpp)
                i2c_write_u8(pm1, kPm1BtnCfg1, btn1);
            }
            ESP_LOGI(kTag, "M5PM1 configured (WDT off, LDO hold on, single-reset off)");
        }
    } else {
        ESP_LOGW(kTag, "M5PM1 not detected after retries");
    }

    // 2. M5IOE1 (PY32 MCU): wake with an actual REG_REV (0x02) read (official M5IOE1.cpp notes up to 800ms+ cold-boot delay).
    // Retry both 0x4F/0x6F at 100kHz (and 400kHz fallback) for up to ~2.5s on cold battery power-up.
    uint8_t ioe_addr = 0;
    uint8_t ioe_rev  = 0;
    i2c_master_dev_handle_t ioe = nullptr;
    const uint8_t addrs[2] = {kAddrIoe1A, kAddrIoe1B};
    const uint32_t speeds[2] = {100000, 400000};

    for (int attempt = 0; attempt < 25 && !ioe; ++attempt) {
        for (uint8_t addr : addrs) {
            for (uint32_t spd : speeds) {
                i2c_device_config_t dev_cfg = {};
                dev_cfg.dev_addr_length = I2C_ADDR_BIT_LEN_7;
                dev_cfg.device_address = addr;
                dev_cfg.scl_speed_hz = spd;
                i2c_master_dev_handle_t cand = nullptr;
                if (i2c_master_bus_add_device(bus, &dev_cfg, &cand) != ESP_OK) continue;
                uint8_t rev = 0;
                // First read sends I2C START+reg to wake PY32 from sleep; second read verifies alive.
                i2c_read_reg(cand, kIoeRev, &rev, 1);
                vTaskDelay(pdMS_TO_TICKS(10));
                if (i2c_read_reg(cand, kIoeRev, &rev, 1) && rev != 0 && rev != 0xFF) {
                    ioe = cand;
                    ioe_addr = addr;
                    ioe_rev = rev;
                    ESP_LOGI(kTag, "M5IOE1 woke @ 0x%02X rev=%u speed=%lu Hz (attempt %d)",
                             addr, rev, static_cast<unsigned long>(spd), attempt + 1);
                    break;
                }
                i2c_master_bus_rm_device(cand);
            }
            if (ioe) break;
        }
        if (!ioe) vTaskDelay(pdMS_TO_TICKS(90));
    }

    if (ioe != nullptr) {
        {
            ioe_dev_ = ioe;
            const uint8_t rev = ioe_rev;

            for (int r = 0; r < 2; ++r) {
                uint8_t icfg = 0;
                if (i2c_read_reg(ioe, kIoeI2cCfg, &icfg, 1)) {
                    icfg &= ~0x0Fu; // disable I2C sleep
                    i2c_write_u8(ioe, kIoeI2cCfg, icfg);
                }
            }

            const uint16_t out_mask = kBitMuxCtr | kBitAuEn | kBitTpRst | kBitOledRst | kBitL3bEn | kBitMotorEn | kBitSpkPa;
            for (int retry = 0; retry < 5; ++retry) {
                uint16_t mode = 0, pu = 0, pd = 0, drv = 0;
                i2c_read_u16(ioe, kIoeModeL, mode);
                i2c_read_u16(ioe, kIoePuL, pu);
                i2c_read_u16(ioe, kIoePdL, pd);
                i2c_read_u16(ioe, kIoeDrvL, drv);
                pu &= ~out_mask;
                pd &= ~out_mask;
                drv &= ~out_mask;
                mode |= out_mask;
                i2c_write_u16(ioe, kIoePuL, pu);
                i2c_write_u16(ioe, kIoePdL, pd);
                i2c_write_u16(ioe, kIoeDrvL, drv);
                i2c_write_u16(ioe, kIoeModeL, mode);
                uint16_t verify_mode = 0;
                if (i2c_read_u16(ioe, kIoeModeL, verify_mode) && ((verify_mode & out_mask) == out_mask)) break;
                vTaskDelay(pdMS_TO_TICKS(20));
            }

            // Enable L3B power rail first while keeping OLED_RST & TP_RST low to guarantee clean cold POR.
            uint16_t out = 0;
            i2c_read_u16(ioe, kIoeOutL, out);
            out &= ~out_mask;
            out |= kBitL3bEn | kBitAuEn;
            i2c_write_u16(ioe, kIoeOutL, out);
            vTaskDelay(pdMS_TO_TICKS(80));

            // Release OLED_RST and TP_RST and allow panel/touch power stabilization.
            out |= kBitOledRst | kBitTpRst;
            i2c_write_u16(ioe, kIoeOutL, out);

            for (int retry = 0; retry < 8; ++retry) {
                vTaskDelay(pdMS_TO_TICKS(50));
                uint16_t in_reg = 0, out_reg = 0;
                const bool ok_in  = i2c_read_u16(ioe, kIoeInL, in_reg);
                const bool ok_out = i2c_read_u16(ioe, kIoeOutL, out_reg);
                if (ok_in && ok_out && (in_reg & kBitL3bEn) && (out_reg & kBitOledRst)) break;
                out |= kBitL3bEn | kBitOledRst | kBitTpRst | kBitAuEn;
                i2c_write_u16(ioe, kIoeOutL, out);
            }
            vTaskDelay(pdMS_TO_TICKS(60));
            g_bbox.ioe_addr = ioe_addr;
            i2c_read_u16(ioe, kIoeModeL, g_bbox.ioe_mode);
            i2c_read_u16(ioe, kIoeOutL, g_bbox.ioe_out);
            i2c_read_u16(ioe, kIoeInL, g_bbox.ioe_in);
            ESP_LOGI(kTag, "M5IOE1 @ 0x%02X rev=%u (L3B_EN=1, OLED_RST=1, TP_RST=1 verified)", ioe_addr, rev);
        }
    } else {
        ESP_LOGE(kTag, "M5IOE1 not detected after retries!");
    }

    // 3. Optional CST820 touch detection for tap-to-switch-scene.
    if (i2c_master_probe(bus, kAddrCst820, 20) == ESP_OK) {
        i2c_device_config_t dev_cfg = {};
        dev_cfg.dev_addr_length = I2C_ADDR_BIT_LEN_7;
        dev_cfg.device_address = kAddrCst820;
        dev_cfg.scl_speed_hz = 100000;
        i2c_master_dev_handle_t touch = nullptr;
        if (i2c_master_bus_add_device(bus, &dev_cfg, &touch) == ESP_OK) {
            uint8_t chip_id = 0;
            if (i2c_read_reg(touch, 0xA7, &chip_id, 1) && chip_id != 0) {
                touch_dev_ = touch;
                g_bbox.touch_ok = 1;
                ESP_LOGI(kTag, "CST820 detected (id=0x%02X)", chip_id);
            }
        }
    }
    return true;
}

void Co5300Raw::initStrips()
{
    constexpr int cx = kScreenW / 2;
    constexpr int cy = kScreenH / 2;
    constexpr int r  = kScreenH / 2; // 233
    size_t total = 0;
    for (int s = 0; s < kNumStrips; ++s) {
        const int y0 = s * kStripH;
        const int h  = std::min(kStripH, kScreenH - y0);
        int min_x = kScreenW;
        int max_x = 0;
        for (int row = y0; row < y0 + h; ++row) {
            const int dy = row - cy;
            const int sq = r * r - dy * dy;
            if (sq <= 0) continue;
            const int dx = static_cast<int>(std::sqrt(static_cast<float>(sq)));
            const int xl = std::max(0, cx - dx);
            const int xr = std::min(kScreenW, cx + dx + 1);
            min_x = std::min(min_x, xl);
            max_x = std::max(max_x, xr);
        }
        if (min_x >= max_x) {
            min_x = 0;
            max_x = 2;
        }
        const int ax0 = min_x & ~1;
        const int ax1 = std::min(kScreenW, (max_x + 1) & ~1);
        strips_[s] = {
            static_cast<int16_t>(y0),
            static_cast<int16_t>(h),
            static_cast<int16_t>(ax0),
            static_cast<int16_t>(ax1 - ax0),
        };
        total += static_cast<size_t>(strips_[s].w) * h * sizeof(uint16_t);
    }
    bytes_per_frame_ = total;
}

bool Co5300Raw::initSpi(int spi_clock_hz)
{
    constexpr size_t strip_bytes = static_cast<size_t>(kScreenW) * kStripH * sizeof(uint16_t);
    constexpr auto dma_caps = MALLOC_CAP_INTERNAL | MALLOC_CAP_DMA | MALLOC_CAP_8BIT;
    for (int i = 0; i < kRingSlots; ++i) {
        slots_[i].pixels = static_cast<uint16_t*>(heap_caps_aligned_calloc(32, strip_bytes, 1, dma_caps));
        if (!slots_[i].pixels) {
            ESP_LOGE(kTag, "Failed to allocate internal DMA strip slot %d (%u bytes)", i, static_cast<unsigned>(strip_bytes));
            return false;
        }
    }

    spi_bus_config_t bus_cfg = {};
    bus_cfg.sclk_io_num = kPinSclk;
    bus_cfg.data0_io_num = kPinIo0;
    bus_cfg.data1_io_num = kPinIo1;
    bus_cfg.data2_io_num = kPinIo2;
    bus_cfg.data3_io_num = kPinIo3;
    bus_cfg.max_transfer_sz = static_cast<int>(strip_bytes);
    bus_cfg.flags = SPICOMMON_BUSFLAG_MASTER | SPICOMMON_BUSFLAG_QUAD;

    esp_err_t err = spi_bus_initialize(SPI2_HOST, &bus_cfg, SPI_DMA_CH_AUTO);
    if (err != ESP_OK) {
        ESP_LOGE(kTag, "spi_bus_initialize failed: %s", esp_err_to_name(err));
        return false;
    }

    spi_device_interface_config_t dev_cfg = {};
    dev_cfg.command_bits = 8;
    dev_cfg.address_bits = 24;
    dev_cfg.dummy_bits = 0;
    dev_cfg.mode = 0;
    dev_cfg.clock_speed_hz = spi_clock_hz;
    dev_cfg.spics_io_num = kPinCs;
    dev_cfg.cs_ena_pretrans = 4;  // 50 ns CS setup (artifact-free left edges @ 80 MHz)
    dev_cfg.cs_ena_posttrans = 4; // 50 ns CS hold
    dev_cfg.flags = SPI_DEVICE_HALFDUPLEX;
    dev_cfg.queue_size = kRingSlots * 3 + 2;

    spi_device_handle_t spi = nullptr;
    err = spi_bus_add_device(SPI2_HOST, &dev_cfg, &spi);
    if (err != ESP_OK) {
        ESP_LOGE(kTag, "spi_bus_add_device failed: %s", esp_err_to_name(err));
        return false;
    }
    // Sharper 80 MHz edges across ESP32-S3 GPIO matrix.
    gpio_set_drive_capability(kPinSclk, GPIO_DRIVE_CAP_3);
    gpio_set_drive_capability(kPinIo0,  GPIO_DRIVE_CAP_3);
    gpio_set_drive_capability(kPinIo1,  GPIO_DRIVE_CAP_3);
    gpio_set_drive_capability(kPinIo2,  GPIO_DRIVE_CAP_3);
    gpio_set_drive_capability(kPinIo3,  GPIO_DRIVE_CAP_3);
    gpio_set_drive_capability(kPinCs,   GPIO_DRIVE_CAP_3);
    spi_dev_ = spi;
    int khz = 0;
    spi_device_get_actual_freq(spi, &khz);
    actual_spi_hz_ = khz * 1000;
    ESP_LOGI(kTag, "SPI2 QSPI ready: actual=%d Hz, %d x %u B internal DMA ring (frame=%u B)",
             actual_spi_hz_, kRingSlots, static_cast<unsigned>(strip_bytes), static_cast<unsigned>(bytes_per_frame_));
    return true;
}

void Co5300Raw::sendCmdBlocking(uint8_t cmd, const uint8_t* data, size_t len)
{
    spi_transaction_t t = {};
    t.cmd = 0x02;
    t.addr = static_cast<uint32_t>(cmd) << 8;
    if (len > 0) {
        t.flags = SPI_TRANS_USE_TXDATA;
        t.length = len * 8;
        std::memcpy(t.tx_data, data, std::min<size_t>(len, 4));
    }
    spi_device_polling_transmit(static_cast<spi_device_handle_t>(spi_dev_), &t);
}

bool Co5300Raw::initPanel()
{
    // CO5300 init sequence matching M5StopWatch hardware.
    sendCmdBlocking(0x11, nullptr, 0); // Sleep out
    vTaskDelay(pdMS_TO_TICKS(150));

    const uint8_t colmod = 0x55; // RGB565 16-bit
    sendCmdBlocking(0x3A, &colmod, 1);

    const uint8_t c4 = 0x80;
    sendCmdBlocking(0xC4, &c4, 1);

    const uint8_t te_on = 0x80;
    sendCmdBlocking(0x35, &te_on, 1);

    const uint8_t te_line[2] = {0x01, 0x7C}; // scanline 380
    sendCmdBlocking(0x44, te_line, 2);

    const uint8_t ctrl = 0x20;
    sendCmdBlocking(0x53, &ctrl, 1);

    sendCmdBlocking(0x20, nullptr, 0); // Inversion off

    const uint8_t madctl = 0x00;
    sendCmdBlocking(0x36, &madctl, 1);

    const uint8_t bri = 0xD8; // ~85%
    sendCmdBlocking(0x51, &bri, 1);

    // Clear entire 480x480 GRAM (including x=0..5/474..479 & rounded corners) before turning panel on.
    if (slots_[0].pixels) {
        std::memset(slots_[0].pixels, 0, 480u * 30u * sizeof(uint16_t));
        auto spi = static_cast<spi_device_handle_t>(spi_dev_);
        for (uint16_t y = 0; y < 480; y += 30) {
            const uint16_t ye = static_cast<uint16_t>(y + 29);
            const uint8_t caset[4] = {0x00, 0x00, 0x01, 0xDF}; // 0..479
            const uint8_t raset[4] = {static_cast<uint8_t>(y >> 8), static_cast<uint8_t>(y & 0xFF),
                                      static_cast<uint8_t>(ye >> 8), static_cast<uint8_t>(ye & 0xFF)};
            sendCmdBlocking(0x2A, caset, 4);
            sendCmdBlocking(0x2B, raset, 4);
            spi_transaction_t t = {};
            t.flags = SPI_TRANS_MODE_QIO | SPI_TRANS_DMA_BUFFER_ALIGN_MANUAL;
            t.cmd = 0x32;
            t.addr = 0x002C00;
            t.length = 480u * 30u * 16u;
            t.tx_buffer = slots_[0].pixels;
            spi_device_polling_transmit(spi, &t);
        }
    }

    sendCmdBlocking(0x29, nullptr, 0); // Display on
    vTaskDelay(pdMS_TO_TICKS(20));

    ESP_LOGI(kTag, "CO5300 initialized (468x466 RGB565, TE scanline=380)");
    return true;
}

bool Co5300Raw::initTe()
{
    gpio_config_t io = {};
    io.pin_bit_mask = 1ULL << kPinTe;
    io.mode = GPIO_MODE_INPUT;
    io.pull_up_en = GPIO_PULLUP_ENABLE;
    io.intr_type = GPIO_INTR_POSEDGE;
    if (gpio_config(&io) != ESP_OK) return false;

    g_te_sem = xSemaphoreCreateBinaryStatic(&g_te_sem_buf);
    if (!g_te_sem) return false;

    const esp_err_t svc = gpio_install_isr_service(0);
    if (svc != ESP_OK && svc != ESP_ERR_INVALID_STATE) return false;
    if (gpio_isr_handler_add(kPinTe, te_isr, nullptr) != ESP_OK) return false;

    te_attached_ = true;
    last_te_sample_us_ = static_cast<uint64_t>(esp_timer_get_time());
    last_te_edges_ = g_te_edges.load(std::memory_order_relaxed);
    ESP_LOGI(kTag, "TE rising-edge ISR attached on GPIO%d", static_cast<int>(kPinTe));
    return true;
}

void Co5300Raw::setBrightness(uint8_t val)
{
    uint32_t drain_us = 0;
    drainAll(drain_us);
    sendCmdBlocking(0x51, &val, 1);
}

void Co5300Raw::setSpeakerPa(bool enable)
{
    if (!ioe_dev_) return;
    auto ioe = static_cast<i2c_master_dev_handle_t>(ioe_dev_);
    uint16_t out = 0;
    if (!i2c_read_u16(ioe, kIoeOutL, out)) return;
    if (enable) out |= (kBitAuEn | kBitSpkPa);
    else out &= ~kBitSpkPa;
    i2c_write_u16(ioe, kIoeOutL, out);
}

void Co5300Raw::beginFrame(bool wait_te, uint32_t& out_wait_te_us)
{
    out_wait_te_us = 0;
    if (!wait_te || !te_attached_) return;
    // Wait for pending DMA to finish before starting a TE-locked frame.
    uint32_t dummy = 0;
    drainAll(dummy);
    xSemaphoreTake(g_te_sem, 0);
    const int64_t t0 = esp_timer_get_time();
    xSemaphoreTake(g_te_sem, pdMS_TO_TICKS(25));
    out_wait_te_us = static_cast<uint32_t>(esp_timer_get_time() - t0);
}

void Co5300Raw::retireSlot(int slot_idx, uint32_t& out_wait_us)
{
    Slot& s = slots_[slot_idx];
    if (s.pending == 0) return;
    const int64_t t0 = esp_timer_get_time();
    auto spi = static_cast<spi_device_handle_t>(spi_dev_);
    spi_transaction_t* done = nullptr;
    while (s.pending > 0) {
        spi_device_get_trans_result(spi, &done, portMAX_DELAY);
        --s.pending;
    }
    out_wait_us += static_cast<uint32_t>(esp_timer_get_time() - t0);
}

uint16_t* Co5300Raw::acquireSlot(int slot_idx, uint32_t& out_wait_us)
{
    retireSlot(slot_idx, out_wait_us);
    return slots_[slot_idx].pixels;
}

void Co5300Raw::submitStrip(int slot_idx, int strip_idx)
{
    Slot& slot = slots_[slot_idx];
    const StripGeom& g = strips_[strip_idx];
    const uint16_t xs = static_cast<uint16_t>(g.x0 + kOffsetX);
    const uint16_t xe = static_cast<uint16_t>(g.x0 + g.w - 1 + kOffsetX);
    const uint16_t ys = static_cast<uint16_t>(g.y0 + kOffsetY);
    const uint16_t ye = static_cast<uint16_t>(g.y0 + g.h - 1 + kOffsetY);

    auto spi = static_cast<spi_device_handle_t>(spi_dev_);

    const bool need_caset = (g.x0 != last_caset_x0_ || g.w != last_caset_w_);
    int count = 0;
    if (need_caset) {
        slot.caset = {};
        slot.caset.flags = SPI_TRANS_USE_TXDATA;
        slot.caset.cmd = 0x02;
        slot.caset.addr = 0x002A00;
        slot.caset.length = 32;
        slot.caset.tx_data[0] = static_cast<uint8_t>(xs >> 8);
        slot.caset.tx_data[1] = static_cast<uint8_t>(xs & 0xFFu);
        slot.caset.tx_data[2] = static_cast<uint8_t>(xe >> 8);
        slot.caset.tx_data[3] = static_cast<uint8_t>(xe & 0xFFu);
        spi_device_queue_trans(spi, &slot.caset, portMAX_DELAY);
        last_caset_x0_ = g.x0;
        last_caset_w_ = g.w;
        ++count;
    }

    slot.raset = {};
    slot.raset.flags = SPI_TRANS_USE_TXDATA;
    slot.raset.cmd = 0x02;
    slot.raset.addr = 0x002B00;
    slot.raset.length = 32;
    slot.raset.tx_data[0] = static_cast<uint8_t>(ys >> 8);
    slot.raset.tx_data[1] = static_cast<uint8_t>(ys & 0xFFu);
    slot.raset.tx_data[2] = static_cast<uint8_t>(ye >> 8);
    slot.raset.tx_data[3] = static_cast<uint8_t>(ye & 0xFFu);

    slot.ramwr = {};
    slot.ramwr.flags = SPI_TRANS_MODE_QIO | SPI_TRANS_DMA_BUFFER_ALIGN_MANUAL;
    slot.ramwr.cmd = 0x32;
    slot.ramwr.addr = 0x002C00;
    slot.ramwr.length = static_cast<size_t>(g.w) * static_cast<size_t>(g.h) * 16u;
    slot.ramwr.tx_buffer = slot.pixels;

    spi_device_queue_trans(spi, &slot.raset, portMAX_DELAY);
    spi_device_queue_trans(spi, &slot.ramwr, portMAX_DELAY);
    slot.pending = count + 2;
}

void Co5300Raw::drainAll(uint32_t& out_drain_us)
{
    auto spi = static_cast<spi_device_handle_t>(spi_dev_);
    int total_pending = 0;
    for (int i = 0; i < kRingSlots; ++i) total_pending += slots_[i].pending;
    if (total_pending == 0) return;

    const int64_t t0 = esp_timer_get_time();
    spi_transaction_t* done = nullptr;
    while (total_pending > 0) {
        spi_device_get_trans_result(spi, &done, portMAX_DELAY);
        --total_pending;
    }
    for (int i = 0; i < kRingSlots; ++i) slots_[i].pending = 0;
    next_strip_seq_ = 0;
    last_caset_x0_ = -1;
    last_caset_w_ = -1;
    out_drain_us += static_cast<uint32_t>(esp_timer_get_time() - t0);
}

float Co5300Raw::sampleTeHz()
{
    if (!te_attached_) return 0.0f;
    const uint64_t now = static_cast<uint64_t>(esp_timer_get_time());
    const uint64_t span = now - last_te_sample_us_;
    if (span == 0) return 0.0f;
    const uint32_t edges = g_te_edges.load(std::memory_order_relaxed);
    const float hz = 1000000.0f * static_cast<float>(edges - last_te_edges_) / static_cast<float>(span);
    last_te_edges_ = edges;
    last_te_sample_us_ = now;
    return hz;
}

InputEvent Co5300Raw::pollInput(uint64_t now_us, TouchState& out_touch)
{
    out_touch.dx = 0;
    out_touch.dy = 0;

    const bool a = (gpio_get_level(kPinBtnA) == 0);
    const bool b = (gpio_get_level(kPinBtnB) == 0);
    const bool a_edge = a && !last_btn_a_;
    const bool b_edge = b && !last_btn_b_;
    last_btn_a_ = a;
    last_btn_b_ = b;
    if (a_edge) return InputEvent::PrevScene;
    if (b_edge) return InputEvent::NextScene;

    if (touch_dev_ && now_us - last_touch_poll_us_ >= 16000) {
        last_touch_poll_us_ = now_us;
        uint8_t buf[7] = {};
        if (i2c_read_reg(static_cast<i2c_master_dev_handle_t>(touch_dev_), 0x00, buf, 7)) {
            const uint8_t fingers = buf[2];
            const uint8_t event = (buf[3] & 0xC0u) >> 6;
            const bool pressed = (fingers > 0 && (event == 0 || event == 2));
            const int16_t tx = static_cast<int16_t>(((buf[3] & 0x0Fu) << 8) | buf[4]);
            const int16_t ty = static_cast<int16_t>(((buf[5] & 0x0Fu) << 8) | buf[6]);
            InputEvent ev = InputEvent::None;
            if (pressed) {
                if (last_touch_) {
                    out_touch.dx = static_cast<int16_t>(tx - last_tx_);
                    out_touch.dy = static_cast<int16_t>(ty - last_ty_);
                }
                last_tx_ = tx;
                last_ty_ = ty;
            }
            last_touch_ = pressed;
            out_touch.pressed = pressed;
            out_touch.x = tx;
            out_touch.y = ty;
            if (ev != InputEvent::None) return ev;
        }
    } else {
        out_touch.pressed = last_touch_;
        out_touch.x = last_tx_;
        out_touch.y = last_ty_;
    }
    return InputEvent::None;
}

} // namespace raw_hw
