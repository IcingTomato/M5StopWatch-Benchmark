#include "imu_tilt.h"

#include <driver/i2c_master.h>
#include <esp_log.h>
#include <esp_rom_sys.h>
#include <esp_timer.h>
#include <cmath>
#include <cstring>

extern "C" {
#include "bmi2.h"
#include "bmi270.h"
}

namespace imu_tilt {

namespace {

constexpr const char* kTag = "IMU_TILT";
constexpr uint8_t kBmi270Addr = 0x68;
constexpr float kMaxTiltRad = 0.55f; // ~31.5 deg maps to full parallax +/-1.0

struct BusCtx {
    i2c_master_dev_handle_t dev = nullptr;
};

BusCtx g_ctx{};
struct bmi2_dev g_bmi{};

BMI2_INTF_RETURN_TYPE bmi_i2c_read(uint8_t reg_addr, uint8_t* reg_data, uint32_t len, void* intf_ptr)
{
    auto* ctx = static_cast<BusCtx*>(intf_ptr);
    if (!ctx || !ctx->dev || !reg_data || len == 0) return BMI2_E_COM_FAIL;
    const esp_err_t err = i2c_master_transmit_receive(ctx->dev, &reg_addr, 1, reg_data, len, 50);
    return (err == ESP_OK) ? BMI2_OK : BMI2_E_COM_FAIL;
}

BMI2_INTF_RETURN_TYPE bmi_i2c_write(uint8_t reg_addr, const uint8_t* reg_data, uint32_t len, void* intf_ptr)
{
    auto* ctx = static_cast<BusCtx*>(intf_ptr);
    if (!ctx || !ctx->dev || !reg_data || len == 0) return BMI2_E_COM_FAIL;
    uint8_t stack_buf[64];
    if (len + 1 <= sizeof(stack_buf)) {
        stack_buf[0] = reg_addr;
        std::memcpy(stack_buf + 1, reg_data, len);
        return (i2c_master_transmit(ctx->dev, stack_buf, len + 1, 50) == ESP_OK) ? BMI2_OK : BMI2_E_COM_FAIL;
    }
    // Config file burst write fallback (unused when read_write_len <= 32, kept safe).
    uint8_t* heap_buf = static_cast<uint8_t*>(malloc(len + 1));
    if (!heap_buf) return BMI2_E_COM_FAIL;
    heap_buf[0] = reg_addr;
    std::memcpy(heap_buf + 1, reg_data, len);
    const esp_err_t err = i2c_master_transmit(ctx->dev, heap_buf, len + 1, 100);
    free(heap_buf);
    return (err == ESP_OK) ? BMI2_OK : BMI2_E_COM_FAIL;
}

void bmi_delay_us(uint32_t period, void*)
{
    if (period > 0) esp_rom_delay_us(period);
}

static inline float clampf(float v, float lo, float hi)
{
    return v < lo ? lo : (v > hi ? hi : v);
}

} // namespace

bool ImuTilt::init(void* i2c_bus_handle)
{
    if (!i2c_bus_handle) return false;
    auto bus = static_cast<i2c_master_bus_handle_t>(i2c_bus_handle);

    if (i2c_master_probe(bus, kBmi270Addr, 30) != ESP_OK) {
        ESP_LOGW(kTag, "BMI270 not found at 0x%02X", kBmi270Addr);
        return false;
    }

    i2c_device_config_t cfg = {};
    cfg.dev_addr_length = I2C_ADDR_BIT_LEN_7;
    cfg.device_address = kBmi270Addr;
    cfg.scl_speed_hz = 400000;
    i2c_master_dev_handle_t dev = nullptr;
    if (i2c_master_bus_add_device(bus, &cfg, &dev) != ESP_OK) {
        ESP_LOGE(kTag, "Failed to add BMI270 I2C device");
        return false;
    }
    dev_handle_ = dev;
    g_ctx.dev = dev;

    std::memset(&g_bmi, 0, sizeof(g_bmi));
    g_bmi.intf = BMI2_I2C_INTF;
    g_bmi.read = bmi_i2c_read;
    g_bmi.write = bmi_i2c_write;
    g_bmi.delay_us = bmi_delay_us;
    g_bmi.intf_ptr = &g_ctx;
    g_bmi.read_write_len = 32;
    g_bmi.config_file_ptr = nullptr;

    int8_t rslt = bmi270_init(&g_bmi);
    if (rslt != BMI2_OK) {
        ESP_LOGE(kTag, "bmi270_init failed: %d (chip_id=0x%02X)", rslt, g_bmi.chip_id);
        return false;
    }

    struct bmi2_sens_config sc[2] = {};
    sc[0].type = BMI2_ACCEL;
    sc[0].cfg.acc.odr = BMI2_ACC_ODR_100HZ;
    sc[0].cfg.acc.range = BMI2_ACC_RANGE_4G;
    sc[0].cfg.acc.bwp = BMI2_ACC_OSR2_AVG2;
    sc[0].cfg.acc.filter_perf = BMI2_PERF_OPT_MODE;

    sc[1].type = BMI2_GYRO;
    sc[1].cfg.gyr.odr = BMI2_GYR_ODR_100HZ;
    sc[1].cfg.gyr.range = BMI2_GYR_RANGE_500;
    sc[1].cfg.gyr.bwp = BMI2_GYR_OSR2_MODE;
    sc[1].cfg.gyr.filter_perf = BMI2_PERF_OPT_MODE;
    sc[1].cfg.gyr.noise_perf = BMI2_PERF_OPT_MODE;
    sc[1].cfg.gyr.ois_range = BMI2_GYR_OIS_2000;

    rslt = bmi2_set_sensor_config(sc, 2, &g_bmi);
    if (rslt != BMI2_OK) {
        ESP_LOGE(kTag, "bmi2_set_sensor_config failed: %d", rslt);
        return false;
    }

    uint8_t sens_list[2] = {BMI2_ACCEL, BMI2_GYRO};
    rslt = bmi2_sensor_enable(sens_list, 2, &g_bmi);
    if (rslt != BMI2_OK) {
        ESP_LOGE(kTag, "bmi2_sensor_enable failed: %d", rslt);
        return false;
    }

    ok_ = true;
    last_.ok = true;
    ESP_LOGI(kTag, "BMI270 ready @ 0x%02X (chip_id=0x%02X, accel+gyro 100 Hz)", kBmi270Addr, g_bmi.chip_id);
    return true;
}

void ImuTilt::recalibrate()
{
    has_zero_ = false;
    gyro_imp_yaw_ = 0.0f;
    gyro_imp_pitch_ = 0.0f;
}

Sample ImuTilt::update(float dt_s)
{
    if (!ok_) return last_;
    const uint64_t now_us = static_cast<uint64_t>(esp_timer_get_time());
    // Sample at most ~100 Hz (matching ODR) to keep I2C overhead tiny.
    if (now_us - last_read_us_ < 10000) return last_;
    last_read_us_ = now_us;

    struct bmi2_sens_data data = {};
    if (bmi2_get_sensor_data(&data, &g_bmi) != BMI2_OK) return last_;

    // Watch axis orientation matches hal_imu.cpp (swapped X/Y).
    const float ax = static_cast<float>(data.acc.y) / 8192.0f;  // +/-4G -> 8192 LSB/g
    const float ay = static_cast<float>(data.acc.x) / 8192.0f;
    const float az = static_cast<float>(data.acc.z) / 8192.0f;
    const float gx = static_cast<float>(data.gyr.y) / 65.536f;  // +/-500 dps -> 65.536 LSB/dps
    const float gy = static_cast<float>(data.gyr.x) / 65.536f;
    const float gz = static_cast<float>(data.gyr.z) / 65.536f;

    const float dt = clampf(dt_s, 0.005f, 0.1f);
    // Accelerometer tilt angles (radians).
    const float acc_roll = std::atan2(ax, std::sqrt(ay * ay + az * az) + 1e-5f);
    const float acc_pitch = std::atan2(ay, std::sqrt(ax * ax + az * az) + 1e-5f);

    if (!has_zero_) {
        zero_roll_ = acc_roll;
        zero_pitch_ = acc_pitch;
        roll_ = acc_roll;
        pitch_ = acc_pitch;
        has_zero_ = true;
    }

    // Complementary filter: responsive gyro integration + drift-free accel pull.
    constexpr float kDegToRad = 0.0174532925f;
    roll_ = 0.94f * (roll_ + gy * kDegToRad * dt) + 0.06f * acc_roll;
    pitch_ = 0.94f * (pitch_ - gx * kDegToRad * dt) + 0.06f * acc_pitch;

    // Gentle drift adaptation toward current natural wrist posture when still.
    const float gyro_mag = std::fabs(gx) + std::fabs(gy) + std::fabs(gz);
    if (gyro_mag < 12.0f) {
        const float adapt = 0.003f;
        zero_roll_ = zero_roll_ * (1.0f - adapt) + roll_ * adapt;
        zero_pitch_ = zero_pitch_ * (1.0f - adapt) + pitch_ * adapt;
    }

    // Short wrist-flick gyro impulse decays back smoothly for snappy feel.
    gyro_imp_yaw_ = clampf(gyro_imp_yaw_ * 0.88f + gy * 0.0022f, -0.45f, 0.45f);
    gyro_imp_pitch_ = clampf(gyro_imp_pitch_ * 0.88f - gx * 0.0022f, -0.45f, 0.45f);

    const float rel_roll = roll_ - zero_roll_;
    const float rel_pitch = pitch_ - zero_pitch_;
    const float tgt_yaw = clampf(rel_roll / kMaxTiltRad + gyro_imp_yaw_, -1.0f, 1.0f);
    const float tgt_pitch = clampf(rel_pitch / kMaxTiltRad + gyro_imp_pitch_, -1.0f, 1.0f);

    yaw_out_ += (tgt_yaw - yaw_out_) * 0.25f;
    pitch_out_ += (tgt_pitch - pitch_out_) * 0.25f;

    last_.ok = true;
    last_.ax_g = ax;
    last_.ay_g = ay;
    last_.az_g = az;
    last_.gx_dps = gx;
    last_.gy_dps = gy;
    last_.gz_dps = gz;
    last_.roll_rad = rel_roll;
    last_.pitch_rad = rel_pitch;
    last_.yaw_norm = yaw_out_;
    last_.pitch_norm = pitch_out_;
    return last_;
}

} // namespace imu_tilt
