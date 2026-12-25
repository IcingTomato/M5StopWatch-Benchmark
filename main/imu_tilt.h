#pragma once

#include <cstdint>

namespace imu_tilt {

struct Sample {
    bool ok = false;
    float ax_g = 0.0f;
    float ay_g = 0.0f;
    float az_g = 1.0f;
    float gx_dps = 0.0f;
    float gy_dps = 0.0f;
    float gz_dps = 0.0f;
    // Filtered relative watch tilt (radians) and normalized -1..1 parallax.
    float roll_rad = 0.0f;
    float pitch_rad = 0.0f;
    float yaw_norm = 0.0f;
    float pitch_norm = 0.0f;
};

class ImuTilt {
public:
    bool init(void* i2c_bus_handle);
    bool available() const { return ok_; }
    void recalibrate();
    Sample update(float dt_s);

private:
    bool ok_ = false;
    void* dev_handle_ = nullptr;
    bool has_zero_ = false;
    float zero_roll_ = 0.0f;
    float zero_pitch_ = 0.0f;
    float roll_ = 0.0f;
    float pitch_ = 0.0f;
    float yaw_out_ = 0.0f;
    float pitch_out_ = 0.0f;
    float gyro_imp_yaw_ = 0.0f;
    float gyro_imp_pitch_ = 0.0f;
    Sample last_{};
    uint64_t last_read_us_ = 0;
};

} // namespace imu_tilt
