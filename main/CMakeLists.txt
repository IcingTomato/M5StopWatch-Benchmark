idf_component_register(
    SRCS
        "main.cpp"
        "clay_engine.cpp"
        "co5300_raw.cpp"
        "imu_tilt.cpp"
        "bmi270/bmi2.c"
        "bmi270/bmi270.c"
    INCLUDE_DIRS
        "."
        "bmi270"
    REQUIRES
        esp_driver_spi
        esp_driver_i2c
        esp_driver_gpio
        esp_driver_usb_serial_jtag
        esp_timer
        nvs_flash
)

target_compile_options(${COMPONENT_LIB} PRIVATE -O3 -ffast-math -fno-exceptions -fno-rtti)
