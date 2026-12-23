#pragma once

#include <cstdint>

namespace hud {

// Tiny zero-dependency 5x7 uppercase/digit/symbol bitmap font renderer targeting a horizontal strip.
void drawTextInStrip(uint16_t* dst, int sx, int sy, int sw, int sh,
                     int tx, int ty, int scale, const char* text,
                     uint16_t fg_be, bool shadow = true);

void fillRectInStrip(uint16_t* dst, int sx, int sy, int sw, int sh,
                     int rx, int ry, int rw, int rh, uint16_t color_be, bool darken_50 = false);

} // namespace hud
