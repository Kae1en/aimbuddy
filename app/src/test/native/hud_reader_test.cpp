#include "core/hud_reader.h"

#include "test_harness.h"

#include <vector>

using aimbuddy::PixelRect;
using aimbuddy::defaultHealthBar;
using aimbuddy::pixelRectFromFractions;
using aimbuddy::readBarFraction;
using aimbuddy::valueFromFraction;

namespace {

/// A block of pixels of the given size, all dark.
std::vector<uint8_t> darkBlock(int width, int height) {
    return std::vector<uint8_t>(static_cast<size_t>(width) * height * 4, 0);
}

/// Lights the columns from 0 up to (not including) `litColumns`, on every row.
void lightColumns(std::vector<uint8_t>& block, int width, int height, int litColumns) {
    for (int row = 0; row < height; ++row) {
        for (int column = 0; column < litColumns; ++column) {
            const size_t at = (static_cast<size_t>(row) * width + column) * 4;
            block[at + 0] = 255;
            block[at + 1] = 255;
            block[at + 2] = 255;
            block[at + 3] = 255;
        }
    }
}

}  // namespace

// A full bar reads as all of it, and tells the number for a full health pool.
TEST(hud_reader_reads_a_full_bar) {
    const int width = 100;
    const int height = 8;
    std::vector<uint8_t> block = darkBlock(width, height);
    lightColumns(block, width, height, width);

    const PixelRect rect{0, 0, width, height};
    const float fraction = readBarFraction(block.data(), width * 4, rect);
    CHECK_NEAR(fraction, 1.0f, 1e-4f);
    CHECK(valueFromFraction(fraction, 200) == 200);
}

// Half a bar reads as half, which is what a full health bar at half health looks like.
TEST(hud_reader_reads_a_partial_bar) {
    const int width = 100;
    const int height = 8;
    std::vector<uint8_t> block = darkBlock(width, height);
    lightColumns(block, width, height, 45);

    const PixelRect rect{0, 0, width, height};
    const float fraction = readBarFraction(block.data(), width * 4, rect);
    CHECK_NEAR(fraction, 0.45f, 0.01f);
    CHECK(valueFromFraction(fraction, 200) == 90);
}

// An empty bar has no lit column at its left edge, so there is no reading rather than a zero that a HUD
// would show as a real health of zero.
TEST(hud_reader_reports_nothing_for_an_empty_bar) {
    const int width = 100;
    const int height = 8;
    std::vector<uint8_t> block = darkBlock(width, height);

    const PixelRect rect{0, 0, width, height};
    CHECK(readBarFraction(block.data(), width * 4, rect) < 0.0f);
    CHECK(valueFromFraction(-1.0f, 200) == -1);
}

// Bright pixels that are not anchored to the left edge are not the bar: a number printed to the right of
// the fill, or a bright patch of scenery behind the bar, must not inflate the reading.
TEST(hud_reader_ignores_bright_pixels_away_from_the_fill) {
    const int width = 100;
    const int height = 8;
    std::vector<uint8_t> block = darkBlock(width, height);
    lightColumns(block, width, height, 30);
    for (int row = 0; row < height; ++row) {
        for (int column = 70; column < 90; ++column) {
            const size_t at = (static_cast<size_t>(row) * width + column) * 4;
            block[at + 0] = 255;
            block[at + 1] = 255;
            block[at + 2] = 255;
            block[at + 3] = 255;
        }
    }

    const PixelRect rect{0, 0, width, height};
    const float fraction = readBarFraction(block.data(), width * 4, rect);
    CHECK_NEAR(fraction, 0.30f, 0.01f);
}

// A row broken by a shadow does not shorten the bar: the longest run over the rows decides.
TEST(hud_reader_takes_the_longest_row) {
    const int width = 100;
    const int height = 8;
    std::vector<uint8_t> block = darkBlock(width, height);
    lightColumns(block, width, height, 60);
    for (int column = 20; column < 60; ++column) {   // a dark band over one row only
        const size_t at = (static_cast<size_t>(2) * width + column) * 4;
        block[at + 0] = 0;
        block[at + 1] = 0;
        block[at + 2] = 0;
    }

    const PixelRect rect{0, 0, width, height};
    CHECK_NEAR(readBarFraction(block.data(), width * 4, rect), 0.60f, 0.01f);
}

// One bright row through an otherwise dark block is something crossing the strip, not the bar: a bar lights
// the left edge of most of its rows.
TEST(hud_reader_needs_a_solid_block_to_call_it_a_bar) {
    const int width = 100;
    const int height = 8;
    std::vector<uint8_t> block = darkBlock(width, height);
    for (int column = 0; column < 40; ++column) {
        const size_t at = (static_cast<size_t>(3) * width + column) * 4;
        block[at + 0] = 255;
        block[at + 1] = 255;
        block[at + 2] = 255;
    }

    const PixelRect rect{0, 0, width, height};
    CHECK(readBarFraction(block.data(), width * 4, rect) < 0.0f);
}

// The bar's place in a real capture: the fractions of a 2400x1080 screen land on a strip of the 1600x720 image.
TEST(hud_reader_places_the_health_bar_in_a_capture) {
    const PixelRect block = pixelRectFromFractions(defaultHealthBar(), 1600, 720);
    CHECK(block.isValid());
    // The bar's track runs x 866..1264, y 1026..1034 of a 2400x1080 screen; the capture is two thirds of that,
    // and the block starts at the first lit column of a full bar (867).
    CHECK(block.x >= 575 && block.x <= 580);
    CHECK(block.width >= 262 && block.width <= 268);
    CHECK(block.y >= 679 && block.y <= 684);
    CHECK(block.height >= 7 && block.height <= 12);
}

// A frame too small for the strip, or no strip at all, gives no reading rather than reading out of bounds.
TEST(hud_reader_is_safe_without_a_strip) {
    const PixelRect rect{0, 0, 0, 0};
    CHECK(readBarFraction(nullptr, 0, rect) < 0.0f);
    const std::vector<uint8_t> block = darkBlock(4, 4);
    CHECK(readBarFraction(block.data(), 4, rect) < 0.0f);
    CHECK(!pixelRectFromFractions(defaultHealthBar(), 0, 0).isValid());
}
