#ifndef AIMBUDDY_CORE_HUD_READER_H
#define AIMBUDDY_CORE_HUD_READER_H

#include <algorithm>
#include <cstddef>
#include <cstdint>

namespace aimbuddy {

/**
 * Reads one value off the game's fixed HUD, out of the captured frame.
 *
 * The HUD is drawn in the same picture the frame holds, so a number that the game shows on screen is
 * already in our hands; the only work is finding it in a known place and turning pixels into a value.
 * The elements are pinned by the game, so their places are constants measured once from a real frame
 * and kept as fractions of the screen, which survive any capture size.
 *
 * What can be read this way is what is drawn as a shape rather than as text: a bar's fill says a
 * fraction of the value, and a fraction of a known maximum is the number. A readout drawn as digits
 * needs a reader for the glyphs, which is a separate job.
 */

/// Where the player's health bar sits, as fractions of the screen.
struct HealthBarGeometry {
    float left;
    float top;
    float right;
    float bottom;
};

/**
 * The health bar of Free Fire MAX, measured from a real match frame at 2400x1080: the dark track runs
 * x 866 to 1264 across y 1026 to 1034, and the white fill grows from its left edge. The block starts at
 * the first lit column of a full bar (867) rather than at the track's anti-aliased edge, because the fill
 * has to be found at the block's own left edge for a row to count. A short margin above and below covers
 * the bar's height on a capture whose rows round differently.
 */
inline HealthBarGeometry defaultHealthBar() {
    return HealthBarGeometry{867.0f / 2400.0f, 1023.0f / 1080.0f, 1265.0f / 2400.0f, 1037.0f / 1080.0f};
}

/// A block of pixels, in the frame it was copied from.
struct PixelRect {
    int x = 0;
    int y = 0;
    int width = 0;
    int height = 0;

    bool isValid() const { return width > 0 && height > 0; }
};

/// Turns a bar's place on the screen into the block of pixels to copy, held inside a frame of this size.
inline PixelRect pixelRectFromFractions(const HealthBarGeometry& bar, int frameWidth, int frameHeight) {
    PixelRect rect;
    if (frameWidth <= 0 || frameHeight <= 0) {
        return rect;
    }
    const int left = std::clamp(static_cast<int>(bar.left * static_cast<float>(frameWidth) + 0.5f), 0, frameWidth - 1);
    const int top = std::clamp(static_cast<int>(bar.top * static_cast<float>(frameHeight) + 0.5f), 0, frameHeight - 1);
    const int right = std::clamp(static_cast<int>(bar.right * static_cast<float>(frameWidth) + 0.5f), left + 1, frameWidth);
    const int bottom = std::clamp(static_cast<int>(bar.bottom * static_cast<float>(frameHeight) + 0.5f), top + 1, frameHeight);
    rect.x = left;
    rect.y = top;
    rect.width = right - left;
    rect.height = bottom - top;
    return rect;
}

/**
 * How much of a left-anchored bar is lit, from 0 to 1, or -1 when no bar was found in the block.
 *
 * The fill starts at the block's left edge and runs right until the bar is no longer bright, so the
 * fill is read as a run and not as a count of bright pixels: a number printed over the bar, or anything
 * bright behind it, cannot inflate the value. A row only counts if its left edge is lit, and most of the
 * block's rows have to count before it is called a bar at all, which is what a partly-filled bar looks
 * like and what a stray bright patch elsewhere does not. The longest run over the rows is taken, so one
 * row crossed by a shadow does not shorten the reading.
 *
 * `gapTolerance` is how many dark pixels a run may step over and keep going, for the anti-aliased seam
 * where the fill meets the track.
 */
inline float readBarFraction(const uint8_t* rgba, int strideBytes, const PixelRect& block, int brightThreshold = 150,
                             int gapTolerance = 2) {
    if (rgba == nullptr || !block.isValid() || strideBytes < block.width * 4) {
        return -1.0f;
    }
    const int gapAllowed = std::max(0, gapTolerance);
    const int rowsNeeded = (block.height + 1) / 2;
    int longestEnd = -1;
    int litRows = 0;
    for (int row = 0; row < block.height; ++row) {
        const uint8_t* pixels = rgba + static_cast<std::size_t>(row) * static_cast<std::size_t>(strideBytes);
        const auto lit = [pixels, brightThreshold](int column) {
            const uint8_t* pixel = pixels + static_cast<std::size_t>(column) * 4;
            const int luminance = (pixel[0] * 77 + pixel[1] * 150 + pixel[2] * 29) >> 8;
            return luminance >= brightThreshold;
        };
        if (!lit(0)) {
            continue;
        }
        ++litRows;
        int end = 0;
        int darkness = 0;
        for (int column = 1; column < block.width; ++column) {
            if (lit(column)) {
                end = column;
                darkness = 0;
            } else if (++darkness > gapAllowed) {
                break;
            }
        }
        longestEnd = std::max(longestEnd, end);
    }
    // The bar is a solid block, so a real one lights the left edge of most of its rows. One bright row in an
    // otherwise dark block is some other bright thing crossing the strip, and reads as nothing.
    if (longestEnd < 0 || litRows < rowsNeeded) {
        return -1.0f;
    }
    return std::min(1.0f, static_cast<float>(longestEnd + 1) / static_cast<float>(block.width));
}

/// The value a fraction of a bar stands for, rounded, and held at the ends.
inline int valueFromFraction(float fraction, int maximum) {
    if (fraction < 0.0f) {
        return -1;
    }
    const int value = static_cast<int>(fraction * static_cast<float>(maximum) + 0.5f);
    return std::clamp(value, 0, maximum);
}

}  // namespace aimbuddy

#endif  // AIMBUDDY_CORE_HUD_READER_H
