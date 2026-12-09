#ifndef AIMBUDDY_CORE_AIM_POINT_H
#define AIMBUDDY_CORE_AIM_POINT_H

#include <algorithm>
#include <cmath>

#include "model_profile.h"
#include "tracker.h"

namespace aimbuddy {

/// Which part of a target the assist steers towards.
enum class AimZone : int {
    kHead = 0,    ///< As high on the body as can be trusted: the head when it is visible.
    kChest = 1,   ///< The upper body: a larger, more forgiving target.
    kCenter = 2,  ///< The middle of the visible box.
};

struct AimPoint {
    float x = 0.0f;
    float y = 0.0f;
};

/**
 * Where on a target's visible box to aim, as a fraction of the box height from its top edge.
 *
 * The detector boxes only what is visible. A bot standing in the open shows head to feet (tall and
 * thin), so the head is near the top. A bot behind a wall or car shows less (head and shoulders, or
 * just a head or a hand), and the box gets wider relative to its height; there the head is no
 * longer a fixed distance from the top, so the point moves towards the centre of what can be seen.
 *
 * `heightToWidth` is the box height divided by its width.
 */
inline float aimFractionFromTop(float heightToWidth, AimZone zone) {
    if (zone == AimZone::kCenter) {
        return 0.5f;
    }
    // Values at a full standing figure, a head-and-torso view and a squat or sideways view.
    const float standing = zone == AimZone::kHead ? 0.10f : 0.27f;
    const float partial = zone == AimZone::kHead ? 0.30f : 0.40f;
    constexpr float kStandingRatio = 1.8f;   // tall and thin: a person seen head to knees or feet
    constexpr float kPartialRatio = 1.0f;    // as tall as wide: head and shoulders, a crouch
    constexpr float kSquatRatio = 0.8f;      // wider than tall: lying down, a hand or a vehicle window

    if (heightToWidth >= kStandingRatio) {
        return standing;
    }
    if (heightToWidth >= kPartialRatio) {
        const float t = (heightToWidth - kPartialRatio) / (kStandingRatio - kPartialRatio);
        return partial + (standing - partial) * t;
    }
    if (heightToWidth >= kSquatRatio) {
        const float t = (heightToWidth - kSquatRatio) / (kPartialRatio - kSquatRatio);
        return 0.5f + (partial - 0.5f) * t;
    }
    return 0.5f;
}

/**
 * The most certain head target that sits inside the upper part of `body`, or nullptr.
 * A head belongs to a body when its centre is within the body's width and no lower than the middle of it.
 */
inline const TrackView* findHeadFor(const TrackView& body, const TrackView* views, int count,
                                    const ModelProfile& profile) {
    const TrackView* best = nullptr;
    const float left = body.centerX - body.width * 0.5f;
    const float right = body.centerX + body.width * 0.5f;
    const float top = body.centerY - body.height * 0.5f;
    for (int i = 0; i < count; ++i) {
        const TrackView& candidate = views[i];
        if (profile.roleOf(candidate.classId) != ClassRole::kHead) {
            continue;
        }
        const bool inside = candidate.centerX >= left && candidate.centerX <= right &&
                            candidate.centerY >= top - candidate.height &&
                            candidate.centerY <= top + body.height * 0.5f;
        if (inside && (best == nullptr || candidate.score > best->score)) {
            best = &candidate;
        }
    }
    return best;
}

/**
 * How far a detected head box may be trusted, 0 to 1.
 *
 * A head on a standing figure is about a seventh of the body. A box the model calls a head but which is
 * a third of the body or wider than it is tall is not a head — it is a hat, a helmet, a muzzle flash,
 * a bit of the body it overlaps — and aiming at its middle lands somewhere on the chest. So the shape
 * and the place are checked against what a head has to be, and what passes is blended with the
 * geometric guess by how sure the model was, which keeps a flickering head from pulling the aim about.
 */
inline float headTrust(const TrackView& body, const TrackView& head) {
    const float bodyH = std::max(body.height, 1.0f);
    const float bodyW = std::max(body.width, 1.0f);
    if (head.height < 0.05f * bodyH || head.height > 0.34f * bodyH) {
        return 0.0f;
    }
    if (head.width > head.height * 2.2f || head.width < head.height * 0.35f) {
        return 0.0f;
    }
    if (head.width > 0.85f * bodyW) {
        return 0.0f;
    }
    // Where a head sits: centred on the body's column, and in the top sliver of it.
    const float top = body.centerY - bodyH * 0.5f;
    const float offAxis = std::fabs(head.centerX - body.centerX) / (0.5f * bodyW);
    if (offAxis > 0.7f) {
        return 0.0f;
    }
    if (head.centerY < top - 0.20f * bodyH || head.centerY > top + 0.32f * bodyH) {
        return 0.0f;
    }
    // Trust rises with the score and falls with the two ways a box can be the wrong size.
    const float sizeFit = 1.0f - std::fabs(head.height / bodyH - 0.15f) / 0.14f;
    const float axisFit = 1.0f - offAxis;
    const float score = std::clamp(head.score, 0.0f, 1.0f);
    return std::clamp(score * std::min(sizeFit, axisFit) * 1.25f, 0.0f, 1.0f);
}

/**
 * Picks the point to aim at on a body target.
 *
 * When the model also detects heads and one sits where a head belongs, the measured head centre is used,
 * blended with the geometric guess (top of the box plus the head fraction) by how much the head box can be
 * trusted — see headTrust(). A head box that is the wrong shape or in the wrong place contributes nothing,
 * so the aim falls back to the same arithmetic a body box alone would give. Otherwise the point is
 * estimated from the shape of the visible box with aimFractionFromTop().
 */
inline AimPoint chooseAimPoint(const TrackView& body, const TrackView* head, AimZone zone) {
    const float bodyH = std::max(body.height, 1.0f);
    const float top = body.centerY - bodyH * 0.5f;
    if (head != nullptr && zone != AimZone::kCenter) {
        const float trust = headTrust(body, *head);
        if (trust > 0.0f) {
            // Where the box says the head is, and where a body of this shape says it must be.
            const float ratio = body.height / std::max(body.width, 1.0f);
            const float guessY = top + body.height * aimFractionFromTop(ratio, AimZone::kHead);
            const float x = body.centerX + (head->centerX - body.centerX) * trust;
            const float y = guessY + (head->centerY - guessY) * trust;
            if (zone == AimZone::kHead) {
                return {x, y};
            }
            // Chest: just below the head, as far down as a head is tall.
            return {x, y + head->height * 1.5f};
        }
    }
    const float ratio = body.height / std::max(body.width, 1.0f);
    return {body.centerX, top + body.height * aimFractionFromTop(ratio, zone)};
}

}  // namespace aimbuddy

#endif  // AIMBUDDY_CORE_AIM_POINT_H
