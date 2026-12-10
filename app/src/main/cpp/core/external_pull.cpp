#include "external_pull.h"

#include <algorithm>
#include <cmath>

namespace aimbuddy {

void ExternalPull::notePlayerLook(int64_t nowNs, float speedPxS) {
    if (watchingSinceNs_ == 0) {
        watchingSinceNs_ = nowNs;
    }
    if (std::isfinite(speedPxS) && speedPxS > kStillPxS) {
        lastPlayerMoveNs_ = nowNs;
    }
    forgetIfStale(nowNs);
}

bool ExternalPull::playerWasStill(int64_t fromNs) const {
    if (watchingSinceNs_ == 0 || fromNs < watchingSinceNs_) {
        return false;   // before the reports started, nothing is known about the player's hands
    }
    // A finger that was moving anywhere between the two instants has spoiled the window: the slide
    // being judged is the slide over the whole of it.
    return lastPlayerMoveNs_ <= fromNs;
}

void ExternalPull::addSample(int64_t fromNs, int64_t toNs, float dx, float dy, float quality) {
    const float seconds = static_cast<float>(toNs - fromNs) / 1e9f;
    if (seconds < kShortestWindowS || !std::isfinite(dx) || !std::isfinite(dy)) {
        return;
    }
    const float trust = std::clamp(quality, 0.0f, 1.0f);
    if (trust <= 0.0f) {
        return;
    }
    // A slide that is not the game's is the player's or the scenery's; the window was chosen so it is
    // neither, but a measurement that says the camera flew is one of those two and not a pull.
    const float speedX = dx / seconds;
    const float speedY = dy / seconds;
    if (!std::isfinite(speedX) || !std::isfinite(speedY)) {
        return;
    }

    if (samples_ == 0) {
        speedX_ = speedX;
        speedY_ = speedY;
    } else {
        const float alpha = kSmoothing * trust;
        spreadX_ += (std::fabs(speedX - speedX_) - spreadX_) * alpha;
        spreadY_ += (std::fabs(speedY - speedY_) - spreadY_) * alpha;
        speedX_ += (speedX - speedX_) * alpha;
        speedY_ += (speedY - speedY_) * alpha;
    }
    ++samples_;
    lastSampleNs_ = toNs;
}

void ExternalPull::forgetIfStale(int64_t nowNs) {
    if (lastSampleNs_ == 0) {
        return;
    }
    const float gapS = static_cast<float>(nowNs - lastSampleNs_) / 1e9f;
    if (gapS > kForgetAfterS && samples_ > 0) {
        // The clean run ended. The figure was about a moment of the match that has passed; keeping it
        // would have the assist compensate for a pull that is no longer happening.
        reset();
        watchingSinceNs_ = nowNs;   // and the player's hands are unknown again from here
    }
}

ExternalPull::Estimate ExternalPull::estimate() const {
    Estimate estimate;
    estimate.samples = samples_;
    if (samples_ == 0) {
        return estimate;
    }
    estimate.speedX = speedX_;
    estimate.speedY = speedY_;
    estimate.magnitude = std::sqrt(speedX_ * speedX_ + speedY_ * speedY_);
    if (samples_ < kMinSamples) {
        return estimate;   // reported, but not to be relied on
    }
    // Steady samples agree with each other: the spread of the steps is small next to the figure.
    const float spread = 0.5f * (spreadX_ + spreadY_);
    // A figure of nothing is as steady as a figure gets: a still camera is a confident zero, not an
    // unknown, and the two must not read the same on the phone.
    const float steadiness = estimate.magnitude > 1e-3f
                                 ? 1.0f - std::clamp(spread / estimate.magnitude, 0.0f, 1.0f)
                                 : 1.0f;
    const float count = std::clamp(static_cast<float>(samples_) / 40.0f, 0.0f, 1.0f);
    estimate.confidence = steadiness * count;
    estimate.valid = estimate.confidence > 0.15f;
    return estimate;
}

void ExternalPull::reset() {
    watchingSinceNs_ = 0;
    lastPlayerMoveNs_ = 0;
    lastSampleNs_ = 0;
    speedX_ = 0.0f;
    speedY_ = 0.0f;
    spreadX_ = 0.0f;
    spreadY_ = 0.0f;
    samples_ = 0;
}

}  // namespace aimbuddy
