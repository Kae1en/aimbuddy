#ifndef AIMBUDDY_CORE_EXTERNAL_PULL_H
#define AIMBUDDY_CORE_EXTERNAL_PULL_H

#include <cstdint>

namespace aimbuddy {

/**
 * How fast the game turns the camera by itself.
 *
 * Free Fire has an aim assist of its own, and when it is on it moves the camera towards an enemy's
 * body on its own initiative. Nothing about that arrives through the touchscreen, so the assist's
 * own model of the camera — which assumes every slide was caused by a finger — quietly gains an
 * error wherever the game pulled without being asked. The aim is then planned to move the camera by
 * a distance the camera has already been moved, and the crosshair settles short of or past the head.
 *
 * The pull can be measured, and the moment to measure it is when nobody is touching the look half
 * of the screen: the player's thumb off the glass, and the assist's own carried step zero. Any slide
 * measured then was caused by neither, so the game did it.
 *
 * Speed rather than distance: the windows between two captured frames are not all the same length,
 * and a number in screen pixels a second is what can be compared across them. Pure and free of any
 * clock, so it is tested on any machine.
 */
class ExternalPull {
public:
    /// A look finger faster than this is the player turning the camera, not the hand's own tremble.
    static constexpr float kStillPxS = 20.0f;

    /// Slower than this the assist's own carried step is not moving the camera either.
    static constexpr float kStillTravelPx = 0.5f;

    /// Shorter windows than this are too few frames to say anything about a slide.
    static constexpr float kShortestWindowS = 0.05f;

    /// How much of the newest sample is believed, against the memory of the ones before it.
    static constexpr float kSmoothing = 0.25f;

    /// A sample older than this many seconds means the run of clean windows has ended.
    ///
    /// Not small: the windows it counts are the quiet ones — the player's thumb off the glass and the
    /// assist's own carried step at zero — and in a fight those come along every few seconds at best.
    /// Forgetting between them would mean never accumulating a figure at all.
    static constexpr float kForgetAfterS = 20.0f;

    static constexpr int kMinSamples = 4;   ///< Fewer than this and the figure is a guess.

    /**
     * Where the player's own look finger is. Called every step, from wherever the touch report is read.
     * Only the moment of the last real movement is kept.
     */
    void notePlayerLook(int64_t nowNs, float speedPxS);

    /// True when nothing of the player's has moved the camera since `fromNs`, so a window opening there
    /// is free of the player's own turning.
    bool playerWasStill(int64_t fromNs) const;

    /**
     * Offers a slide that the assist's own dragging does not explain, in screen pixels over the window.
     * `quality` (0 to 1) is how far the slide itself was trusted; a poor one is dropped.
     */
    void addSample(int64_t fromNs, int64_t toNs, float dx, float dy, float quality);

    struct Estimate {
        int samples = 0;          ///< Clean windows that stand behind the figure.
        float speedX = 0.0f;      ///< Screen pixels a second the game slides the scene on its own.
        float speedY = 0.0f;
        float magnitude = 0.0f;   ///< The size of (speedX, speedY).
        float confidence = 0.0f;  ///< 0 to 1: how many samples, and how steady their agreement.
        bool valid = false;
    };

    Estimate estimate() const;

    /// Forgets everything, for a match that has ended or a run of samples that went stale.
    void reset();

private:
    void forgetIfStale(int64_t nowNs);

    int64_t watchingSinceNs_ = 0;      ///< When the first report arrived; windows before it cannot be judged.
    int64_t lastPlayerMoveNs_ = 0;     ///< The last moment the player's look finger was moving.
    int64_t lastSampleNs_ = 0;

    float speedX_ = 0.0f;
    float speedY_ = 0.0f;
    float spreadX_ = 0.0f;             ///< Mean size of the step each sample took from the running figure.
    float spreadY_ = 0.0f;
    int samples_ = 0;
};

}  // namespace aimbuddy

#endif  // AIMBUDDY_CORE_EXTERNAL_PULL_H
