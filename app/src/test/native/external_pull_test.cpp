#include "core/external_pull.h"

#include "test_harness.h"

using aimbuddy::ExternalPull;

namespace {

constexpr int64_t kMs = 1'000'000LL;

/// A window of `ms` starting at `tNs`, in which the scene slid by (dx, dy) with the given quality.
void window(ExternalPull& pull, int64_t tNs, float ms, float dx, float dy, float quality = 1.0f) {
    pull.addSample(tNs, tNs + static_cast<int64_t>(ms * 1e6f), dx, dy, quality);
}

}  // namespace

// A pull that is steady shows up as a steady speed.
TEST(external_pull_measures_a_steady_pull) {
    ExternalPull pull;
    pull.notePlayerLook(100 * kMs, 0.0f);   // thumb off the glass
    int64_t t = 200 * kMs;
    for (int i = 0; i < 12; ++i) {
        window(pull, t, 100.0f, 3.0f, -1.0f);   // 30 px/s right, 10 px/s up
        t += 100 * kMs;
        pull.notePlayerLook(t, 0.0f);
    }
    const ExternalPull::Estimate estimate = pull.estimate();
    CHECK(estimate.samples == 12);
    CHECK(estimate.magnitude > 20.0f && estimate.magnitude < 40.0f);
    CHECK(estimate.speedX > 0.0f);   // the scene slid right, so the camera turned left
    CHECK(estimate.speedY < 0.0f);
}

// Too few windows and the figure is reported but not to be relied on.
TEST(external_pull_needs_a_few_samples_to_be_valid) {
    ExternalPull pull;
    pull.notePlayerLook(0, 0.0f);
    window(pull, 10 * kMs, 100.0f, 5.0f, 0.0f);
    const ExternalPull::Estimate estimate = pull.estimate();
    CHECK(estimate.samples == 1);
    CHECK(!estimate.valid);   // one window is not enough to rely on it
}

// A camera that is not being moved at all is a confident nothing, not an unknown. The two must not
// read the same on the phone: one says the game is not the problem, the other says we do not know.
TEST(external_pull_a_still_camera_is_a_confident_zero) {
    ExternalPull pull;
    int64_t t = 1'000 * kMs;
    for (int i = 0; i < 40; ++i) {
        pull.notePlayerLook(t - 100 * kMs, 0.0f);
        window(pull, t - 100 * kMs, 100.0f, 0.0f, 0.0f);
        t += 100 * kMs;
    }
    const ExternalPull::Estimate estimate = pull.estimate();
    CHECK(estimate.samples == 40);
    CHECK(estimate.magnitude < 0.001f);
    CHECK(estimate.valid);
    CHECK(estimate.confidence > 0.9f);
}

// Nothing at all is known before the first report, so no window can be judged.
TEST(external_pull_refuses_windows_before_the_first_report) {
    ExternalPull pull;
    CHECK(!pull.playerWasStill(0));
    pull.notePlayerLook(100 * kMs, 0.0f);
    CHECK(!pull.playerWasStill(50 * kMs));    // starts before the reports did
    CHECK(pull.playerWasStill(120 * kMs));
}

// A moving thumb spoils the window it moved in, and the one after it.
TEST(external_pull_a_moving_thumb_spoils_the_window) {
    ExternalPull pull;
    pull.notePlayerLook(100 * kMs, 0.0f);
    pull.notePlayerLook(150 * kMs, 400.0f);   // dragging the camera
    CHECK(!pull.playerWasStill(120 * kMs));   // the drag is inside it
    pull.notePlayerLook(200 * kMs, 0.0f);
    CHECK(pull.playerWasStill(160 * kMs));    // after the drag, clean again
}

// A still window with a slide too small to measure the speed of is not a sample.
TEST(external_pull_ignores_a_window_that_is_too_short) {
    ExternalPull pull;
    pull.notePlayerLook(0, 0.0f);
    window(pull, 10 * kMs, 5.0f, 9.0f, 9.0f);   // 5 ms is under the shortest window
    CHECK(pull.estimate().samples == 0);
}

// A slide nobody could have caused by turning a camera is not the game's pull.
TEST(external_pull_ignores_a_measurement_that_was_not_trusted) {
    ExternalPull pull;
    pull.notePlayerLook(0, 0.0f);
    window(pull, 10 * kMs, 100.0f, 30.0f, 0.0f, 0.0f);   // quality zero: not believed
    CHECK(pull.estimate().samples == 0);
}

// A pull that stops is forgotten, so the assist never compensates for a moment that has passed.
TEST(external_pull_forgets_a_run_that_has_ended) {
    ExternalPull pull;
    pull.notePlayerLook(0, 0.0f);
    int64_t t = 10 * kMs;
    for (int i = 0; i < 8; ++i) {
        window(pull, t, 100.0f, 4.0f, 0.0f);
        t += 100 * kMs;
        pull.notePlayerLook(t, 0.0f);
    }
    CHECK(pull.estimate().samples == 8);
    pull.notePlayerLook(t + 3'000 * kMs, 0.0f);    // three seconds of quiet: the figure still stands
    CHECK(pull.estimate().samples == 8);
    pull.notePlayerLook(t + 30'000 * kMs, 0.0f);   // half a minute: whatever was measured has passed
    CHECK(pull.estimate().samples == 0);
}

// reset() is a fresh start: no memory of the player's hands either.
TEST(external_pull_reset_forgets_everything) {
    ExternalPull pull;
    pull.notePlayerLook(0, 0.0f);
    window(pull, 10 * kMs, 100.0f, 5.0f, 0.0f);
    pull.reset();
    CHECK(pull.estimate().samples == 0);
    CHECK(!pull.playerWasStill(0));
}

// A wildly varying slide is reported but not trusted: the figure is not a pull, it is noise.
TEST(external_pull_a_wandering_slide_is_not_trusted) {
    ExternalPull pull;
    pull.notePlayerLook(0, 0.0f);
    int64_t t = 10 * kMs;
    for (int i = 0; i < 30; ++i) {
        const float sign = (i % 2 == 0) ? 1.0f : -1.0f;
        window(pull, t, 100.0f, sign * 40.0f, 0.0f);
        t += 100 * kMs;
        pull.notePlayerLook(t, 0.0f);
    }
    const ExternalPull::Estimate estimate = pull.estimate();
    CHECK(estimate.samples == 30);
    CHECK(!estimate.valid);   // the steps from the running figure are as big as the figure itself
}
