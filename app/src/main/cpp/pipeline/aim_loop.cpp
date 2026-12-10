#include "aim_loop.h"

#include <sys/resource.h>
#include <time.h>

#include <algorithm>
#include <cmath>
#include <cstdio>

#include "../utils/logger.h"

namespace aimbuddy {

namespace {

/// How often the controller steps while the assist is working: 125 times a second.
constexpr int64_t kActivePeriodNs = 8'000'000;

/// How often the loop looks around while the assist is off: just often enough to notice the switch.
constexpr int64_t kIdlePeriodNs = 20'000'000;

/// How often the player's wishes are read.
constexpr int64_t kConfigRefreshNs = 100'000'000;

/// How often what was learned about the camera is passed on to be kept.
constexpr int64_t kLearnedReportNs = 5'000'000'000;

/// Wait before asking the helper again to take the touchscreen over.
constexpr int64_t kEngageRetryNs = 500'000'000;
constexpr int64_t kEngageRetryAfterRefusalNs = 2'000'000'000;

/// Longest silence towards the helper while it holds the touchscreen, and while it only waits.
constexpr int64_t kHeartbeatNs = 100'000'000;
constexpr int64_t kIdleHeartbeatNs = 1'000'000'000;

/// Time the system is given to settle on its touchscreen, after the helper takes it over and
/// after the screen turns, before the assist's finger goes down. A touch that begins sooner can be
/// lost without a trace, and a finger that went down before the screen turned is lost with it.
constexpr int64_t kSettleNs = 700'000'000;

/// Priority of the loop thread; a late step is a late correction. The system may refuse a value this low.
constexpr int kThreadNice = -8;

/// Times a lift of the fire finger is sent again on the steps after it. The link drops a request the helper cannot take at
/// once, and a lost lift would hold the fire button down; the helper ignores a lift of a finger that is already up.
constexpr int kFireLiftRepeats = 3;

/// How much steering (0 to 1) the log calls the player steering; it calls them stopped well below that.
constexpr float kLoggedSteering = 0.5f;

/// A step bigger than this is not a correction: the controller's own bookkeeping (a recentre of a finger that is not
/// there) showing up as a delta. Sending it would swing the camera across the screen for nothing.
constexpr float kLargestStepPx = 40.0f;

#ifdef AIMBUDDY_DEBUG_HOOKS
/// Rows reserved for a trace: two minutes of steps.
constexpr size_t kTraceReserve = 15000;
#endif

int64_t steadyNowNs() {
    timespec now{};
    clock_gettime(CLOCK_MONOTONIC, &now);
    return static_cast<int64_t>(now.tv_sec) * 1'000'000'000LL + now.tv_nsec;
}

}  // namespace

AimLoop::AimLoop(Tracker* tracker, const ModelProfile* profile, touch::TouchLink* link, CameraMotion* motion)
    : tracker_(tracker), profile_(profile), link_(link), motion_(motion), controller_(AimSettings(), motion) {}

void AimLoop::setDisplay(int width, int height, int rotation, int panelWidth, int panelHeight) {
    displayChangedNs_.store(steadyNowNs(), std::memory_order_release);
    std::lock_guard<std::mutex> lock(displayMutex_);
    display_.width = width;
    display_.height = height;
    display_.rotation = rotation;
    display_.panelWidth = panelWidth;
    display_.panelHeight = panelHeight;
    ++display_.version;
}

AimLoop::Display AimLoop::currentDisplay() const {
    std::lock_guard<std::mutex> lock(displayMutex_);
    return display_;
}

void AimLoop::start() {
    if (running_.exchange(true, std::memory_order_acq_rel)) {
        return;
    }
    thread_ = std::thread([this] { run(); });
}

void AimLoop::stop() {
    if (!running_.exchange(false, std::memory_order_acq_rel) && !thread_.joinable()) {
        return;
    }
    if (thread_.joinable()) {
        thread_.join();
    }
}

AimLoop::Stats AimLoop::stats() const {
    Stats stats;
    stats.helperConnected = link_->isConnected();
    stats.helperState = link_->state();
    stats.helperReason = link_->reason();
    stats.fingerDown = fingerDown_.load(std::memory_order_relaxed);
    stats.fireDown = fireDown_.load(std::memory_order_relaxed);
    stats.lockedTrack = lockedTrack_.load(std::memory_order_relaxed);
    return stats;
}

void AimLoop::run() {
    LOGI("Aim loop started");
    setpriority(PRIO_PROCESS, 0, kThreadNice);
    // The tracker numbers its targets from 1 again in a new run, so a box given up on in the last run would match a
    // target of this one by its number.
    controller_.forgetScene();

    // Start from what an earlier run measured, so the first move is already close to right.
    if (source_) {
        const AimLoopConfig first = source_();
        motion_->setPrior(first.cameraGuess, first.learnCamera);
        if (first.learnCamera && first.hasLearned) {
            motion_->seed(first.learned, first.learnedConfidence);
        }
    }

    int64_t nextNs = steadyNowNs();
    while (running_.load(std::memory_order_acquire)) {
        const int64_t nowNs = steadyNowNs();
        refreshConfig(nowNs);
        link_->pollReports();

        const bool active = config_.enabled && link_->isConnected();
        if (active) {
            syncDisplayWithHelper();
            stepWhileActive(nowNs);
        } else {
            standDown(nowNs);
        }

        // Sleep to the next step on an absolute clock so the rate does not drift; after a long
        // stall start afresh rather than trying to catch up with a burst of steps.
        nextNs += active ? kActivePeriodNs : kIdlePeriodNs;
        const int64_t afterNs = steadyNowNs();
        if (nextNs < afterNs) {
            nextNs = afterNs;
        }
        const timespec wake{static_cast<time_t>(nextNs / 1'000'000'000LL), static_cast<long>(nextNs % 1'000'000'000LL)};
        clock_nanosleep(CLOCK_MONOTONIC, TIMER_ABSTIME, &wake, nullptr);
    }

    // Leaving: whatever the settings say, the finger comes off and the touchscreen goes back.
    config_.enabled = false;
    standDown(steadyNowNs());
    LOGI("Aim loop stopped");
}

void AimLoop::refreshConfig(int64_t nowNs) {
    if (!source_ || nowNs - lastConfigNs_ < kConfigRefreshNs) {
        return;
    }
    lastConfigNs_ = nowNs;
    config_ = source_();
    controller_.setSettings(config_.aim);
    fire_.setSettings(config_.fire);
    motion_->setPrior(config_.cameraGuess, config_.learnCamera);
    reportLearned(nowNs);
}

void AimLoop::reportLearned(int64_t nowNs) {
    if (!learnedSink_ || !motion_->hasLearned() || nowNs - lastLearnedReportNs_ < kLearnedReportNs) {
        return;
    }
    lastLearnedReportNs_ = nowNs;
    learnedSink_(motion_->response(), motion_->confidence());
}

void AimLoop::syncDisplayWithHelper() {
    const Display display = currentDisplay();
    const uint32_t session = link_->session();
    if (display.width <= 0 || display.height <= 0) {
        return;
    }
    if (session == configuredSession_ && display.version == configuredDisplayVersion_) {
        return;
    }
    link_->configure(display.width, display.height, display.rotation, display.panelWidth, display.panelHeight);
    controller_.setCrosshair(static_cast<float>(display.width) * 0.5f, static_cast<float>(display.height) * 0.5f);
    if (display.version != configuredDisplayVersion_) {
        controller_.forgetScene();   // the screen turned: the places of the boxes given up on are not the same places now
    }
    configuredSession_ = session;
    configuredDisplayVersion_ = display.version;
}

void AimLoop::keepHeartbeat(int64_t nowNs, int64_t maxSilenceNs) {
    if (nowNs - link_->lastSendNs() >= maxSilenceNs) {
        link_->ping();
    }
}

/// What the player's own hands are doing, as far as the touch helper has said.
PlayerInput AimLoop::readPlayer(int64_t nowNs) {
    const touch::TouchLink::PlayerReport report = link_->playerReport();
    const Display display = currentDisplay();
    PlayerInput player;
    player.carrying = report.lookDown;
    // The steering that matters is on the half the camera is turned on, which is the half the helper carries: the
    // right. The anchor setting is where a finger of the assist's own would rest, and there is no such finger.
    player.steering = lookWatch_.update(nowNs, report.activity, report.atNs,
                                        static_cast<float>(display.width) * 0.75f,
                                        static_cast<float>(display.width), static_cast<float>(display.height));
    // The log says when the player starts and stops steering (with some slack, so it does not flicker).
    if (player.steering > kLoggedSteering && !loggedSteering_) {
        LOGI("The player is steering the camera");
        loggedSteering_ = true;
    } else if (player.steering < kLoggedSteering * 0.2f && loggedSteering_) {
        LOGI("The player stopped steering the camera");
        loggedSteering_ = false;
    }
    // Passed on as it is read: a look finger down is the only proof that a game, rather than a lobby or a
    // splash screen, is on the screen, and the harvest will not label a frame without one.
    if (playSink_) {
        playSink_(player.carrying);
    }
    // And the camera model is told how fast that finger is going, because a window with the player's thumb
    // off the glass is the only window in which a slide can be attributed to the game rather than to a hand.
    if (motion_ != nullptr) {
        motion_->notePlayerLook(nowNs, report.activity.rightPxS);
    }
    return player;
}

/// Hands the step the controller planned to the touch helper, which carries the player's own look finger by it.
///
/// The assist has no finger of its own. A touchscreen that gets a second pointer on the half of the screen the
/// camera is turned on is a second thumb on the same camera: the player's own turn is cut in half, and a touch that
/// begins and ends inside a frame is a tap, which the game reads as a shot. Carrying the player's finger instead
/// leaves one pointer, one thumb and one camera, and no touch ever begins or ends here — the game cannot tell the
/// assist was there, because nothing on the screen changed except where the thumb was already going.
void AimLoop::sendOutput(const AimOutput& output) {
    switch (output.action) {
        case AimAction::kTouchDown:
            sentFingerX_ = output.x;
            sentFingerY_ = output.y;
            break;
        case AimAction::kTouchMove: {
            const float dx = output.x - sentFingerX_;
            const float dy = output.y - sentFingerY_;
            sentFingerX_ = output.x;
            sentFingerY_ = output.y;
            if (dx == 0.0f && dy == 0.0f) {
                break;
            }
            if (std::fabs(dx) > kLargestStepPx || std::fabs(dy) > kLargestStepPx) {
                break;   // bookkeeping, not a correction: taken as the new place, never sent
            }
            // A step can only be carried by a thumb that is on the camera. With none down the helper would keep an
            // offset that jumps the camera when a thumb comes back, and the loop would count a step nothing felt.
            if (!link_->playerReport().lookDown) {
                break;
            }
            link_->aimBias(dx, dy);
            break;
        }
        case AimAction::kTouchUp:
            // Nothing to lift: the run ended, the player's finger was never the app's. The helper drops the carried
            // offset by itself when the player's finger leaves the look area. What travels here is the resting place
            // the controller put itself back on, so the next step measures from there and never sends the return.
            sentFingerX_ = output.x;
            sentFingerY_ = output.y;
            break;
        case AimAction::kNone:
            break;
    }
}

void AimLoop::stepWhileActive(int64_t nowNs) {
    wasActive_ = true;
    const touch::protocol::State state = link_->state();
    if (state == touch::protocol::State::kMerging) {
        if (!wasMerging_) {
            mergingSinceNs_ = nowNs;
        }
        wasMerging_ = true;
        const int64_t displayChangedNs = displayChangedNs_.load(std::memory_order_acquire);
        if (displayChangedNs != handledDisplayChangeNs_) {
            handledDisplayChangeNs_ = displayChangedNs;
            controller_.release();   // a finger that went down before the screen turned may have been lost with it
            sendOutput(controller_.step(nowNs, *tracker_, *profile_, PlayerInput()));
        }
        if (nowNs - std::max(mergingSinceNs_, displayChangedNs) < kSettleNs) {
            sendFire(fire_.release());
            keepHeartbeat(nowNs, kHeartbeatNs);
            return;
        }
        sendOutput(controller_.step(nowNs, *tracker_, *profile_, readPlayer(nowNs)));
        stepFire(nowNs);
#ifdef AIMBUDDY_DEBUG_HOOKS
        recordTrace(nowNs);
#endif
        keepHeartbeat(nowNs, kHeartbeatNs);
    } else {
        if (wasMerging_) {
            // The helper gave the screen back (heartbeat, volume keys, ...): the finger is gone with it.
            forgetFinger(nowNs);
            wasMerging_ = false;
        }
        if (state == touch::protocol::State::kReleased) {
            const bool refused = link_->reason() == touch::protocol::Reason::kGrabFailed;
            if (nowNs - lastEngageNs_ >= (refused ? kEngageRetryAfterRefusalNs : kEngageRetryNs)) {
                link_->engage();
                lastEngageNs_ = nowNs;
            }
        }
        keepHeartbeat(nowNs, state == touch::protocol::State::kWaitingForFingers ? kHeartbeatNs : kIdleHeartbeatNs);
    }
    logChanges(state);
    fingerDown_.store(controller_.isTouching(), std::memory_order_relaxed);
    lockedTrack_.store(controller_.lockedTrackId(), std::memory_order_relaxed);
}

/** Presses or lifts the fire finger as the fire control decides, from whether the aim is on the locked target now. */
void AimLoop::stepFire(int64_t nowNs) {
    sendFire(fire_.step(nowNs, isAimOnTarget(nowNs)));
}

/// Sends what the fire control decided. A lift is sent again on the next few steps (see kFireLiftRepeats).
void AimLoop::sendFire(const FireOutput& output) {
    switch (output.action) {
        case FireAction::kDown:
            link_->fireDown(output.x, output.y);
            fireLiftRepeats_ = 0;
            break;
        case FireAction::kUp:
            link_->fireUp();
            fireLiftRepeats_ = kFireLiftRepeats;
            break;
        case FireAction::kNone:
            if (fireLiftRepeats_ > 0 && !fire_.isDown()) {
                link_->fireUp();
                --fireLiftRepeats_;
            }
            break;
    }
    fireDown_.store(fire_.isDown(), std::memory_order_relaxed);
}

/// True when the crosshair is on the upper half of the target the aim is locked on, and that target is a real one.
bool AimLoop::isAimOnTarget(int64_t nowNs) const {
    const int lockedId = controller_.lockedTrackId();
    if (lockedId < 0) {
        return false;
    }
    TrackView views[kMaxTracks];
    const int count = tracker_->snapshot(nowNs, views, kMaxTracks);
    const Display display = currentDisplay();
    for (int i = 0; i < count; ++i) {
        const TrackView& view = views[i];
        if (view.id != lockedId) {
            continue;
        }
        if (view.phase == TrackPhase::kTentative || controller_.isDecoy(view, nowNs)) {
            return false;
        }
        return isInFireZone(view.centerX, view.centerY, view.width, view.height, static_cast<float>(display.width) * 0.5f,
                            static_cast<float>(display.height) * 0.5f);
    }
    return false;
}

/** Writes a log line when the helper changes state or the assist finger goes down or up. */
void AimLoop::logChanges(touch::protocol::State state) {
    if (state != loggedState_) {
        LOGI("Touch helper state %d -> %d (reason %d)", static_cast<int>(loggedState_), static_cast<int>(state),
             static_cast<int>(link_->reason()));
        loggedState_ = state;
    }
    const int deadFingers = controller_.telemetry().deadFingers;
    if (deadFingers != loggedDeadFingers_) {
        LOGW("The game is not answering the assist finger (%d times; it moved %.0f px and the scene slid %.0f px): lifting it to try again",
             deadFingers, controller_.telemetry().deadFingerPx, controller_.telemetry().deadSlidePx);
        loggedDeadFingers_ = deadFingers;
    }
    const bool touching = controller_.isTouching();
    if (touching != loggedTouching_) {
        LOGI("Assist finger %s (target %d)", touching ? "down" : "up", controller_.lockedTrackId());
        loggedTouching_ = touching;
    }
}

void AimLoop::forgetFinger(int64_t nowNs) {
    (void)fire_.release();   // the fire finger is gone with the screen, or was lifted just before
    fireLiftRepeats_ = 0;
    fireDown_.store(false, std::memory_order_relaxed);
    lookWatch_.reset();
    controller_.release();
    (void)controller_.step(nowNs, *tracker_, *profile_, PlayerInput());   // the lift has nowhere to go; this clears the state
}

void AimLoop::standDown(int64_t nowNs) {
    if (!wasActive_) {
        if (link_->isConnected()) {
            keepHeartbeat(nowNs, kIdleHeartbeatNs);   // a helper that hears nothing for a few seconds shuts itself down
        }
        return;
    }
    if (link_->isConnected()) {
        if (controller_.isTouching()) {
            link_->aimUp();
        }
        if (fire_.isDown()) {
            link_->fireUp();
        }
        link_->release();
    }
    forgetFinger(nowNs);
    wasActive_ = false;
    wasMerging_ = false;
    fingerDown_.store(false, std::memory_order_relaxed);
    lockedTrack_.store(-1, std::memory_order_relaxed);
}

#ifdef AIMBUDDY_DEBUG_HOOKS
void AimLoop::startTrace() {
    std::lock_guard<std::mutex> lock(traceMutex_);
    trace_.clear();
    trace_.reserve(kTraceReserve);
    tracing_.store(true, std::memory_order_release);
}

void AimLoop::recordTrace(int64_t nowNs) {
    if (!tracing_.load(std::memory_order_acquire)) {
        return;
    }
    TraceRow row;
    row.timeNs = nowNs;
    row.aim = controller_.telemetry();
    row.response = motion_->response();
    row.confidence = motion_->confidence();
    row.pull = motion_->externalPull();   // the rows of one match are the only place this survives
    std::lock_guard<std::mutex> lock(traceMutex_);
    trace_.push_back(row);
}

bool AimLoop::writeTrace(const std::string& path) {
    tracing_.store(false, std::memory_order_release);
    std::lock_guard<std::mutex> lock(traceMutex_);
    FILE* file = std::fopen(path.c_str(), "w");
    if (file == nullptr) {
        return false;
    }
    std::fprintf(file, "t_ns,target,err_x,err_y,deadzone,moving,stability,finger_x,finger_y,touching,gain_x,gain_y,delay_ms,confidence,"
                       "pull_px_s,pull_x,pull_y,pull_windows,pull_confidence\n");
    for (const TraceRow& row : trace_) {
        std::fprintf(file, "%lld,%d,%.2f,%.2f,%.2f,%.3f,%.3f,%.1f,%.1f,%d,%.3f,%.3f,%.1f,%.3f,"
                           "%.1f,%.1f,%.1f,%d,%.3f\n",
                     static_cast<long long>(row.timeNs), row.aim.targetId, row.aim.errorX, row.aim.errorY, row.aim.deadzone,
                     row.aim.movingShare, row.aim.stability, row.aim.fingerX, row.aim.fingerY, row.aim.touching ? 1 : 0,
                     row.response.gainX, row.response.gainY, row.response.delayS * 1000.0f, row.confidence,
                     row.pull.magnitude, row.pull.speedX, row.pull.speedY, row.pull.samples, row.pull.confidence);
    }
    std::fclose(file);
    trace_.clear();
    return true;
}
#endif

}  // namespace aimbuddy
