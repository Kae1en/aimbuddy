#ifndef AIMBUDDY_TOUCH_TOUCH_MUX_H
#define AIMBUDDY_TOUCH_TOUCH_MUX_H

#include <array>
#include <cstdint>

#include "evdev_codes.h"

namespace aimbuddy::touch {

/// Most contacts a touchscreen can report. Android itself stops at 16 pointers.
constexpr int kMaxRealSlots = 32;

/// Largest contact id on the merged screen, which declares ids 0 to this whatever the real screen declares: some
/// drivers give the id no range at all, or one too small for all their fingers and the extra one.
constexpr int32_t kMaxContactId = 65535;

/// Value range of one axis of the touchscreen.
struct AxisRange {
    bool present = false;
    int32_t minimum = 0;
    int32_t maximum = 0;
};

/// What the multiplexer needs to know about the physical touchscreen.
struct TouchDeviceInfo {
    int slotCount = 0;                                    ///< Contacts the real screen can report at once.
    std::array<AxisRange, evdev::kMtAxisCount> axes{};    ///< Indexed with evdev::axisIndex().

    const AxisRange& axis(uint16_t code) const { return axes[evdev::axisIndex(code)]; }
    AxisRange& axis(uint16_t code) { return axes[evdev::axisIndex(code)]; }

    /// True for a protocol B touchscreen the multiplexer can work with.
    bool isUsable() const {
        return slotCount > 0 && slotCount <= kMaxRealSlots && axis(evdev::kAbsMtPositionX).present &&
               axis(evdev::kAbsMtPositionY).present && axis(evdev::kAbsMtTrackingId).present;
    }
};

/// Where the multiplexer writes the events of the merged touchscreen.
class EventSink {
public:
    virtual ~EventSink() = default;

    /// One input event. A group of events ends with EV_SYN / SYN_REPORT, which is the moment to flush.
    virtual void emit(uint16_t type, uint16_t code, int32_t value) = 0;
};

/// The touchscreen's contacts as the kernel reports them, used to catch up after events were lost.
struct ContactSnapshot {
    struct Slot {
        int32_t trackingId = -1;                           ///< -1 when no finger is in this slot.
        std::array<int32_t, evdev::kMtAxisCount> values{}; ///< Indexed with evdev::axisIndex().
    };
    std::array<Slot, kMaxRealSlots> slots{};
    int currentSlot = 0;   ///< Slot the real screen will report next, if it does not name one.
};

/// The fingers the app adds to the player's: the one that steers the camera and the one that presses the fire button.
enum class ExtraFinger : uint8_t {
    kAim = 0,
    kFire = 1,
};

/// How many fingers the app can add.
constexpr int kExtraFingerCount = 2;

/**
 * Merges the player's fingers and the app's fingers into one touchscreen.
 *
 * Android's input dispatcher follows one input device at a time per window: when a second device
 * starts a touch while the first has a finger down, the first one's moves are dropped. So the
 * assist cannot simply be a second virtual screen next to the real one. Instead the real
 * touchscreen is taken over, every event it reports is passed on to a single virtual copy of it,
 * and the app's fingers (see ExtraFinger) are added to that copy as extra contacts. The game sees one
 * screen with the player's fingers plus the app's, each moving on its own.
 *
 * This class is only the bookkeeping. It reads events from the real screen (onRealEvent), takes
 * commands for the app's fingers (fingerDown / fingerMove / fingerUp) and writes the combined stream
 * to an EventSink. It does no input or output itself, which is why it can be tested on any machine.
 *
 * The output follows the multi-touch "protocol B" the real screen uses: contacts live in slots,
 * and a slot is selected before its values are written. The app's fingers get the slots after the
 * real ones. Four details are easy to get wrong and are handled here:
 *  - After an app finger's events, the next slot-specific event from the real screen needs its
 *    slot selected again, because the real screen skips the selection when the slot is unchanged.
 *  - BTN_TOUCH must be on while any contact is down, whoever's it is. Android treats contacts as
 *    hovering otherwise, so the button is derived here, never copied.
 *  - An app finger's events must not cut into the middle of a group of events from the real
 *    screen, so they wait for its next SYN_REPORT, or for resync() when the group was lost.
 *  - No two contacts on the merged screen may share a tracking id: Android takes them for one pointer
 *    and one of the fingers vanishes. Each app finger takes an id no contact has, and a real finger is
 *    passed on with its own id unless that id is taken there (a screen that numbers its fingers 0 to 9
 *    can give a new finger the id an app finger holds), in which case it gets a free one.
 *
 * Not thread safe: call everything from one thread.
 */
class TouchMux {
public:
    TouchMux(const TouchDeviceInfo& info, EventSink* sink);

    /// Number of slots the merged screen needs to declare: the real ones plus one for each of the app's fingers.
    int mergedSlotCount() const { return info_.slotCount + kExtraFingerCount; }

    /// Feeds one event read from the real touchscreen.
    void onRealEvent(uint16_t type, uint16_t code, int32_t value);

    /// True when the kernel reported dropped events; call resync() before feeding more.
    bool needsResync() const { return needsResync_; }

    /// Catches up with the real screen's current contacts after events were dropped.
    void resync(const ContactSnapshot& snapshot);

    /// The part of the screen a finger steers the camera with, in the real screen's raw units: the right half of a
    /// phone held sideways. Fingers put down outside it are the stick and the buttons and are never carried.
    void setLookArea(int32_t minX, int32_t maxX, int32_t minY, int32_t maxY);

    /// A part of the look area that holds buttons rather than the camera — the fire button's corner. Fingers put down
    /// here are never carried: a press on a button must stay where the player put it, and a camera that turned while
    /// a button was pressed would be the assist firing and aiming at once.
    void setSkipArea(int32_t minX, int32_t maxX, int32_t minY, int32_t maxY);

    /// Carries the player's own look finger by this much, in raw units, from now on. The game reads a camera turn
    /// from how far the finger moved, not from where it is, so a standing offset costs nothing: it is added to the
    /// position of every event the look finger sends, and its moves stay its own. No finger of the app's is put
    /// down, so no touch begins or ends here and nothing on the screen can read one as a tap.
    void addBias(int32_t dxRaw, int32_t dyRaw);

    /// Takes away a quarter of the standing offset, so a step kept while the thumb was up fades instead of lying in
    /// wait and snapping the camera the next time a thumb comes down.
    void decayBias();

    /// Drops the standing offset. Nothing is sent to the game, so the picture does not turn: it is only that the
    /// next finger's moves start from where the game already is.
    void clearBias();

    /// True when a finger the player has on the look area is down and can be carried.
    bool hasLookContact() const;

    /// Puts one of the app's fingers down at a position given in the real screen's units.
    void fingerDown(ExtraFinger finger, int32_t x, int32_t y);
    /// Slides one of the app's fingers to a new position; puts it down first if it is up.
    void fingerMove(ExtraFinger finger, int32_t x, int32_t y);
    /// Lifts one of the app's fingers.
    void fingerUp(ExtraFinger finger);

    void aimDown(int32_t x, int32_t y) { fingerDown(ExtraFinger::kAim, x, y); }
    void aimMove(int32_t x, int32_t y) { fingerMove(ExtraFinger::kAim, x, y); }
    void aimUp() { fingerUp(ExtraFinger::kAim); }

    /// Lifts every contact on the merged screen and forgets them. Used when taking leave of the screen.
    void releaseAll();

    bool isFingerDown(ExtraFinger finger) const { return contacts_[slotOf(finger)].active; }
    bool isAimDown() const { return isFingerDown(ExtraFinger::kAim); }
    int realContactCount() const;

    /// A finger the player has on the screen, as the real touchscreen last reported it.
    struct RealContact {
        int32_t trackingId = -1;
        int32_t x = 0;   ///< Raw units of the touchscreen.
        int32_t y = 0;
    };

    /// Copies the player's fingers that are down and whose position is known, up to `capacity` of them. Returns how many.
    int copyRealContacts(RealContact* out, int capacity) const;

private:
    struct Contact {
        bool active = false;
        int32_t trackingId = -1;   ///< The id the real screen gave the contact; not used for the extra finger.
        int32_t outputId = -1;     ///< The id it has on the merged screen, which no other contact there has.
        std::array<int32_t, evdev::kMtAxisCount> values{};
        std::array<bool, evdev::kMtAxisCount> known{};   ///< Whether the value has been written for this contact.
    };

    enum class CommandKind : uint8_t { kDown, kMove, kUp };
    struct FingerCommand {
        ExtraFinger finger = ExtraFinger::kAim;
        CommandKind kind = CommandKind::kMove;
        int32_t x = 0;
        int32_t y = 0;
    };

    int slotOf(ExtraFinger finger) const { return info_.slotCount + static_cast<int>(finger); }
    bool isExtraSlot(int slot) const { return slot >= info_.slotCount; }

    // Output helpers.
    void emit(uint16_t type, uint16_t code, int32_t value) { sink_->emit(type, code, value); }
    void selectSlot(int slot);
    void writeAxis(int slot, uint16_t code, int32_t value);
    /// Starts a contact in `slot` (a real one with the id the real screen gave it) and writes the id it gets on the merged screen.
    void startContact(int slot, int32_t realId);
    /// Lifts the contact in `slot` on the merged screen.
    void endContact(int slot);
    bool outputIdInUse(int32_t id) const;
    int32_t nextFreeOutputId(int32_t avoid);
    void finishFrame();
    int activeContactCount() const;

    // Real screen handling.
    void endRealFrame();
    void applyRealAxis(uint16_t code, int32_t value);
    void learnContactStyle(uint16_t code, int32_t value);

    // Carrying the player's look finger.
    bool isLookContact(int slot) const;
    bool isPositionAxis(uint16_t code) const;
    int32_t carried(int32_t value, uint16_t code) const;
    void carryLookContacts();

    // The app's fingers.
    void submit(const FingerCommand& command);
    void flushQueued();
    void apply(const FingerCommand& command);
    void applyDown(ExtraFinger finger, int32_t x, int32_t y);
    void applyMove(ExtraFinger finger, int32_t x, int32_t y);
    void applyUp(ExtraFinger finger);
    int32_t clampToAxis(uint16_t code, int32_t value) const;

    TouchDeviceInfo info_;
    EventSink* sink_;

    std::array<Contact, kMaxRealSlots + kExtraFingerCount> contacts_{};
    /// What each slot of the real screen holds, axis by axis. The kernel sends a new finger only the values that differ
    /// from the last finger in its slot, which may have touched before the screen was taken over.
    std::array<std::array<int32_t, evdev::kMtAxisCount>, kMaxRealSlots> realValues_{};
    std::array<std::array<bool, evdev::kMtAxisCount>, kMaxRealSlots> realKnown_{};
    std::array<int32_t, evdev::kMtAxisCount> contactStyle_{};   ///< Typical size and pressure of a real finger.

    int currentRealSlot_ = 0;      ///< Slot the real screen's next values belong to (-1 when out of range).
    int outputSlot_ = -1;          ///< Slot last selected on the merged screen (-1 when unknown).
    bool outputTouching_ = false;  ///< BTN_TOUCH as last written.
    bool inRealFrame_ = false;     ///< Part of a group of real events has been seen but not its SYN_REPORT.
    bool realFrameCut_ = false;    ///< Lost events cut a group short after part of it was passed on.
    bool needsResync_ = false;
    int32_t lastPickedId_ = 0;     ///< The last id given out by nextFreeOutputId(); the next search starts after it.

    /// The look area, in raw units. Empty until the helper has said where the display is.
    int32_t lookMinX_ = 0;
    int32_t lookMaxX_ = 0;
    int32_t lookMinY_ = 0;
    int32_t lookMaxY_ = 0;
    bool hasLookArea_ = false;
    int32_t biasX_ = 0;            ///< How far, in raw units, the look finger is carried from where the player holds it.
    int32_t biasY_ = 0;
    bool carryPending_ = false;    ///< A carry asked for in the middle of a group of real events, to send after it.

    /// The part of the look area that holds buttons, in raw units. Empty when everything in the look area is camera.
    int32_t skipMinX_ = 0;
    int32_t skipMaxX_ = -1;
    int32_t skipMinY_ = 0;
    int32_t skipMaxY_ = -1;
    bool hasSkipArea_ = false;

    static constexpr int kMaxQueued = 16;
    std::array<FingerCommand, kMaxQueued> queued_{};
    int queuedCount_ = 0;
};

}  // namespace aimbuddy::touch

#endif  // AIMBUDDY_TOUCH_TOUCH_MUX_H
