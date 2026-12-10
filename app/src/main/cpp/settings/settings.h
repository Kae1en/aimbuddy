#ifndef AIMBUDDY_SETTINGS_SETTINGS_H
#define AIMBUDDY_SETTINGS_SETTINGS_H

namespace aimbuddy {

/// Which route the app takes to the touchscreen. Automatic prefers Shizuku, then root.
enum class TouchBackend : int {
    kAuto = 0,
    kShizuku = 1,
    kRoot = 2,
};

/// The circle the assist's finger works in on one display, in display pixels.
struct TouchArea {
    float centerX = 0.0f;
    float centerY = 0.0f;
    float radiusPx = 0.0f;
};

/**
 * Everything the player can change.
 *
 * It is plain data: take a copy from the SettingsStore, change it, hand it back. The values
 * are always kept inside their allowed ranges by clamp(), so no other code has to check them.
 */
struct Settings {
    // --- What is drawn ---
    float boxColor[3] = {1.0f, 0.2f, 0.2f};
    int boxThickness = 3;                 ///< Pixels, 1 to 6. Default thick enough to read at a glance on a busy screen.
    /// The ESP layer: outlines on every target the detector is sure of, drawn whether or not the assist is
    /// steering. It is what makes the detector's work visible from inside a match, which is the only way to
    /// tell a model that cannot see from an aim that cannot move. On by default because without it the
    /// phone draws nothing at all and there is no way to know why.
    bool espEnabled = true;
    bool showLabels = false;              ///< Confidence next to each box.
    bool showAimPoint = false;            ///< A marker where the assist aims.
    bool showSnapLine = false;            ///< A line to the nearest target...
    int snapLineFrom = 0;                 ///< ...from 0 the crosshair, 1 the middle of the top of the screen, 2 of its bottom.
    bool showCount = false;               ///< How many targets are in view.
    /// The player's health, read off the game's own bar and shown as a number and a bar. On by default: it is the
    /// one reading that proves the app is alive and looking at the right screen, without opening the menu.
    bool showHealth = true;
    int maxHealth = 200;                  ///< What a full health bar means, for turning its fill into a number.
    bool showPerformance = false;         ///< Detection rate and delay.
    // Bench fork: off. The box sat over the whole screen and made the game hard to read.
    bool showDetectionArea = false;       ///< A square around the area the detector looks at.
    bool showAimReach = false;            ///< A circle around the crosshair, as far as the assist reaches.

    // --- Detection ---
    float confidence = 0.5f;              ///< Lowest detector confidence that starts a target.
    // Bench fork: 420 rather than 300, so a fight at mid range is inside the picture the model is shown.
    float detectionZoneRadius = 260.0f;   ///< Pixels around the crosshair the detector looks at.
    int detector = 0;                     ///< What finds the targets: 0 the detection model, 1 a colour (experimental; needs no model). Read when the assist starts.
    bool colourLearned = false;           ///< A colour to look for has been learned, so the colour detector has something to find.
    float colourHue = 0.0f;               ///< The colour's hue in degrees, 0 to 360.
    float colourSaturation = 0.5f;        ///< The least saturated a pixel may be and still count, 0 to 1.
    float colourValue = 0.4f;             ///< The darkest a pixel may be and still count, 0 to 1.
    float colourTolerance = 14.0f;        ///< How far either side of the hue still counts, in degrees.
    float colourMinHeight = 40.0f;        ///< Patches of the colour shorter than this, in screen pixels, are not targets.
    bool ignoreOwnCharacter = true;       ///< Leave out the player's own character when the model has no class for it.

    // --- Aim assist ---
    bool assistEnabled = true;   ///< Bench: on from the first frame, so nothing has to be tapped.
    int aimZone = 0;                      ///< Part of a target to steer towards: 0 head, 1 chest, 2 centre.
    float aimStrength = 0.92f;             ///< 0 to 1: how quickly the aim closes on a target.
    // Bench fork: 80 rather than 400. The assist is not there to turn the camera for the player — that fights his
    // thumb and is felt as the game being taken off him. It only ever closes the last few pixels, when a target is
    // already almost under the crosshair, so the correction is a flick of a finger width and over before it is seen.
    float aimFovRadius = 80.0f;           ///< Targets further than this from the crosshair are left alone.
    int aimPriority = 0;                  ///< Which target to prefer: 0 closest to the crosshair, 1 biggest, 2 most certain.
    int aimAfterLanding = 0;              ///< Once on a target: 0 keep following it, 1 one correction and then leave it to the player.
    int aimSwitching = 2;                 ///< How readily the lock moves to another target: 0 sticky, 1 balanced, 2 quick.
    // Bench fork: off by default. The measurement drifts on this phone (it read 0.39 where a drag of the finger
    // slides the picture about 3 pixels), and a wrong figure makes the assist overshoot until it gives up. With
    // the measurement off, the guess below is used as it stands, and in a match it lands the crosshair in one move.
    bool autoCalibrate = false;           ///< Measure how the game answers the assist finger instead of trusting the two numbers below.
    // Measured on this phone in the test scene: a finger pixel turns the camera about three screen
    // pixels. Starting at 1.5 made every correction land half way, which reads as "it aims at the
    // chest" until the learner crawls up to the real value over ten seconds of fighting.
    float sceneGain = 3.0f;               ///< How far the scene slides per pixel the assist finger moves (the guess used until measured).
    float actuationDelayMs = 50.0f;       ///< How long the game takes to react to the finger (the guess used until measured).
    bool invertY = false;                 ///< The game looks up when the finger moves down.
    float learnedGainX = 0.0f;            ///< What was measured last time; 0 means nothing was. Keeps the next start close.
    float learnedGainY = 0.0f;
    float learnedDelayMs = 0.0f;
    float learnedConfidence = 0.0f;       ///< 0 to 1: how well that measurement was backed.
    // Bench fork: 0.38 rather than 0.78. At 0.78 the finger parked on the game's right-hand control
    // cluster and the contact bounce read as taps on scope, reload and fire.
    float anchorX = 0.38f;                ///< Where the assist finger rests, as a fraction of the display width...
    float anchorY = 0.45f;                ///< ...and height.
    float anchorRadius = 250.0f;          ///< The finger never travels further than this from its resting place.
    bool showAnchor = false;              ///< Draw that resting area on screen.
    float anchorOpacity = 0.3f;

    // --- Fire finger (experimental) ---
    // Bench fork: off. Firing is the player's job; a second finger tappping 8 times a second toggled
    // the game's own fire modes and reloaded mid-fight.
    bool fireEnabled = false;            ///< A second finger presses the game's fire button while the aim is on a target.
    int fireMode = 1;                     ///< 0 hold the button, 1 tap it again and again, 2 tap in bursts.
    float fireRate = 8.0f;                ///< Taps a second, 2 to 15.
    int fireBurstTaps = 3;                ///< Taps in a burst, 2 to 6.
    float fireDelayMs = 30.0f;            ///< How long the aim must stay on a target before the first press, 0 to 300 ms.
    bool fireVary = true;                 ///< Vary each tap's timing and place a little.
    float fireX = 0.917f;                  ///< Where the game's fire button is, as a fraction of the display width...
    float fireY = 0.815f;                  ///< ...and height.
    float fireRadius = 95.0f;             ///< The button's size, in pixels.
    bool showFireButton = true;           ///< Draw the fire button's place on screen while the fire finger is on.

    // --- App ---
    int touchBackend = static_cast<int>(TouchBackend::kAuto);
    bool streamerMode = false;            ///< Hide the overlay from screenshots and recordings.
    int language = 0;                     ///< 0 English, 1 Chinese, 2 Russian.

    /// Brings every value into its allowed range.
    void clamp();

    /// The settings a fresh install starts with. The language is kept so the screen stays readable.
    Settings resetKeepingLanguage() const;

    /**
     * Where the assist's finger really works on a display of this size: the resting place and radius set,
     * with the radius brought down to the nearest edge of the display. A finger sent past an edge stays on it
     * while the controller counts the whole move, and the camera is credited with a turn the game never saw.
     * A display of no size gives the settings as they are.
     */
    TouchArea touchAreaOn(float displayWidth, float displayHeight) const;

    /// Where the fire button is on a display of this size, in display pixels, its centre kept on the display.
    TouchArea fireButtonOn(float displayWidth, float displayHeight) const;
};

}  // namespace aimbuddy

#endif  // AIMBUDDY_SETTINGS_SETTINGS_H
