package com.aimbuddy

import android.content.Context
import android.os.Handler
import android.os.Looper
import android.os.SystemClock
import android.util.DisplayMetrics
import android.util.Log
import android.view.WindowManager

/**
 * Debug-build only: hands the pipeline one stand-in target at a time, parked a fixed distance
 * from the crosshair, and holds it there until it moves on.
 *
 * This is the test that matters. The playground scene puts figures wherever the scene puts them,
 * so a run there can land with the nearest target already under the crosshair — nothing to
 * correct, no finger, and a trace full of zeroes that says nothing about whether the assist can
 * move. Here the target starts hundreds of pixels away every time, so a trace taken during a run
 * answers three questions in plain numbers:
 *
 *   does the finger go down at all,
 *   does the error fall from the starting offset, and
 *   does it stop on target or hang short of it.
 *
 * adb shell am broadcast -a com.aimbuddy.bench.SELFTEST -n <pkg>/com.aimbuddy.BenchControl
 */
internal object BenchSelfTest {

    private const val TAG = "BenchSelfTest"

    /** A little over one display frame, so every step has a fresh scene to aim at. */
    private const val TICK_MS = 15L

    /** How long each stand-in target stays put. Long enough for the aim to arrive and settle. */
    private const val HOLD_MS = 3_500L

    /** How tall the stand-in person is on screen, in pixels, head to feet. */
    private const val FIGURE = 300f

    /**
     * Where the stand-in head sits, as an offset from the crosshair. Each is far enough that the
     * assist has to drag to reach it, and inside the 360 px reach so it is not refused outright.
     */
    private val script = arrayOf(
        floatArrayOf(210f, 130f),
        floatArrayOf(-230f, -150f),
        floatArrayOf(0f, 240f),
        floatArrayOf(-190f, 60f),
    )

    private val handler = Handler(Looper.getMainLooper())
    private val empty = FloatArray(0)
    private val box = FloatArray(5)

    private var startedAt = 0L
    private var centreX = 0f
    private var centreY = 0f
    private var running = false

    private val tick = object : Runnable {
        override fun run() {
            if (!running) return
            val elapsed = SystemClock.uptimeMillis() - startedAt
            val index = (elapsed / HOLD_MS).toInt()
            if (index >= script.size) {
                // An empty scene is how the pipeline is told nobody is there; it must not read as a target at 0,0.
                DebugHooks.feedDetections(empty, System.nanoTime())
                running = false
                DebugHooks.useSyntheticDetections(false)
                Log.i(TAG, "done after $elapsed ms")
                return
            }

            // The same box shape the playground feeds a person, so the aim-point maths under test is
            // the maths that runs in a game: head 6.5% down from the top, body 40% wide, feet at the bottom.
            val headX = centreX + script[index][0]
            val headY = centreY + script[index][1]
            box[0] = headX - 0.2f * FIGURE
            box[1] = headY - 0.065f * FIGURE
            box[2] = 0.4f * FIGURE
            box[3] = 1.01f * FIGURE
            box[4] = 0.92f
            DebugHooks.feedDetections(box, System.nanoTime())
            handler.postDelayed(this, TICK_MS)
        }
    }

    fun start(context: Context) {
        val manager = context.getSystemService(Context.WINDOW_SERVICE) as WindowManager
        val metrics = DisplayMetrics()
        @Suppress("DEPRECATION")
        manager.defaultDisplay.getRealMetrics(metrics)
        centreX = metrics.widthPixels / 2f
        centreY = metrics.heightPixels / 2f
        startedAt = SystemClock.uptimeMillis()
        running = true
        handler.removeCallbacks(tick)
        DebugHooks.useSyntheticDetections(true)
        handler.post(tick)
        Log.i(TAG, "started at ${centreX}x${centreY}: ${script.size} targets of $HOLD_MS ms")
    }

    fun stop() {
        running = false
        handler.removeCallbacks(tick)
        DebugHooks.useSyntheticDetections(false)
        Log.i(TAG, "stopped")
    }
}
