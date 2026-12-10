package com.aimbuddy

import android.content.BroadcastReceiver
import android.content.Context
import android.content.Intent
import android.util.Log
import java.io.File

/**
 * Debug-build only: lets a shell on the phone drive the assist without touching the screen.
 *
 * ```
 * adb shell am broadcast -a com.aimbuddy.bench.ASSIST --ez on true  -n com.aimbuddy.debug/com.aimbuddy.BenchControl
 * adb shell am broadcast -a com.aimbuddy.bench.TRACE  --ez on true  -n com.aimbuddy.debug/com.aimbuddy.BenchControl
 * adb shell am broadcast -a com.aimbuddy.bench.TRACE  --ez on false -n com.aimbuddy.debug/com.aimbuddy.BenchControl
 * adb shell am broadcast -a com.aimbuddy.bench.DUMP                 -n com.aimbuddy.debug/com.aimbuddy.BenchControl
 * ```
 *
 * TRACE off writes `aim.csv` (one row per aim step) and `motion.csv` (one row per measured
 * slide of the picture) to the app's external files directory, where `adb shell` can read them.
 */
class BenchControl : BroadcastReceiver() {

    override fun onReceive(context: Context, intent: Intent) {
        val dir = context.getExternalFilesDir(null) ?: context.filesDir
        try {
            when (intent.action) {
                ACTION_ASSIST -> {
                    val on = intent.getBooleanExtra("on", true)
                    DebugHooks.enableAssist(on)
                    Log.i(TAG, "assist=$on")
                }

                ACTION_TRACE -> {
                    val on = intent.getBooleanExtra("on", true)
                    if (on) {
                        DebugHooks.startTrace()
                        Log.i(TAG, "trace started")
                    } else {
                        val ok = DebugHooks.writeTrace("$dir/aim.csv", "$dir/motion.csv")
                        Log.i(TAG, "trace written=$ok dir=$dir")
                    }
                }

                // The stand-in game: targets handed to the pipeline as plain numbers, so the whole
                // chain (model skipped, aim step, finger, touch helper) runs with no game open.
                ACTION_SYNTHETIC -> {
                    val on = intent.getBooleanExtra("on", true)
                    DebugHooks.useSyntheticDetections(on)
                    Log.i(TAG, "synthetic=$on")
                }

                // A target parked a known distance off the crosshair, so the trace shows whether
                // the assist drags the finger and how far the error actually falls.
                ACTION_SELFTEST -> {
                    DebugHooks.enableAssist(true)
                    BenchSelfTest.start(context)
                    Log.i(TAG, "self-test started, assist on")
                }

                // Keeps the frames the model was shown as training data: one round of play becomes the next
                // model's training set, with the boxes the tracker was sure of as the labels.
                ACTION_HARVEST -> {
                    if (intent.getBooleanExtra("stop", false)) {
                        DebugHooks.stopHarvest()
                        Log.i(TAG, "harvest stopped")
                    } else {
                        val limit = intent.getIntExtra("limit", 60)
                        val where = intent.getStringExtra("dir") ?: "$dir/harvest"
                        File(where).mkdirs()
                        DebugHooks.startHarvest(where, limit)
                        Log.i(TAG, "harvest started in $where, limit $limit")
                    }
                }

                // A handful of frames exactly as the model is shown them, for when it finds nothing and the
                // reason is not in the numbers.
                ACTION_LOOK -> {
                    val count = intent.getIntExtra("count", 3)
                    val gapMs = intent.getIntExtra("gap", 700)
                    val where = intent.getStringExtra("dir") ?: "$dir/look"
                    File(where).mkdirs()
                    DebugHooks.look(where, count, gapMs)
                    Log.i(TAG, "looking, $count frames into $where")
                }

                ACTION_DUMP -> {
                    DebugHooks.dumpFrame("$dir/frame.ppm")
                    Log.i(TAG, "frame dumped to $dir/frame.ppm")
                }

                // The installed model against frames whose answers are known: the only number that says
                // whether the thing on the phone can see a player in the game it has to play.
                //
                // On its own thread: a hundred frames of inference is far longer than a broadcast receiver
                // is allowed to stay busy, and the answer is written next to the frames as well as logged,
                // so a process that is killed afterwards still leaves its measurement behind.
                ACTION_EVAL -> {
                    val images = intent.getStringExtra("images") ?: "$dir/eval/images"
                    val labels = intent.getStringExtra("labels") ?: "$dir/eval/labels"
                    val confidence = intent.getFloatExtra("conf", 0.30f)
                    val out = intent.getStringExtra("out") ?: "$dir/eval.txt"
                    Thread {
                        val summary = try {
                            BenchEval.run(context, images, labels, confidence)
                        } catch (t: Throwable) {
                            "eval failed: ${t.message}"
                        }
                        Log.i(TAG, "eval:\n$summary")
                        try {
                            File(out).writeText(summary)
                        } catch (t: Throwable) {
                            Log.e(TAG, "could not write $out", t)
                        }
                    }.start()
                }

                else -> Log.w(TAG, "unknown action ${intent.action}")
            }
        } catch (t: Throwable) {
            Log.e(TAG, "failed on ${intent.action}", t)
        }
    }

    companion object {
        private const val TAG = "BenchControl"
        const val ACTION_ASSIST = "com.aimbuddy.bench.ASSIST"
        const val ACTION_TRACE = "com.aimbuddy.bench.TRACE"
        const val ACTION_DUMP = "com.aimbuddy.bench.DUMP"
        const val ACTION_SYNTHETIC = "com.aimbuddy.bench.SYNTHETIC"
        const val ACTION_SELFTEST = "com.aimbuddy.bench.SELFTEST"
        const val ACTION_HARVEST = "com.aimbuddy.bench.HARVEST"
        const val ACTION_LOOK = "com.aimbuddy.bench.LOOK"
        const val ACTION_EVAL = "com.aimbuddy.bench.EVAL"
    }
}
