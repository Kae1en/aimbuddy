package com.aimbuddy

import android.content.Context
import android.util.Log
import java.io.File

/**
 * Debug-build only: scores the installed model on frames whose answers are already known.
 *
 * Every claim about this assist has come from a training run on somebody else's pictures. This runs
 * the model that is actually installed, on the frames the phone actually harvested, and prints how
 * many of the heads and bodies a person would draw it finds. A number from here is about the phone;
 * a number from the trainer is about the trainer.
 *
 * adb shell am broadcast -a com.aimbuddy.bench.EVAL \
 *   --es images /sdcard/ffeval/images --es labels /sdcard/ffeval/labels --ef conf 0.30 \
 *   -n com.ollie.bench.debug/com.aimbuddy.BenchControl
 */
internal object BenchEval {

    private const val TAG = "BenchEval"

    fun run(context: Context, imagesDir: String, labelsDir: String, confidence: Float): String {
        if (!File(imagesDir).isDirectory) {
            return "no frames at $imagesDir"
        }
        val catalog = ModelCatalog(context)
        val model = catalog.getActiveModel() ?: return "no model installed"
        Log.i(TAG, "scoring ${model.files.modelPath} on $imagesDir at $confidence")
        val spec = ModelProfileSpec.readFor(model.files.modelPath)
        val summary = NativeBridge.evaluateFrames(
            model.files.formatCode,
            model.files.modelPath,
            model.files.weightsPath,
            spec.roles,
            spec.endToEnd,
            spec.inputSize,
            imagesDir,
            labelsDir,
            confidence,
            File(imagesDir).parentFile?.let { File(it, "eval_partial.csv").path } ?: "",
        )
        Log.i(TAG, "\n$summary")
        return summary
    }
}
