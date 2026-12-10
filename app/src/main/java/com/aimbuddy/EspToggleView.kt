package com.aimbuddy

import android.content.Context
import android.graphics.Canvas
import android.graphics.Paint
import android.graphics.RectF
import android.graphics.Typeface
import android.view.View

/**
 * The ESP switch: a small pill the player taps to turn the target outlines on and off without opening
 * the menu.
 *
 * It is a window of its own and the only reason it exists is that the full-screen overlay gives every
 * touch to the game — by design, so it can never steal a shot. A switch therefore cannot live in it
 * while a match is running. This one is small, sits where the menu button sits, and can be dragged
 * out of the way like it.
 *
 * The fill says what state it is in without a word being read: lit green for on, dull for off. The
 * word is there for anyone who does not know the colour.
 */
class EspToggleView(context: Context) : View(context) {

    private val density = context.resources.displayMetrics.density

    private val fill = Paint(Paint.ANTI_ALIAS_FLAG).apply { style = Paint.Style.FILL }
    private val rim = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        style = Paint.Style.STROKE
        strokeWidth = 1.5f * density
    }
    private val label = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        textAlign = Paint.Align.CENTER
        typeface = Typeface.create(Typeface.DEFAULT, Typeface.BOLD)
        textSize = 12.0f * density
    }

    private val bounds = RectF()

    /** Whether the outlines are being drawn; only changes what the pill looks like. */
    var on: Boolean = true
        set(value) {
            if (field == value) {
                return
            }
            field = value
            invalidate()
        }

    // A tap makes OverlayController call this, and so does an accessibility service pressing the button.
    override fun performClick(): Boolean = super.performClick()

    override fun onDraw(canvas: Canvas) {
        val inset = rim.strokeWidth * 0.5f
        val radius = height * 0.5f
        bounds.set(inset, inset, width - inset, height - inset)

        fill.color = if (on) LIT else DULL
        rim.color = if (on) LIT_RIM else DULL_RIM
        label.color = if (on) LIT_TEXT else DULL_TEXT

        canvas.drawRoundRect(bounds, radius, radius, fill)
        canvas.drawRoundRect(bounds, radius, radius, rim)

        val baseline = height * 0.5f - (label.descent() + label.ascent()) * 0.5f
        canvas.drawText("ESP", width * 0.5f, baseline, label)
    }

    private companion object {
        const val LIT = 0xFF22C55E.toInt()
        const val LIT_RIM = 0xFFDCFCE7.toInt()
        const val LIT_TEXT = 0xFF052E16.toInt()
        const val DULL = 0xCC20242B.toInt()
        const val DULL_RIM = 0x80FFFFFF.toInt()
        const val DULL_TEXT = 0xFF9AA3AF.toInt()
    }
}