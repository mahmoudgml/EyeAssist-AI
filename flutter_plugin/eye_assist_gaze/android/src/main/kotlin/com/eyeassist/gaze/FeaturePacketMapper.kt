package com.eyeassist.gaze

import com.google.mediapipe.tasks.vision.facelandmarker.FaceLandmarkerResult
import kotlin.math.atan2
import kotlin.math.sqrt

/**
 * Extracts a compact, cross-platform feature map from a MediaPipe FaceLandmarkerResult.
 * Raw camera frames never leave native memory.
 */
object FeaturePacketMapper {

    fun emptyPacket(timestampMs: Long): Map<String, Any> = mapOf(
        "timestampMs" to timestampMs,
        "faceDetected" to false,
    )

    fun toPacket(result: FaceLandmarkerResult, timestampMs: Long): Map<String, Any> {
        val faces = result.faceLandmarks()
        if (faces.isEmpty() || faces[0].size < 478) {
            return emptyPacket(timestampMs)
        }

        val lm = faces[0]
        val blendshapes = mutableMapOf<String, Double>()
        val bsOptional = result.faceBlendshapes()
        if (bsOptional.isPresent && bsOptional.get().isNotEmpty()) {
            for (cat in bsOptional.get()[0]) {
                blendshapes[cat.categoryName()] = cat.score().toDouble()
            }
        }

        var headYaw = 0.0
        var headPitch = 0.0
        var headRoll = 0.0
        val matOptional = result.facialTransformationMatrixes()
        if (matOptional.isPresent && matOptional.get().isNotEmpty()) {
            val m = matOptional.get()[0]
            if (m.size == 16) {
                val (yaw, pitch, roll) = extractEulerFromMatrix4x4(m)
                headYaw = yaw
                headPitch = pitch
                headRoll = roll
            }
        }

        return mapOf(
            "timestampMs" to timestampMs,
            "faceDetected" to true,
            // Eye 1 (viewer-left / subject-right)
            "eye1OuterX" to lm[33].x().toDouble(),
            "eye1OuterY" to lm[33].y().toDouble(),
            "eye1InnerX" to lm[133].x().toDouble(),
            "eye1InnerY" to lm[133].y().toDouble(),
            "eye1UpperX" to lm[159].x().toDouble(),
            "eye1UpperY" to lm[159].y().toDouble(),
            "eye1LowerX" to lm[145].x().toDouble(),
            "eye1LowerY" to lm[145].y().toDouble(),
            "eye1IrisX" to lm[468].x().toDouble(),
            "eye1IrisY" to lm[468].y().toDouble(),
            // Eye 2 (viewer-right / subject-left)
            "eye2InnerX" to lm[362].x().toDouble(),
            "eye2InnerY" to lm[362].y().toDouble(),
            "eye2OuterX" to lm[263].x().toDouble(),
            "eye2OuterY" to lm[263].y().toDouble(),
            "eye2UpperX" to lm[386].x().toDouble(),
            "eye2UpperY" to lm[386].y().toDouble(),
            "eye2LowerX" to lm[374].x().toDouble(),
            "eye2LowerY" to lm[374].y().toDouble(),
            "eye2IrisX" to lm[473].x().toDouble(),
            "eye2IrisY" to lm[473].y().toDouble(),
            // Blendshapes
            "eyeBlinkLeft" to (blendshapes["eyeBlinkLeft"] ?: 0.0),
            "eyeBlinkRight" to (blendshapes["eyeBlinkRight"] ?: 0.0),
            "eyeLookInLeft" to (blendshapes["eyeLookInLeft"] ?: 0.0),
            "eyeLookOutLeft" to (blendshapes["eyeLookOutLeft"] ?: 0.0),
            "eyeLookUpLeft" to (blendshapes["eyeLookUpLeft"] ?: 0.0),
            "eyeLookDownLeft" to (blendshapes["eyeLookDownLeft"] ?: 0.0),
            "eyeLookInRight" to (blendshapes["eyeLookInRight"] ?: 0.0),
            "eyeLookOutRight" to (blendshapes["eyeLookOutRight"] ?: 0.0),
            "eyeLookUpRight" to (blendshapes["eyeLookUpRight"] ?: 0.0),
            "eyeLookDownRight" to (blendshapes["eyeLookDownRight"] ?: 0.0),
            // Head pose Euler angles (radians)
            "headYaw" to headYaw,
            "headPitch" to headPitch,
            "headRoll" to headRoll,
        )
    }

    /**
     * MediaPipe Android facialTransformationMatrixes are column-major 4x4 arrays:
     * element(row, col) = m[col * 4 + row].
     */
    private fun extractEulerFromMatrix4x4(m: FloatArray): Triple<Double, Double, Double> {
        val r00 = m[0].toDouble()  // (0, 0)
        val r10 = m[1].toDouble()  // (1, 0)
        val r20 = m[2].toDouble()  // (2, 0)
        val r11 = m[5].toDouble()  // (1, 1)
        val r21 = m[6].toDouble()  // (2, 1)
        val r12 = m[9].toDouble()  // (1, 2)
        val r22 = m[10].toDouble() // (2, 2)

        val sy = sqrt(r00 * r00 + r10 * r10)
        return if (sy > 1e-6) {
            val pitch = atan2(r21, r22)
            val yaw = atan2(-r20, sy)
            val roll = atan2(r10, r00)
            Triple(yaw, pitch, roll)
        } else {
            val pitch = atan2(-r12, r11)
            val yaw = atan2(-r20, sy)
            Triple(yaw, pitch, 0.0)
        }
    }
}
