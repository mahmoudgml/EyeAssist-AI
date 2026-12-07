import Foundation
import MediaPipeTasksVision

/// Converts MediaPipe FaceLandmarkerResult into the compact cross-platform dictionary
/// consumed by Dart's `RawFaceFeatures.fromMap`.
enum FeaturePacketMapper {

  static func emptyPacket(timestampMs: Int64) -> [String: Any] {
    return [
      "timestampMs": timestampMs,
      "faceDetected": false,
    ]
  }

  static func toPacket(result: FaceLandmarkerResult, timestampMs: Int64) -> [String: Any] {
    guard let lm = result.faceLandmarks.first, lm.count >= 478 else {
      return emptyPacket(timestampMs: timestampMs)
    }

    var blendshapes: [String: Double] = [:]
    if let categories = result.faceBlendshapes.first?.categories {
      for cat in categories {
        if let name = cat.categoryName {
          blendshapes[name] = Double(cat.score)
        }
      }
    }

    var headYaw = 0.0
    var headPitch = 0.0
    var headRoll = 0.0
    if let mat = result.facialTransformationMatrixes.first {
      // Query by explicit (row, column) so column-major storage matches Python row-major math
      let (yaw, pitch, roll) = extractEulerFromTransformMatrix(mat)
      headYaw = yaw
      headPitch = pitch
      headRoll = roll
    }

    return [
      "timestampMs": timestampMs,
      "faceDetected": true,
      // Eye 1 (viewer-left / subject-right)
      "eye1OuterX": Double(lm[33].x),
      "eye1OuterY": Double(lm[33].y),
      "eye1InnerX": Double(lm[133].x),
      "eye1InnerY": Double(lm[133].y),
      "eye1UpperX": Double(lm[159].x),
      "eye1UpperY": Double(lm[159].y),
      "eye1LowerX": Double(lm[145].x),
      "eye1LowerY": Double(lm[145].y),
      "eye1IrisX": Double(lm[468].x),
      "eye1IrisY": Double(lm[468].y),
      // Eye 2 (viewer-right / subject-left)
      "eye2InnerX": Double(lm[362].x),
      "eye2InnerY": Double(lm[362].y),
      "eye2OuterX": Double(lm[263].x),
      "eye2OuterY": Double(lm[263].y),
      "eye2UpperX": Double(lm[386].x),
      "eye2UpperY": Double(lm[386].y),
      "eye2LowerX": Double(lm[374].x),
      "eye2LowerY": Double(lm[374].y),
      "eye2IrisX": Double(lm[473].x),
      "eye2IrisY": Double(lm[473].y),
      // Blendshapes
      "eyeBlinkLeft": blendshapes["eyeBlinkLeft"] ?? 0.0,
      "eyeBlinkRight": blendshapes["eyeBlinkRight"] ?? 0.0,
      "eyeLookInLeft": blendshapes["eyeLookInLeft"] ?? 0.0,
      "eyeLookOutLeft": blendshapes["eyeLookOutLeft"] ?? 0.0,
      "eyeLookUpLeft": blendshapes["eyeLookUpLeft"] ?? 0.0,
      "eyeLookDownLeft": blendshapes["eyeLookDownLeft"] ?? 0.0,
      "eyeLookInRight": blendshapes["eyeLookInRight"] ?? 0.0,
      "eyeLookOutRight": blendshapes["eyeLookOutRight"] ?? 0.0,
      "eyeLookUpRight": blendshapes["eyeLookUpRight"] ?? 0.0,
      "eyeLookDownRight": blendshapes["eyeLookDownRight"] ?? 0.0,
      // Head pose Euler angles (radians)
      "headYaw": headYaw,
      "headPitch": headPitch,
      "headRoll": headRoll,
    ]
  }

  private static func extractEulerFromTransformMatrix(
    _ mat: TransformMatrix
  ) -> (Double, Double, Double) {
    let r00 = Double(mat.value(atRow: 0, column: 0))
    let r10 = Double(mat.value(atRow: 1, column: 0))
    let r11 = Double(mat.value(atRow: 1, column: 1))
    let r12 = Double(mat.value(atRow: 1, column: 2))
    let r20 = Double(mat.value(atRow: 2, column: 0))
    let r21 = Double(mat.value(atRow: 2, column: 1))
    let r22 = Double(mat.value(atRow: 2, column: 2))

    let sy = sqrt(r00 * r00 + r10 * r10)
    if sy > 1e-6 {
      let pitch = atan2(r21, r22)
      let yaw = atan2(-r20, sy)
      let roll = atan2(r10, r00)
      return (yaw, pitch, roll)
    } else {
      let pitch = atan2(-r12, r11)
      let yaw = atan2(-r20, sy)
      return (yaw, pitch, 0.0)
    }
  }
}
