Pod::Spec.new do |s|
  s.name             = 'eye_assist_gaze'
  s.version          = '0.1.0'
  s.summary          = 'EyeAssist Phase 1 on-device eye-gaze tracking plugin powered by MediaPipe Face Landmarker.'
  s.description      = 'Cross-platform Flutter plugin for local, offline eye-gaze tracking with Ridge calibration and One-Euro smoothing.'
  s.homepage         = 'https://github.com/eyeassist/eye_assist_gaze'
  s.license          = { :type => 'Apache-2.0' }
  s.author           = { 'EyeAssist AI Team' => 'ai@eyeassist.local' }
  s.source           = { :path => '.' }
  s.source_files     = 'Classes/**/*.swift'
  s.dependency       'Flutter'
  s.dependency       'MediaPipeTasksVision'
  s.platform         = :ios, '13.0'
  s.swift_version    = '5.9'

  s.pod_target_xcconfig = { 'DEFINES_MODULE' => 'YES' }
end
