import 'dart:async';
import 'dart:collection';
import 'dart:convert';
import 'dart:math' as math;

import 'package:eye_assist_gaze/eye_assist_gaze.dart';
import 'package:flutter/material.dart';
import 'package:permission_handler/permission_handler.dart';

void main() {
  runApp(const EyeAssistHarnessApp());
}

/// Developer integration & diagnostic harness for Phase 1 Eye-Gaze Tracking.
///
/// Keeps Normal Live Tracking Mode strictly separate from an optional developer
/// Diagnostic Mode (900ms settle window, hidden live cursor during point-target
/// sampling, stationary jitter measurement, and configurable radial proximity checks).
/// Intentionally omits the Patient Mode virtual keyboard (owned by Flutter UI).
class EyeAssistHarnessApp extends StatelessWidget {
  const EyeAssistHarnessApp({super.key});

  @override
  Widget build(BuildContext context) {
    return MaterialApp(
      title: 'EyeAssist Gaze Harness',
      debugShowCheckedModeBanner: false,
      theme: ThemeData.dark(useMaterial3: true),
      home: const GazeHarnessPage(),
    );
  }
}

class GazeHarnessPage extends StatefulWidget {
  const GazeHarnessPage({super.key});

  @override
  State<GazeHarnessPage> createState() => _GazeHarnessPageState();
}

class _GazeHarnessPageState extends State<GazeHarnessPage>
    with WidgetsBindingObserver {
  EyeGazeTracker? _tracker;
  StreamSubscription<GazePoint>? _gazeSub;
  StreamSubscription<TrackingState>? _stateSub;

  bool _useMock = false;
  bool _running = false;
  bool _calibrating = false;

  // Isolated developer Diagnostic Mode state (off by default)
  bool _diagnosticMode = false;
  bool _evaluating = false;
  double _diagnosticHitRadiusNorm = 0.12;
  EvaluationSummary? _lastEval;

  static const List<double> _toleranceOptions = <double>[0.08, 0.10, 0.12, 0.15];

  GazePoint? _latestGaze;
  TrackingState _state = TrackingState.uninitialized;
  Offset? _activeTarget;
  String _statusBanner = 'Press Start to initialize tracker.';
  CalibrationReport? _lastReport;

  final Queue<int> _frameTimestampsMs = Queue<int>();
  double _liveFps = 0.0;

  // Interleaved (non-monotonic) 9-point grid so slow posture settling never correlates with Y
  static const List<Offset> _ninePointGrid = <Offset>[
    Offset(0.50, 0.50),
    Offset(0.10, 0.12),
    Offset(0.90, 0.88),
    Offset(0.90, 0.12),
    Offset(0.10, 0.88),
    Offset(0.50, 0.12),
    Offset(0.50, 0.88),
    Offset(0.10, 0.50),
    Offset(0.90, 0.50),
  ];

  static const List<Offset> _evalGrid = <Offset>[
    Offset(0.20, 0.22),
    Offset(0.40, 0.22),
    Offset(0.60, 0.22),
    Offset(0.80, 0.22),
    Offset(0.20, 0.50),
    Offset(0.40, 0.50),
    Offset(0.60, 0.50),
    Offset(0.80, 0.50),
    Offset(0.20, 0.78),
    Offset(0.40, 0.78),
    Offset(0.60, 0.78),
    Offset(0.80, 0.78),
  ];

  @override
  void initState() {
    super.initState();
    WidgetsBinding.instance.addObserver(this);
  }

  @override
  void dispose() {
    WidgetsBinding.instance.removeObserver(this);
    _teardownTracker();
    super.dispose();
  }

  @override
  void didChangeAppLifecycleState(AppLifecycleState state) {
    if (_tracker == null || !_running) return;
    if (state == AppLifecycleState.paused || state == AppLifecycleState.inactive) {
      _tracker!.pause();
    } else if (state == AppLifecycleState.resumed) {
      _tracker!.resume();
    }
  }

  void _recordFpsSample(int timestampMs) {
    _frameTimestampsMs.addLast(timestampMs);
    while (_frameTimestampsMs.length > 60) {
      _frameTimestampsMs.removeFirst();
    }
    if (_frameTimestampsMs.length >= 2) {
      final elapsedMs = _frameTimestampsMs.last - _frameTimestampsMs.first;
      if (elapsedMs > 0) {
        _liveFps = ((_frameTimestampsMs.length - 1) * 1000.0) / elapsedMs;
      }
    }
  }

  Future<void> _teardownTracker() async {
    await _gazeSub?.cancel();
    await _stateSub?.cancel();
    await _tracker?.dispose();
    _gazeSub = null;
    _stateSub = null;
    _tracker = null;
    _running = false;
    _frameTimestampsMs.clear();
    _liveFps = 0.0;
  }

  Future<void> _startTracker() async {
    await _teardownTracker();

    if (!_useMock) {
      final perm = await Permission.camera.request();
      if (!perm.isGranted) {
        setState(() {
          _statusBanner =
              'Camera permission denied. Enable it or switch to Mock mode.';
        });
        return;
      }
    }

    final tracker = _useMock ? MockEyeGazeTracker() : MediaPipeEyeGazeTracker();
    try {
      await tracker.initialize(const GazeTrackerConfig(targetFps: 30));
      _gazeSub = tracker.gazeStream.listen((point) {
        if (!mounted) return;
        _recordFpsSample(point.timestamp);
        setState(() => _latestGaze = point);
      });
      _stateSub = tracker.stateStream.listen((st) {
        if (!mounted) return;
        setState(() => _state = st);
      });
      await tracker.start();
      setState(() {
        _tracker = tracker;
        _running = true;
        _statusBanner = _useMock
            ? 'Mock tracker active. Run Calibration or drag on screen.'
            : 'Camera tracker active. Run 9-point calibration.';
      });
    } catch (e) {
      setState(() {
        _statusBanner = 'Start error: $e';
      });
    }
  }

  Future<void> _stopTracker() async {
    if (!_running) return;
    await _teardownTracker();
    if (!mounted) return;
    setState(() {
      _activeTarget = null;
      _calibrating = false;
      _evaluating = false;
      _latestGaze = null;
      _state = TrackingState.uninitialized;
      _statusBanner = 'Tracker stopped cleanly.';
    });
  }

  Future<void> _runCalibration() async {
    final tracker = _tracker;
    if (tracker == null || !_running || _calibrating || _evaluating) return;

    setState(() {
      _calibrating = true;
      _statusBanner = 'Look steadily at each yellow dot...';
    });

    await tracker.beginCalibration();
    for (var i = 0; i < _ninePointGrid.length; i++) {
      if (!mounted || !_running) return;
      final pt = _ninePointGrid[i];
      setState(() {
        _activeTarget = pt;
        _statusBanner = 'Calibration ${i + 1}/${_ninePointGrid.length}';
      });
      await tracker.captureCalibrationPoint(targetX: pt.dx, targetY: pt.dy);
    }

    try {
      final report = await tracker.completeCalibration(
        metadata: const <String, dynamic>{'grid': '9-point'},
      );
      if (!mounted) return;
      setState(() {
        _activeTarget = null;
        _calibrating = false;
        _lastReport = report;
        _statusBanner =
            'Calibrated | CV err=${report.meanNormalizedError.toStringAsFixed(3)} '
            '(X=${report.horizontalError.toStringAsFixed(3)}, '
            'Y=${report.verticalError.toStringAsFixed(3)})';
      });
    } catch (e) {
      if (!mounted) return;
      setState(() {
        _activeTarget = null;
        _calibrating = false;
        _statusBanner = 'Calibration failed: $e';
      });
    }
  }

  /// Runs only inside optional Diagnostic Mode:
  /// - 900ms pre-capture settling window
  /// - Live gaze cursor hidden while sampling to avoid peripheral distraction
  /// - Records per-target stationary jitter and radial point-target proximity
  Future<void> _runDiagnosticEvaluation(double widthPx, double heightPx) async {
    final tracker = _tracker;
    if (tracker == null || !tracker.isCalibrated || _calibrating || _evaluating) {
      setState(() {
        _statusBanner = 'Calibrate first before running diagnostic evaluation.';
      });
      return;
    }

    setState(() {
      _evaluating = true;
      _lastEval = null;
      _statusBanner =
          'Diagnostic Eval (12 unseen points, 900ms settle, cursor hidden)...';
    });

    final observations = <TargetObservation>[];

    for (var i = 0; i < _evalGrid.length; i++) {
      if (!mounted || !_running) return;
      final pt = _evalGrid[i];
      setState(() {
        _activeTarget = pt;
        _statusBanner = 'Diagnostic ${i + 1}/${_evalGrid.length} — Focus on blue dot';
      });

      // 900ms settle window matching validated Run #4 / Run #5 clean protocol
      await Future<void>.delayed(const Duration(milliseconds: 900));

      final samples = <GazePoint>[];
      final sub = tracker.gazeStream.listen((g) {
        if (g.state.isSafeForSelection && g.confidence >= 0.50) {
          samples.add(g);
        }
      });
      await Future<void>.delayed(const Duration(milliseconds: 850));
      await sub.cancel();

      if (samples.isNotEmpty) {
        final mx = samples.map((e) => e.x).reduce((a, b) => a + b) / samples.length;
        final my = samples.map((e) => e.y).reduce((a, b) => a + b) / samples.length;

        var normVarSum = 0.0;
        var pxVarSum = 0.0;
        for (final s in samples) {
          final dx = s.x - mx;
          final dy = s.y - my;
          normVarSum += dx * dx + dy * dy;
          final dpx = dx * widthPx;
          final dpy = dy * heightPx;
          pxVarSum += dpx * dpx + dpy * dpy;
        }
        final jitNorm = math.sqrt(normVarSum / samples.length);
        final jitPx = math.sqrt(pxVarSum / samples.length);

        observations.add(
          TargetObservation(
            targetX: pt.dx,
            targetY: pt.dy,
            predictedX: mx,
            predictedY: my,
            sampleCount: samples.length,
            jitterStdNorm: jitNorm,
            jitterStdPx: jitPx,
          ),
        );
      }
    }

    if (!mounted) return;
    setState(() {
      _activeTarget = null;
      _evaluating = false;
      if (observations.isEmpty) {
        _statusBanner = 'Diagnostic evaluation collected no high-confidence samples.';
      } else {
        final summary = computeEvaluationSummary(
          observations: observations,
          screenWidthPx: widthPx,
          screenHeightPx: heightPx,
          meanFps: _liveFps > 0 ? _liveFps : null,
          diagnosticHitRadiusNorm: _diagnosticHitRadiusNorm,
        );
        _lastEval = summary;
        _statusBanner =
            'Diag (${summary.targetsEvaluated} pts) | '
            'Mean=${summary.meanNormError.toStringAsFixed(3)} '
            '(${summary.meanPixelError.toStringAsFixed(1)} px), '
            'Jitter=${(summary.meanFixationJitterPx ?? 0.0).toStringAsFixed(1)} px | '
            'Radial Hit(r=${_diagnosticHitRadiusNorm.toStringAsFixed(2)})='
            '${summary.diagnosticTargetHitCount}/${summary.targetsEvaluated}';
      }
    });
  }

  Color _stateBadgeColor(TrackingState state) {
    switch (state) {
      case TrackingState.tracking:
        return Colors.green;
      case TrackingState.blinking:
        return Colors.amber.shade700;
      case TrackingState.postureDrift:
        return Colors.deepOrange;
      case TrackingState.noFaceDetected:
      case TrackingState.lowLightOrOccluded:
      case TrackingState.error:
        return Colors.redAccent;
      case TrackingState.uncalibrated:
      case TrackingState.uninitialized:
        return Colors.blueGrey;
    }
  }

  @override
  Widget build(BuildContext context) {
    final dpr = MediaQuery.of(context).devicePixelRatio;
    return Scaffold(
      body: LayoutBuilder(
        builder: (context, constraints) {
          final w = constraints.maxWidth;
          final h = constraints.maxHeight;
          final gaze = _latestGaze;

          return GestureDetector(
            onPanUpdate: (details) {
              final tracker = _tracker;
              if (_useMock && tracker is MockEyeGazeTracker) {
                tracker.setSimulatedTarget(
                  details.localPosition.dx / w,
                  details.localPosition.dy / h,
                );
              }
            },
            child: Stack(
              children: <Widget>[
                // Normal Live Gaze Cursor — hidden ONLY during calibration or active diagnostic run
                if (gaze != null && !_calibrating && !_evaluating)
                  Positioned(
                    left: gaze.x * w - 18,
                    top: gaze.y * h - 18,
                    child: IgnorePointer(
                      child: Container(
                        width: 36,
                        height: 36,
                        decoration: BoxDecoration(
                          shape: BoxShape.circle,
                          border: Border.all(
                            color: gaze.state == TrackingState.blinking
                                ? Colors.amber
                                : (gaze.state.isSafeForSelection &&
                                        gaze.confidence >= 0.6
                                    ? Colors.greenAccent
                                    : Colors.redAccent),
                            width: 3,
                          ),
                        ),
                      ),
                    ),
                  ),

                // Calibration / Diagnostic Target Dot
                if (_activeTarget != null)
                  Positioned(
                    left: _activeTarget!.dx * w - 18,
                    top: _activeTarget!.dy * h - 18,
                    child: Container(
                      width: 36,
                      height: 36,
                      decoration: BoxDecoration(
                        shape: BoxShape.circle,
                        color: _calibrating ? Colors.amber : Colors.lightBlueAccent,
                        border: Border.all(color: Colors.white, width: 3),
                      ),
                    ),
                  ),

                // Top Status & Confidence Strip
                Positioned(
                  top: 36,
                  left: 16,
                  right: 16,
                  child: Row(
                    children: <Widget>[
                      Chip(
                        backgroundColor: _stateBadgeColor(_state),
                        label: Text(
                          _state.wireValue,
                          style: const TextStyle(fontSize: 12, color: Colors.white),
                        ),
                      ),
                      const SizedBox(width: 8),
                      Expanded(
                        child: Column(
                          crossAxisAlignment: CrossAxisAlignment.start,
                          mainAxisSize: MainAxisSize.min,
                          children: <Widget>[
                            Text(
                              'Confidence: ${((gaze?.confidence ?? 0.0) * 100).toStringAsFixed(0)}% | '
                              'FPS: ${_liveFps.toStringAsFixed(1)}',
                              style: const TextStyle(fontSize: 12),
                            ),
                            const SizedBox(height: 4),
                            LinearProgressIndicator(
                              value: (gaze?.confidence ?? 0.0).clamp(0.0, 1.0),
                              minHeight: 6,
                            ),
                          ],
                        ),
                      ),
                    ],
                  ),
                ),

                // Controls HUD (hides panel during active calibration/diagnostic target capture)
                if (!_calibrating && !_evaluating)
                  Positioned(
                    left: 16,
                    right: 16,
                    bottom: 24,
                    child: Card(
                      color: Colors.black87,
                      child: Padding(
                        padding: const EdgeInsets.all(12),
                        child: Column(
                          mainAxisSize: MainAxisSize.min,
                          crossAxisAlignment: CrossAxisAlignment.start,
                          children: <Widget>[
                            Text(_statusBanner, style: const TextStyle(fontSize: 13)),
                            const SizedBox(height: 6),
                            Text(
                              'JSON: ${gaze != null ? jsonEncode(gaze.toJson()) : "{}"}',
                              style: const TextStyle(
                                fontFamily: 'monospace',
                                fontSize: 11,
                                color: Colors.white70,
                              ),
                            ),
                            if (_state == TrackingState.postureDrift &&
                                _tracker?.lastDriftReason != null) ...<Widget>[
                              const SizedBox(height: 4),
                              Text(
                                'POSTURE DRIFT: ${_tracker!.lastDriftReason!}',
                                style: const TextStyle(
                                  fontSize: 11,
                                  color: Colors.deepOrangeAccent,
                                  fontWeight: FontWeight.bold,
                                ),
                              ),
                            ],
                            if (_lastReport?.warningMessage != null) ...<Widget>[
                              const SizedBox(height: 4),
                              Text(
                                _lastReport!.warningMessage!,
                                style: const TextStyle(
                                  fontSize: 11,
                                  color: Colors.orangeAccent,
                                ),
                              ),
                            ],
                            const SizedBox(height: 10),
                            Wrap(
                              spacing: 8,
                              runSpacing: 8,
                              crossAxisAlignment: WrapCrossAlignment.center,
                              children: <Widget>[
                                ElevatedButton(
                                  onPressed: _running ? null : _startTracker,
                                  child: const Text('Start'),
                                ),
                                ElevatedButton(
                                  onPressed: _running ? _stopTracker : null,
                                  child: const Text('Stop'),
                                ),
                                ElevatedButton(
                                  onPressed: _running ? _runCalibration : null,
                                  child: const Text('Calibrate (9-pt)'),
                                ),
                                Row(
                                  mainAxisSize: MainAxisSize.min,
                                  children: <Widget>[
                                    const Text('Mock', style: TextStyle(fontSize: 12)),
                                    Switch(
                                      value: _useMock,
                                      onChanged: _running
                                          ? null
                                          : (val) => setState(() => _useMock = val),
                                    ),
                                  ],
                                ),
                                Row(
                                  mainAxisSize: MainAxisSize.min,
                                  children: <Widget>[
                                    const Text(
                                      'Diagnostic Mode',
                                      style: TextStyle(fontSize: 12),
                                    ),
                                    Switch(
                                      value: _diagnosticMode,
                                      onChanged: (val) =>
                                          setState(() => _diagnosticMode = val),
                                    ),
                                  ],
                                ),
                              ],
                            ),

                            // Isolated Developer Diagnostic Sub-Panel
                            if (_diagnosticMode) ...<Widget>[
                              const Divider(height: 16),
                              const Text(
                                'Developer Diagnostic Mode (Point-Target Proximity — Not Keyboard Dwell Accuracy)',
                                style: TextStyle(
                                  fontSize: 11,
                                  fontWeight: FontWeight.bold,
                                  color: Colors.amberAccent,
                                ),
                              ),
                              const SizedBox(height: 6),
                              Wrap(
                                spacing: 10,
                                runSpacing: 8,
                                crossAxisAlignment: WrapCrossAlignment.center,
                                children: <Widget>[
                                  Row(
                                    mainAxisSize: MainAxisSize.min,
                                    children: <Widget>[
                                      const Text(
                                        'Radial Tolerance: ',
                                        style: TextStyle(fontSize: 12),
                                      ),
                                      DropdownButton<double>(
                                        value: _diagnosticHitRadiusNorm,
                                        items: _toleranceOptions
                                            .map(
                                              (r) => DropdownMenuItem<double>(
                                                value: r,
                                                child: Text(r.toStringAsFixed(2)),
                                              ),
                                            )
                                            .toList(),
                                        onChanged: (val) {
                                          if (val != null) {
                                            setState(
                                              () => _diagnosticHitRadiusNorm = val,
                                            );
                                          }
                                        },
                                      ),
                                    ],
                                  ),
                                  ElevatedButton(
                                    onPressed: _running &&
                                            (_tracker?.isCalibrated ?? false)
                                        ? () =>
                                            _runDiagnosticEvaluation(w * dpr, h * dpr)
                                        : null,
                                    child: const Text('Run 12-Pt Clean Eval'),
                                  ),
                                ],
                              ),
                              if (_lastEval != null) ...<Widget>[
                                const SizedBox(height: 6),
                                Text(
                                  'Diag JSON: ${jsonEncode(_lastEval!.toJson())}',
                                  style: const TextStyle(
                                    fontFamily: 'monospace',
                                    fontSize: 10,
                                    color: Colors.lightBlueAccent,
                                  ),
                                ),
                              ],
                            ],
                          ],
                        ),
                      ),
                    ),
                  ),
              ],
            ),
          );
        },
      ),
    );
  }
}
