import 'dart:math' as math;

class _LowPassFilter {
  bool _initialized = false;
  double _y = 0.0;

  double get lastValue => _y;

  void reset() {
    _initialized = false;
    _y = 0.0;
  }

  double filter(double value, double alpha) {
    if (!_initialized) {
      _initialized = true;
      _y = value;
      return value;
    }
    _y = alpha * value + (1.0 - alpha) * _y;
    return _y;
  }
}

/// Adaptive 1D One-Euro filter (Casiez et al., CHI 2012).
class OneEuroFilter1D {
  OneEuroFilter1D({
    this.minCutoff = 0.45,
    this.beta = 0.35,
    this.dCutoff = 1.0,
  });

  final double minCutoff;
  final double beta;
  final double dCutoff;

  final _LowPassFilter _xFilter = _LowPassFilter();
  final _LowPassFilter _dxFilter = _LowPassFilter();
  double? _lastTimestampSec;

  static double _alpha(double cutoff, double dt) {
    final tau = 1.0 / (2.0 * math.pi * math.max(cutoff, 1e-6));
    return 1.0 / (1.0 + tau / math.max(dt, 1e-6));
  }

  void reset() {
    _xFilter.reset();
    _dxFilter.reset();
    _lastTimestampSec = null;
  }

  /// Seed the filter at a known clean value with zero velocity (avoids alpha=1.0 spike).
  void reanchor(double value, double timestampSec) {
    _xFilter.reset();
    _dxFilter.reset();
    _xFilter.filter(value, 1.0);
    _dxFilter.filter(0.0, 1.0);
    _lastTimestampSec = timestampSec;
  }

  double filter(double value, double timestampSec) {
    if (_lastTimestampSec == null) {
      _lastTimestampSec = timestampSec;
      _dxFilter.filter(0.0, 1.0);
      return _xFilter.filter(value, 1.0);
    }

    var dt = timestampSec - _lastTimestampSec!;
    if (dt <= 1e-6) {
      dt = 1.0 / 30.0;
    }
    _lastTimestampSec = timestampSec;

    final dValue = (value - _xFilter.lastValue) / dt;
    final edValue = _dxFilter.filter(dValue, _alpha(dCutoff, dt));
    final cutoff = minCutoff + beta * edValue.abs();
    return _xFilter.filter(value, _alpha(cutoff, dt));
  }
}

/// Independent X/Y One-Euro filter for 2D normalized gaze coordinates.
class OneEuroFilter2D {
  OneEuroFilter2D({
    double minCutoff = 0.45,
    double beta = 0.35,
    double dCutoff = 1.0,
  })  : _fx = OneEuroFilter1D(minCutoff: minCutoff, beta: beta, dCutoff: dCutoff),
        _fy = OneEuroFilter1D(minCutoff: minCutoff, beta: beta, dCutoff: dCutoff);

  final OneEuroFilter1D _fx;
  final OneEuroFilter1D _fy;

  void reset() {
    _fx.reset();
    _fy.reset();
  }

  void reanchor(double x, double y, int timestampMs) {
    final tSec = timestampMs / 1000.0;
    _fx.reanchor(x, tSec);
    _fy.reanchor(y, tSec);
  }

  (double, double) filter(double x, double y, int timestampMs) {
    final tSec = timestampMs / 1000.0;
    return (_fx.filter(x, tSec), _fy.filter(y, tSec));
  }
}
