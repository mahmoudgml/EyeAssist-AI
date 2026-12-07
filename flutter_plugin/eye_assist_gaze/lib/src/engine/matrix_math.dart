/// Pure-Dart linear system solver using Gaussian elimination with partial pivoting.
///
/// Designed for small regularized normal-equation matrices (19x19) in Ridge calibration.
List<double> solveLinearSystem(List<List<double>> matrixA, List<double> vectorB) {
  final n = vectorB.length;
  final a = List<List<double>>.generate(
    n,
    (i) => List<double>.from(matrixA[i]),
  );
  final b = List<double>.from(vectorB);

  for (var col = 0; col < n; col++) {
    var pivotRow = col;
    var maxAbs = a[col][col].abs();
    for (var row = col + 1; row < n; row++) {
      final v = a[row][col].abs();
      if (v > maxAbs) {
        maxAbs = v;
        pivotRow = row;
      }
    }

    if (maxAbs < 1e-12) {
      throw StateError('Singular matrix encountered during Ridge calibration.');
    }

    if (pivotRow != col) {
      final tmpRow = a[col];
      a[col] = a[pivotRow];
      a[pivotRow] = tmpRow;

      final tmpB = b[col];
      b[col] = b[pivotRow];
      b[pivotRow] = tmpB;
    }

    final pivot = a[col][col];
    for (var row = col + 1; row < n; row++) {
      final factor = a[row][col] / pivot;
      if (factor == 0.0) continue;
      for (var k = col; k < n; k++) {
        a[row][k] -= factor * a[col][k];
      }
      b[row] -= factor * b[col];
    }
  }

  final x = List<double>.filled(n, 0.0);
  for (var row = n - 1; row >= 0; row--) {
    var sum = b[row];
    for (var col = row + 1; col < n; col++) {
      sum -= a[row][col] * x[col];
    }
    x[row] = sum / a[row][row];
  }
  return x;
}

double computeMedian(List<double> values) {
  if (values.isEmpty) return 0.0;
  final sorted = List<double>.from(values)..sort();
  final mid = sorted.length ~/ 2;
  if (sorted.length.isOdd) {
    return sorted[mid];
  }
  return 0.5 * (sorted[mid - 1] + sorted[mid]);
}
