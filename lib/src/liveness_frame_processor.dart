import 'dart:async';
import 'dart:ui' as ui;

import 'package:passive_liveness/src/models/face_bounding_box.dart';
import 'package:passive_liveness/src/models/liveness_image_buffer.dart';
import 'package:passive_liveness/src/models/liveness_result.dart';
import 'package:passive_liveness/src/passive_liveness_detector.dart';
import 'package:passive_liveness/src/utils/liveness_logger.dart';

/// Throttles a camera stream and skips unstable face boxes.
///
/// A non-null result always belongs to the submitted frame. Call [reset]
/// when changing subjects, restarting the stream or losing the face.
class LivenessFrameProcessor {
  /// Creates a [LivenessFrameProcessor] with the given [detector]
  /// and [throttleInterval].
  LivenessFrameProcessor({
    required this.detector,
    this.throttleInterval = const Duration(milliseconds: 150),
  });

  /// The passive liveness detector engine instance.
  final PassiveLivenessDetector detector;

  /// Minimum time interval between consecutive frame processing calls.
  final Duration throttleInterval;

  bool _isProcessing = false;
  DateTime? _lastProcessedTime;

  /// Previous frame bounding box for motion stability check.
  ui.Rect? _lastFaceBox;

  /// Whether a frame is currently being processed.
  bool get isProcessing => _isProcessing;

  bool get _shouldSkip {
    final last = _lastProcessedTime;
    return _isProcessing ||
        (last != null && DateTime.now().difference(last) < throttleInterval);
  }

  /// Checks whether the face bounding box is stable relative to the previous
  /// frame.
  ///
  /// Returns `false` if motion deltas exceed 5% (0.05), indicating motion blur
  /// or camera AE/AF adjustment.
  bool _isFaceStable(ui.Rect currentBox, int frameWidth, int frameHeight) {
    if (_lastFaceBox == null) {
      _lastFaceBox = currentBox;
      return false; // Need a baseline frame
    }

    final currCx = currentBox.center.dx;
    final currCy = currentBox.center.dy;
    final lastCx = _lastFaceBox!.center.dx;
    final lastCy = _lastFaceBox!.center.dy;

    final dx = (currCx - lastCx).abs() / frameWidth;
    final dy = (currCy - lastCy).abs() / frameHeight;

    final lastWidth = _lastFaceBox!.width > 0 ? _lastFaceBox!.width : 1.0;
    final lastHeight = _lastFaceBox!.height > 0 ? _lastFaceBox!.height : 1.0;

    final dw = (currentBox.width - _lastFaceBox!.width).abs() / lastWidth;
    final dh = (currentBox.height - _lastFaceBox!.height).abs() / lastHeight;

    _lastFaceBox = currentBox;

    final isStable = !(dx > 0.05 || dy > 0.05 || dw > 0.05 || dh > 0.05);

    LivenessLogger.logMotionStability(
      isStable: isStable,
      dx: dx,
      dy: dy,
      dw: dw,
      dh: dh,
    );

    return isStable;
  }

  /// Processes a single camera frame directly from a Flutter `CameraImage`
  /// instance. See [processBufferFrame] for when a frame is skipped.
  Future<LivenessResult?> processCameraFrame(
    dynamic cameraImage, {
    FaceBoundingBox? boundingBox,
    int rotation = 0,
    bool? isRotatedBoundingBox,
    double threshold = 0.0,
    double expansionFactor = 1.5,
    bool enableProximityGate = true,
  }) async {
    if (_shouldSkip) return null;
    final buffer = LivenessImageBuffer.fromCameraImage(cameraImage);
    return await processBufferFrame(
      buffer,
      boundingBox: boundingBox,
      rotation: rotation,
      isRotatedBoundingBox: isRotatedBoundingBox,
      threshold: threshold,
      expansionFactor: expansionFactor,
      enableProximityGate: enableProximityGate,
    );
  }

  /// Processes a single frame from a raw camera [LivenessImageBuffer].
  ///
  /// Throttles frame evaluation frequency according to [throttleInterval]
  /// to prevent UI lag,
  /// and automatically bypasses inference during user motion blur.
  ///
  /// Returns `null` for busy, throttled or reset frames. With a [boundingBox],
  /// the first frame establishes a baseline and movement skips inference
  /// until the box stabilizes. These frames also return `null`.
  Future<LivenessResult?> processBufferFrame(
    LivenessImageBuffer buffer, {
    FaceBoundingBox? boundingBox,
    int rotation = 0,
    bool? isRotatedBoundingBox,
    double threshold = 0.0,
    double expansionFactor = 1.5,
    bool enableProximityGate = true,
  }) async {
    if (_shouldSkip) return null;

    _isProcessing = true;
    _lastProcessedTime = DateTime.now();

    try {
      if (boundingBox != null) {
        final rect = boundingBox.toRect();
        final isStable = _isFaceStable(rect, buffer.width, buffer.height);
        if (!isStable) {
          detector.resetEma();
          return null;
        }
      } else {
        _lastFaceBox = null;
      }

      final result = await detector.detectLivenessFromBuffer(
        buffer,
        boundingBox: boundingBox,
        rotation: rotation,
        isRotatedBoundingBox: isRotatedBoundingBox,
        threshold: threshold,
        expansionFactor: expansionFactor,
        enableProximityGate: enableProximityGate,
      );
      // A reset during inference invalidates this frame. Keep the busy
      // flag until finally so the next session can't overlap this call.
      return _lastProcessedTime == null ? null : result;
    } finally {
      _isProcessing = false;
    }
  }

  /// Reset internal frame processor state and clear detector EMA tracker.
  void reset() {
    _lastProcessedTime = null;
    _lastFaceBox = null;
    detector.resetEma();
  }
}
