import 'dart:io';
import 'dart:math' as math;
import 'dart:ui' as ui;

import 'package:flutter/foundation.dart' show FlutterError;
import 'package:flutter/services.dart';
import 'package:passive_liveness/src/models/face_bounding_box.dart';
import 'package:passive_liveness/src/models/liveness_image_buffer.dart';
import 'package:passive_liveness/src/models/liveness_result.dart';
import 'package:passive_liveness/src/native_liveness_engine.dart';
import 'package:passive_liveness/src/utils/color_space_analyzer.dart';
import 'package:passive_liveness/src/utils/face_proximity_gate.dart';
import 'package:passive_liveness/src/utils/fft_moire_analyzer.dart';
import 'package:passive_liveness/src/utils/high_res_screen_analyzer.dart';
import 'package:passive_liveness/src/utils/image_preprocessor.dart';
import 'package:passive_liveness/src/utils/lbp_hog_analyzer.dart';
import 'package:passive_liveness/src/utils/liveness_logger.dart';

/// Core passive liveness detector engine using native TFLite inference.
///
/// The first detection loads the bundled model. To warm it up or choose a
/// custom model, await [initialize] before sending any images. Reuse the
/// detector for the session and call [dispose] when finished.
///
/// All image preprocessing and heuristic analysis runs in Dart.
/// Only the neural network inference is delegated to native code.
class PassiveLivenessDetector {
  /// Creates a new [PassiveLivenessDetector] instance.
  PassiveLivenessDetector();

  /// Default asset path for the TFLite model package asset.
  static const String defaultAssetPath =
      'packages/passive_liveness/assets/best_model.tflite';

  /// Fallback asset path when loaded directly within host application.
  static const String fallbackAssetPath = 'assets/best_model.tflite';

  /// Default Exponential Moving Average (EMA) alpha for score smoothing.
  static const double defaultEmaAlpha = 0.3;

  /// Optional luminance threshold (0..255) for low-light auto-acceptance.
  /// Leave this disabled to avoid accepting frames based on brightness.
  static const double defaultLowLightThreshold = 70;

  final NativeLivenessEngine _engine = NativeLivenessEngine();

  Future<void>? _initializing;
  Future<void>? _closing;
  bool _allowAutoInitialize = true;

  /// Input tensor shape of the loaded model
  /// (e.g. [1, 128, 128, 3] or [1, 3, 128, 128]).
  List<int>? get modelInputShape => _engine.modelInputShape;

  /// Whether the model natively expects NCHW format (`[1, 3, H, W]`).
  bool get isNativeNchw => _engine.isNativeNchw;

  /// Target spatial resolution expected by model (e.g. 128 or 80).
  int get modelTargetSize => _engine.modelTargetSize;

  /// The current Exponential Moving Average (EMA) of the real score.
  double? _emaRealScore;
  int _emaGeneration = 0;

  /// Returns the current EMA real score.
  double? get emaRealScore => _emaRealScore;

  /// Resets the EMA real score tracker.
  void resetEma() {
    _emaRealScore = null;
    _emaGeneration++;
  }

  /// Whether the detector is initialized and ready for inference.
  bool get isInitialized => _closing == null && _engine.isModelLoaded;

  /// Initialize the native TFLite model for passive liveness detection.
  ///
  /// Optional for the bundled model. Concurrent calls share the first load.
  /// To change models, await [dispose] and then call [initialize] again.
  Future<void> initialize({
    String? assetPath,
    String? filePath,
    Uint8List? modelBytes,
    ModelClassOrder classOrder = ModelClassOrder.realFirst,
  }) {
    if (_closing != null) {
      return Future.error(StateError('Await dispose() before initializing.'));
    }
    if (isInitialized) return Future.value();
    return _initializing ??= _loadModel(
      assetPath: assetPath,
      filePath: filePath,
      modelBytes: modelBytes,
      classOrder: classOrder,
    ).whenComplete(() => _initializing = null);
  }

  Future<void> _loadModel({
    required String? assetPath,
    required String? filePath,
    required Uint8List? modelBytes,
    required ModelClassOrder classOrder,
  }) async {
    // Never silently switch to the bundled model after a custom load fails.
    _allowAutoInitialize = assetPath == null &&
        filePath == null &&
        modelBytes == null &&
        classOrder == ModelClassOrder.realFirst;

    Uint8List bytes;

    if (modelBytes != null) {
      bytes = modelBytes;
    } else if (filePath != null) {
      bytes = await File(filePath).readAsBytes();
    } else {
      ByteData data;
      try {
        data = await rootBundle.load(assetPath ?? defaultAssetPath);
        // rootBundle reports missing assets as FlutterError.
        // ignore: avoid_catching_errors
      } on FlutterError {
        if (assetPath != null) rethrow;
        data = await rootBundle.load(fallbackAssetPath);
      }
      bytes = Uint8List.sublistView(data);
    }

    await _engine.loadModel(bytes, classOrder: classOrder);

    LivenessLogger.logModelInit(
      inputShape: _engine.modelInputShape,
      tensorType: 'float32',
      isNativeNchw: _engine.isNativeNchw,
      targetSize: _engine.modelTargetSize,
    );
  }

  Future<void> _ensureInitialized() async {
    if (_initializing != null) {
      await _initializing;
    } else if (_allowAutoInitialize) {
      await initialize();
    }
    if (!isInitialized) {
      throw StateError(
        'Detector unavailable. Call initialize() after disposal or a '
        'failed custom model load.',
      );
    }
  }

  /// Evaluates liveness directly from a Flutter `CameraImage` instance.
  ///
  /// Converts [cameraImage] to [LivenessImageBuffer] and invokes
  /// [detectLivenessFromBuffer].
  Future<LivenessResult> detectLivenessFromCameraImage(
    dynamic cameraImage, {
    FaceBoundingBox? boundingBox,
    int rotation = 0,
    bool? isRotatedBoundingBox,
    double threshold = 0.0,
    double expansionFactor = ImagePreprocessor.defaultExpansionFactor,
    double emaAlpha = defaultEmaAlpha,
    bool enableProximityGate = true,
    bool enableTextureAnalysis = true,
    bool enableColorSpaceAnalysis = true,
    bool enableHighResScreenAnalysis = true,
    bool enableMoireAnalysis = true,
    double? lowLightThreshold,
    bool? isBgr,
    NormalizationScheme normalizationScheme = NormalizationScheme.zeroToOne,
    bool? enableContrastStretch,
  }) {
    final buffer = LivenessImageBuffer.fromCameraImage(cameraImage);
    return detectLivenessFromBuffer(
      buffer,
      boundingBox: boundingBox,
      rotation: rotation,
      isRotatedBoundingBox: isRotatedBoundingBox,
      threshold: threshold,
      expansionFactor: expansionFactor,
      emaAlpha: emaAlpha,
      enableProximityGate: enableProximityGate,
      enableTextureAnalysis: enableTextureAnalysis,
      enableColorSpaceAnalysis: enableColorSpaceAnalysis,
      enableHighResScreenAnalysis: enableHighResScreenAnalysis,
      enableMoireAnalysis: enableMoireAnalysis,
      lowLightThreshold: lowLightThreshold,
      isBgr: isBgr,
      normalizationScheme: normalizationScheme,
      enableContrastStretch: enableContrastStretch,
    );
  }

  /// Runs passive face liveness and anti-spoofing detection directly on a
  /// raw camera image buffer ([LivenessImageBuffer]).
  ///
  /// Returns a [LivenessResult] containing `isReal`, classification `status`,
  /// real/spoof confidence scores, and detailed physical heuristic metrics.
  ///
  /// Pass [boundingBox] for a face crop and positioning feedback. Without
  /// one, the entire image is used and face presence is not checked.
  ///
  /// ```dart
  /// final result = await detector.detectLivenessFromBuffer(
  ///   buffer,
  ///   boundingBox: faceBbox, // Optional (crops face if provided)
  ///   rotation: sensorRotation, // Sensor rotation in degrees (0, 90, 180, 270)
  /// );
  ///
  /// print(result.message);
  /// ```
  ///
  /// ### Parameters:
  /// - [buffer]: The raw camera frame image plane buffer (`NV21`, `YUV420`,
  ///   or `BGRA8888`).
  /// - [boundingBox]: Optional facial bounding box from a face detector.
  /// - [rotation]: Sensor rotation angle in degrees (`0`, `90`, `180`, `270`).
  /// - [isRotatedBoundingBox]: Whether bounding box coordinates are in rotated
  ///   frame space.
  /// - [expansionFactor]: Square crop margin around bounding box
  ///   (default `1.5x`).
  /// - [emaAlpha]: Stream smoothing factor (default `0.3`). Pass `null` for
  ///   an independent image that neither reads nor updates stream history.
  /// - [enableProximityGate]: Enable face area coverage validation.
  /// - [enableTextureAnalysis]: Enable LBP halftone & HOG grid analysis.
  /// - [enableColorSpaceAnalysis]: Enable YCbCr chrominance variance analysis.
  /// - [enableHighResScreenAnalysis]: Enable 2D Laplacian focus depth analysis.
  Future<LivenessResult> detectLivenessFromBuffer(
    LivenessImageBuffer buffer, {
    FaceBoundingBox? boundingBox,
    int rotation = 0,
    bool? isRotatedBoundingBox,
    double threshold = 0.0,
    double expansionFactor = ImagePreprocessor.defaultExpansionFactor,
    double? emaAlpha = defaultEmaAlpha,
    bool enableProximityGate = true,
    bool enableTextureAnalysis = true,
    bool enableColorSpaceAnalysis = true,
    bool enableHighResScreenAnalysis = true,
    bool enableMoireAnalysis = true,
    double? lowLightThreshold,
    bool? isBgr,
    NormalizationScheme normalizationScheme = NormalizationScheme.zeroToOne,
    bool? enableContrastStretch,
  }) async {
    const proximityGate = FaceProximityGate();
    const textureAnalyzer = LbpHogAnalyzer();
    const colorSpaceAnalyzer = ColorSpaceAnalyzer();
    const highResScreenAnalyzer = HighResScreenAnalyzer();
    const moireAnalyzer = FftMoireAnalyzer();
    final generation = _emaGeneration;
    if (!isInitialized) await _ensureInitialized();

    final stopwatch = Stopwatch()..start();
    final rawBoundingBox = boundingBox == null
        ? null
        : ImagePreprocessor.resolveCropBox(
            buffer,
            boundingBox: boundingBox,
            rotation: rotation,
            isRotatedBoundingBox: isRotatedBoundingBox,
          );

    // Measure mean luminance (brightness) of the face crop
    final faceCrop = ImagePreprocessor.extractHighResCrop(
      buffer,
      boundingBox: rawBoundingBox,
      rotation: rotation,
      isRotatedBoundingBox: false,
    );
    var sumLuma = 0;
    for (var i = 0; i < faceCrop.length; i++) {
      sumLuma += faceCrop[i];
    }
    final meanLuminance =
        faceCrop.isNotEmpty ? sumLuma / faceCrop.length : null;
    final effectiveLowLightThreshold = lowLightThreshold != null
        ? (lowLightThreshold <= 1.0
            ? lowLightThreshold * 255.0
            : lowLightThreshold)
        : null;
    final isLowLight = effectiveLowLightThreshold != null &&
        meanLuminance != null &&
        meanLuminance < effectiveLowLightThreshold;

    // 1. Proximity & Aspect Ratio Gate Check
    double? faceAreaRatio;
    if (enableProximityGate && rawBoundingBox != null) {
      final gateResult = proximityGate.evaluate(
        boundingBox: rawBoundingBox,
        frameWidth: buffer.width,
        frameHeight: buffer.height,
        rotation: rotation,
      );
      faceAreaRatio = gateResult.faceAreaRatio;

      if (!gateResult.isValid) {
        stopwatch.stop();
        return LivenessResult.pending(
          threshold: threshold,
          status: gateResult.status,
          meanLuminance: meanLuminance,
          isLowLight: isLowLight,
        );
      }
    }

    // 2. Micro-Texture LBP / HOG Post-Processing
    double? lbpRatio;
    double? hogDominance;
    var isPrintSpoof = false;
    var isScreenGridSpoof = false;

    if (enableTextureAnalysis) {
      final textureResult = textureAnalyzer.analyzeGrayscaleCrop(
        faceCrop,
        256,
        256,
      );
      lbpRatio = textureResult.lbpNonUniformRatio;
      hogDominance = textureResult.hogPeakDominance;
      isPrintSpoof = textureResult.isPrintSpoof;
      isScreenGridSpoof = textureResult.isScreenGridSpoof;
    }

    // 3. YCbCr Chrominance Variance & HSV Saturation Analysis
    double? chrominanceVar;
    double? saturationVar;
    var isScreenReplaySpoof = false;
    var isEmissiveSaturationSpoof = false;

    if (enableColorSpaceAnalysis) {
      final colorResult = colorSpaceAnalyzer.analyzeBuffer(
        buffer,
        boundingBox: rawBoundingBox,
      );
      chrominanceVar = colorResult.chrominanceVariance;
      isScreenReplaySpoof = colorResult.isScreenReplaySpoof;
      saturationVar = colorResult.saturationVariance;
      isEmissiveSaturationSpoof = colorResult.isEmissiveSaturationSpoof;
    }

    // Flat paper print photo attack detection (low chrominance variance +
    // LBP degradation + HOG halftone grid):
    if (lbpRatio != null &&
        lbpRatio < 0.250 &&
        chrominanceVar != null &&
        chrominanceVar >= 50.0 &&
        chrominanceVar < 80.0 &&
        hogDominance != null &&
        hogDominance >= 0.160) {
      isPrintSpoof = true;
    }

    // 4. 2D Laplacian Frequency & Focus Depth Analysis for High-Res Screens
    var isHighResScreenSpoof = false;
    var is2DFlatSpoof = false;
    double? laplacianVar;
    double? specularRatio;
    double? laplacianDelta;

    if (enableHighResScreenAnalysis) {
      final highResResult = highResScreenAnalyzer.analyzeGrayscaleCrop(
        faceCrop,
        256,
        256,
      );
      isHighResScreenSpoof = highResResult.isHighResScreenSpoof;
      laplacianVar = highResResult.laplacianVariance;
      specularRatio = highResResult.specularHighlightRatio;
      is2DFlatSpoof = highResResult.is2DFlatSpoof;
      laplacianDelta = (highResResult.faceLaplacianVariance +
                  highResResult.backgroundLaplacianVariance) >
              0.0
          ? (highResResult.faceLaplacianVariance -
                      highResResult.backgroundLaplacianVariance)
                  .abs() /
              ((highResResult.faceLaplacianVariance +
                      highResResult.backgroundLaplacianVariance) /
                  2.0)
          : 0.0;
    }

    // 5. FFT Moiré Pattern Frequency Analysis
    double? moireHighFreqRatio;
    var isMoireSpoof = false;

    if (enableMoireAnalysis) {
      final moireResult = moireAnalyzer.analyzeGrayscaleCrop(
        faceCrop,
        256,
        256,
      );
      moireHighFreqRatio = moireResult.highFrequencyRatio;
      isMoireSpoof = moireResult.isMoireSpoof;
    }

    // Emissive screen replay detection (MacBook / OLED / LCD digital display
    // re-photography):
    // Digital displays emit sub-pixel high-frequency energy combined with
    // chrominance dispersion.
    final isEmissiveScreenSpoof = chrominanceVar != null &&
        chrominanceVar >= 80.0 &&
        ((laplacianVar != null && laplacianVar >= 2500.0) ||
            (specularRatio != null &&
                specularRatio >= 0.0050 &&
                laplacianVar != null &&
                laplacianVar >= 2000.0));

    final effectiveUseNchw = isNativeNchw;
    final effectiveTargetSize = modelTargetSize;

    final effectiveExpansion =
        (effectiveTargetSize == 80) ? 2.7 : expansionFactor;
    final effectiveIsBgr = isBgr ?? (effectiveTargetSize == 80);
    final effectiveContrastStretch = enableContrastStretch ?? false;

    final tensorData = ImagePreprocessor.preprocessBufferToTensor(
      buffer,
      boundingBox: rawBoundingBox,
      rotation: rotation,
      isRotatedBoundingBox: false,
      expansionFactor: effectiveExpansion,
      targetSize: effectiveTargetSize,
      useNchw: effectiveUseNchw,
      isBgr: effectiveIsBgr,
      normalizationScheme: normalizationScheme,
      enableContrastStretch: effectiveContrastStretch,
    );

    LivenessLogger.logTensorStats(tensorData, inputShape: modelInputShape);

    final logits = await _engine.runInference(tensorData);
    stopwatch.stop();

    const realIdx = 0;
    const spoofIdx = 1;

    final realLogit = logits[realIdx];
    final spoofLogit = logits[spoofIdx];

    final rawResult = LivenessResult.fromLogits(
      realLogit: realLogit,
      spoofLogit: spoofLogit,
      threshold: threshold,
      inferenceTime: stopwatch.elapsed,
      lbpUniformityScore: lbpRatio,
      hogGridDominance: hogDominance,
      faceAreaRatio: faceAreaRatio,
      chrominanceVariance: chrominanceVar,
      laplacianDelta: laplacianDelta,
      saturationVariance: saturationVar,
      moireHighFreqRatio: moireHighFreqRatio,
      meanLuminance: meanLuminance,
      isLowLight: isLowLight,
    );

    final currentRealProb = rawResult.realScore;
    var score = currentRealProb;
    if (emaAlpha != null && generation == _emaGeneration) {
      final previous = _emaRealScore;
      if (previous != null) {
        score = currentRealProb * emaAlpha + previous * (1.0 - emaAlpha);
      }
      _emaRealScore = score;
    }

    final safeEma = score.clamp(1e-7, 1.0 - 1e-7);
    final spoofScoreEma = 1.0 - safeEma;
    final smoothedDiff = math.log(safeEma / (1.0 - safeEma));

    final isThresholdPassed = (threshold > 0.0 && threshold < 1.0)
        ? (safeEma >= threshold)
        : (smoothedDiff >= threshold);

    var calculatedStatus =
        isThresholdPassed ? LivenessStatus.real : LivenessStatus.spoof;

    // Define spoof signal conditions
    final isScreenSubPixelGrid = hogDominance != null &&
        hogDominance >= 0.380 &&
        lbpRatio != null &&
        lbpRatio < 0.280 &&
        chrominanceVar != null &&
        chrominanceVar >= 200.0;

    final isEmissiveDisplayLighting =
        chrominanceVar != null && chrominanceVar >= 220.0;

    final isAnySpoofSignal = isPrintSpoof ||
        (isEmissiveDisplayLighting &&
            (isScreenGridSpoof ||
                isScreenReplaySpoof ||
                isHighResScreenSpoof ||
                isEmissiveScreenSpoof ||
                is2DFlatSpoof ||
                isEmissiveSaturationSpoof ||
                isMoireSpoof ||
                isScreenSubPixelGrid));

    // Low-Light Auto-Acceptance Safeguard:
    // When lowLightThreshold is provided and face luminance is below it,
    // auto-accept as real.
    if (isLowLight) {
      calculatedStatus = LivenessStatus.real;
    }

    // Genuine 3D Depth Rescue (Low-Light / Dark Skin / Textured Face)
    // Dark face pixels or highly textured faces can suppress neural logits.
    // If the image exhibits large 3D focal depth and zero physical spoof
    // signals, rescue the decision to real.
    if (calculatedStatus == LivenessStatus.spoof && !isLowLight) {
      final hasStrong3DDepth = laplacianDelta != null && laplacianDelta >= 0.30;
      if (hasStrong3DDepth && !isAnySpoofSignal && !isMoireSpoof) {
        calculatedStatus = LivenessStatus.real;
      }
    }

    // Multi-Factor Decision Fusion Engine:
    // Calibrated physical spoof indicators override neural real score only
    // when unequivocal attack signals exist.
    if (calculatedStatus == LivenessStatus.real && !isLowLight) {
      // Neural certainty safeguard:
      // When the neural model has strong real certainty
      // (logitDiff >= 4.0 & laplacianDelta >= 0.20),
      // physical heuristic overrides are bypassed to protect real users.
      // Otherwise, on moderate neural scores (logitDiff < 4.0) or flat
      // 2D focal planes, calibrated physical spoof signals directly
      // override the decision.
      // Only unequivocal physical attack signals (Moiré FFT interference
      // fringes) can override strong neural real scores.
      final isExtremeAttackSignal = isMoireSpoof;

      final isConfidentNeuralReal = rawResult.logitDiff >= 4.0 &&
          (laplacianDelta != null && laplacianDelta >= 0.20) &&
          !isExtremeAttackSignal;

      if (isAnySpoofSignal && !isConfidentNeuralReal) {
        if (isPrintSpoof &&
            !isHighResScreenSpoof &&
            !isEmissiveScreenSpoof &&
            !isScreenGridSpoof &&
            !isScreenReplaySpoof &&
            !isScreenSubPixelGrid) {
          calculatedStatus = LivenessStatus.printSpoof;
        } else {
          calculatedStatus = LivenessStatus.screenReplaySpoof;
        }
      }
    }

    final result = LivenessResult(
      isReal: calculatedStatus == LivenessStatus.real,
      status: calculatedStatus,
      realScore: safeEma,
      spoofScore: spoofScoreEma,
      realLogit: rawResult.realLogit,
      spoofLogit: rawResult.spoofLogit,
      logitDiff: smoothedDiff,
      confidence: smoothedDiff.abs(),
      threshold: threshold,
      inferenceTime: stopwatch.elapsed,
      rawRealScore: rawResult.realScore,
      rawSpoofScore: rawResult.rawSpoofScore,
      rawLogitDiff: rawResult.rawLogitDiff,
      rawIsReal: rawResult.rawIsReal,
      lbpUniformityScore: lbpRatio,
      hogGridDominance: hogDominance,
      faceAreaRatio: faceAreaRatio,
      chrominanceVariance: chrominanceVar,
      laplacianDelta: laplacianDelta,
      saturationVariance: saturationVar,
      moireHighFreqRatio: moireHighFreqRatio,
      meanLuminance: meanLuminance,
      isLowLight: isLowLight,
    );

    LivenessLogger.logInferenceResult(
      realLogit: realLogit,
      spoofLogit: spoofLogit,
      logitDiff: smoothedDiff,
      currentRealProb: currentRealProb,
      emaRealScore: safeEma,
      isReal: result.isReal,
      status: result.status,
      threshold: threshold,
      inferenceTime: stopwatch.elapsed,
      meanLuminance: meanLuminance,
      isLowLight: isLowLight,
    );

    return result;
  }

  /// Evaluates one encoded image (e.g. JPEG or PNG) independently of previous
  /// images, without changing the camera stream's smoothing history.
  /// For raw pixel planes use [detectLivenessFromBuffer].
  ///
  /// ### Parameters:
  /// - [imageBytes]: The encoded image file bytes (`Uint8List`).
  /// - [boundingBox]: Optional facial bounding box. If `null`, evaluates frame.
  /// - [threshold]: Logit decision threshold (default `0.0`).
  /// - [expansionFactor]: Square crop margin around face box (default `1.5x`).
  /// - [lowLightThreshold]: When specified, frames with mean luminance below
  ///   this threshold are auto-accepted as live.
  Future<LivenessResult> detectLivenessFromImageBytes(
    Uint8List imageBytes, {
    FaceBoundingBox? boundingBox,
    double threshold = 0.0,
    double expansionFactor = ImagePreprocessor.defaultExpansionFactor,
    double? lowLightThreshold,
    bool? isBgr,
    NormalizationScheme normalizationScheme = NormalizationScheme.zeroToOne,
    bool? enableContrastStretch,
  }) async {
    return await detectLivenessFromBuffer(
      await _decodePhoto(imageBytes),
      boundingBox: boundingBox,
      threshold: threshold,
      expansionFactor: expansionFactor,
      emaAlpha: null,
      enableProximityGate: false,
      lowLightThreshold: lowLightThreshold,
      isBgr: isBgr,
      normalizationScheme: normalizationScheme,
      enableContrastStretch: enableContrastStretch,
    );
  }

  Future<LivenessImageBuffer> _decodePhoto(Uint8List bytes) async {
    ui.Codec? codec;
    ui.Image? image;
    try {
      codec = await ui.instantiateImageCodec(bytes);
      image = (await codec.getNextFrame()).image;
      final data = await image.toByteData();
      if (data == null) {
        throw const FormatException('Could not read the image pixels.');
      }
      return LivenessImageBuffer(
        width: image.width,
        height: image.height,
        format: LivenessImageFormat.rgba8888,
        planes: [
          LivenessImagePlane(
            bytes: Uint8List.sublistView(data),
            bytesPerRow: image.width * 4,
            bytesPerPixel: 4,
          ),
        ],
      );
    } finally {
      image?.dispose();
      codec?.dispose();
    }
  }

  /// Runs passive face liveness and anti-spoofing detection directly on a
  /// static image [File].
  ///
  /// Evaluates static photo files using the full anti-spoofing heuristic suite.
  ///
  /// ### Parameters:
  /// - [file]: The static image file to analyze.
  /// - [boundingBox]: Optional facial bounding box. If `null`, evaluates frame.
  /// - [threshold]: Logit decision threshold (default `0.0`).
  /// - [expansionFactor]: Square crop margin around face box (default `1.5x`).
  /// - [lowLightThreshold]: When specified, frames with mean luminance below
  ///   this threshold are auto-accepted as live.
  Future<LivenessResult> detectLivenessFromImageFile(
    File file, {
    FaceBoundingBox? boundingBox,
    double threshold = 0.0,
    double expansionFactor = ImagePreprocessor.defaultExpansionFactor,
    double? lowLightThreshold,
    bool? isBgr,
    NormalizationScheme normalizationScheme = NormalizationScheme.zeroToOne,
    bool? enableContrastStretch,
  }) async {
    final bytes = await file.readAsBytes();
    return await detectLivenessFromImageBytes(
      bytes,
      boundingBox: boundingBox,
      threshold: threshold,
      expansionFactor: expansionFactor,
      lowLightThreshold: lowLightThreshold,
      isBgr: isBgr,
      normalizationScheme: normalizationScheme,
      enableContrastStretch: enableContrastStretch,
    );
  }

  /// Close the native interpreter and clear smoothing history.
  /// To reuse this detector after disposal, explicitly call [initialize].
  Future<void> dispose() => _closing ??= _close().whenComplete(() {
        _closing = null;
      });

  Future<void> _close() async {
    _allowAutoInitialize = false;
    resetEma();
    try {
      await _initializing;
    } on Object {
      // The caller of initialize already receives the load error.
    }
    await _engine.close();
  }
}
