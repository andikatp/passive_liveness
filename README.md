# passive_liveness

[![pub package](https://img.shields.io/pub/v/passive_liveness.svg)](https://pub.dev/packages/passive_liveness)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![Platform](https://img.shields.io/badge/platform-flutter%20%7C%20android%20%7C%20ios-blue.svg)](https://pub.dev/packages/passive_liveness)
[![style: very good analysis](https://img.shields.io/badge/style-very_good_analysis-B22C89.svg)](https://pub.dev/packages/very_good_analysis)
[![XERJ Corpus Hub contributor](https://hub.xerj.org/contributors/andikatp/badge.svg)](https://hub.xerj.org/contributors/andikatp)

Estimate face liveness from a photo or a Flutter camera stream on **Android and iOS**. The package includes the model and runs inference on the device. You supply the image.

## Check a photo

```sh
flutter pub add passive_liveness
```

Rebuild the app after adding the native plugin. Android uses TensorFlow Lite through Google Play services. iOS uses TensorFlowLiteSwift.

```dart
import 'dart:typed_data';
import 'package:passive_liveness/passive_liveness.dart';

Future<LivenessResult> checkPhoto(Uint8List jpegOrPng) async {
  final detector = PassiveLivenessDetector();
  try {
    return await detector.detectLivenessFromImageBytes(jpegOrPng);
  } finally {
    await detector.dispose();
  }
}
```

Call `final result = await checkPhoto(await photo.readAsBytes());` with a photo from your picker or camera. Display `result.message` for a short English explanation. Use `result.status` for localized text.

**The first check loads the model automatically.** For repeated checks, keep one detector for the session and dispose it when finished. Each file or encoded photo is scored independently.

[Run the example from the repository](https://github.com/andikatp/passive_liveness/tree/main/example) to take a selfie or select a photo. Only the example depends on `image_picker`.

## Choose an input

| What you have | What to call |
| --- | --- |
| Encoded JPEG or PNG bytes | `detector.detectLivenessFromImageBytes(bytes)` |
| A `dart:io` file | `detector.detectLivenessFromImageFile(file)` |
| A single Flutter `CameraImage` | `detector.detectLivenessFromCameraImage(frame, rotation: degrees)` |
| A continuous camera stream | `processor.processCameraFrame(frame, rotation: degrees)` |
| Raw pixel planes | `detector.detectLivenessFromBuffer(buffer)` or `processor.processBufferFrame(buffer)` |

All checks are asynchronous. Use NV21 or YUV420 camera buffers on Android and BGRA8888 on iOS. For raw RGBA pixels use `LivenessImageBuffer` with `LivenessImageFormat.rgba8888`.

### Do I need a face detector?

No. Without a bounding box the package evaluates the full frame. Center a single face in even light. **The package does not check whether a face is present, count faces or verify identity.** A liveness estimate alone cannot establish that an image came from a live camera.

If you already detect faces, pass the rectangle in image pixels to focus the check. Here `faceRect` is a Flutter `Rect`.

```dart
final result = await detector.detectLivenessFromImageBytes(
  bytes,
  boundingBox: FaceBoundingBox.fromRect(faceRect),
);
```

For streams, use the frame's rotation in degrees (0, 90, 180 or 270). Set `isRotatedBoundingBox: true` for a box measured on the upright, rotated image or `false` for raw buffer coordinates. Avoid passing screen coordinates from a scaled or mirrored preview.

## Process a camera stream

Add `camera` to your app if you use Flutter's `CameraImage`. Your app owns camera permissions, preview and capture. Keep the same processor across callbacks.

```dart
import 'package:camera/camera.dart';
import 'package:passive_liveness/passive_liveness.dart';

final detector = PassiveLivenessDetector();
final processor = LivenessFrameProcessor(detector: detector);

Future<String?> onFrame(CameraImage frame, int rotation) async {
  final result = await processor.processCameraFrame(
    frame,
    rotation: rotation,
  );
  return result?.message;
}
```

- A `null` result means no new decision. The processor skips busy frames and limits checks to one start per 150 ms by default.
- With a `boundingBox`, it also skips the first frame and moving boxes until the face stabilizes. Positioning feedback requires a box and the proximity gate, which is enabled by default for streams.
- When a tracked face disappears, skip the check and call `processor.reset()`. Also reset when changing subjects or restarting the stream. This clears score history and discards any in-flight result.
- Stop the stream before calling `await detector.dispose()`. In a synchronous Flutter `State.dispose`, use `unawaited(detector.dispose())` from `dart:async`.

## Interpret the result

| Condition | Meaning | Suggested UI |
| --- | --- | --- |
| `result.needsRetry` | The frame needs adjustment | Show `result.message` and keep capturing |
| `result.isReal` | Classified as live | Continue your app's verification flow |
| `result.isSpoof` | Classified as `spoof`, `printSpoof` or `screenReplaySpoof` | Explain that liveness could not be confirmed |

`tooFar`, `tooClose` and `invalidAspectRatio` are positioning prompts. Treat errors such as unreadable files and native runtime failures separately from classification results.

`realScore` and `spoofScore` are model scores. Camera scores use exponential smoothing by default. `rawRealScore` is for the current frame alone. The final decision also uses texture, color, focus and moiré checks, so a high model score can still yield a spoof result.

## Configuration and troubleshooting

- **First frame latency** — call `await detector.initialize()` before starting the camera to load the model early. To use a custom model, pass `assetPath`, `filePath` or `modelBytes` to `initialize` before the first check.
- **Detector lifetime** — the native plugin holds one interpreter. Share a detector across checks and avoid overlapping sessions. To reuse a disposed detector, call `await detector.initialize()` again.
- **Android initialization fails** — check for working Google Play services on the device or emulator. The Android plugin uses the system TFLite runtime.
- **MissingPluginException** — stop the app and rebuild it on Android or iOS. Hot reload cannot register the native plugin.
- **Lighting** — use `result.meanLuminance` (0–255) to prompt for better lighting. Leave `lowLightThreshold` unset unless you deliberately want dark frames to **automatically pass** after the proximity gate. It changes the decision.
- **Threshold** — the default is a logit difference of 0. Values strictly between 0 and 1 use a probability cutoff in the detector. Other values use a logit difference. Heuristics can override the threshold.
- **Debugging** — set `LivenessLogger.enableLogging = true` to inspect crop, tensor and inference details during development. Logging is off by default.

See the [changelog](CHANGELOG.md) for behavior changes.

## Model Attribution & Credits

This package utilizes the **MiniFASNet v2 SE** passive face anti-spoofing model architecture, derived and converted from [facenox/face-antispoof-onnx](https://github.com/facenox/face-antispoof-onnx) (MiniFASNetV2 SE trained with Fourier Transform frequency spectrum loss).

---

## Author

**Andika Tri Prasetya**
- GitHub: [github.com/andikatp](https://github.com/andikatp)

---

## License

This project is licensed under the OSI-approved **MIT License** - see the [LICENSE](LICENSE) file for details.
