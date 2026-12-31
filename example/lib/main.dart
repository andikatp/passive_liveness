import 'dart:async';
import 'dart:typed_data';

import 'package:flutter/material.dart';
import 'package:flutter/services.dart' show PlatformException;
import 'package:image_picker/image_picker.dart';
import 'package:passive_liveness/passive_liveness.dart';

void main() {
  runApp(
    MaterialApp(
      debugShowCheckedModeBanner: false,
      title: 'Passive Liveness',
      theme: ThemeData(
        useMaterial3: true,
        colorScheme: ColorScheme.fromSeed(seedColor: const Color(0xFF006C60)),
        scaffoldBackgroundColor: const Color(0xFFF7FAF9),
      ),
      home: const PhotoCheckPage(),
    ),
  );
}

class PhotoCheckPage extends StatefulWidget {
  const PhotoCheckPage({super.key});

  @override
  State<PhotoCheckPage> createState() => _PhotoCheckPageState();
}

class _PhotoCheckPageState extends State<PhotoCheckPage> {
  final _detector = PassiveLivenessDetector();
  final _picker = ImagePicker();
  Uint8List? _photo;
  LivenessResult? _result;
  String? _error;
  bool _picking = false;
  bool _analyzing = false;

  Future<void> _pick(ImageSource source) async {
    setState(() => _picking = true);
    try {
      final file = await _picker.pickImage(
        source: source,
        preferredCameraDevice: CameraDevice.front,
        maxWidth: 1024,
        maxHeight: 1024,
        requestFullMetadata: false,
      );
      if (file == null || !mounted) return;
      final bytes = await file.readAsBytes();
      if (!mounted) return;
      setState(() {
        _photo = bytes;
        _result = null;
        _error = null;
        _analyzing = true;
      });

      // The model loads on first use. Reuse the detector for later photos.
      final result = await _detector.detectLivenessFromImageBytes(bytes);
      if (mounted) setState(() => _result = result);
    } on PlatformException catch (error) {
      if (!mounted) return;
      setState(() {
        _error = switch (error.code) {
          'camera_access_denied' ||
          'photo_access_denied' =>
            'Allow access in Settings or try the other photo source.',
          'no_available_camera' => 'No camera available. Choose a photo below.',
          'PLAY_SERVICES_FAILED' =>
            'Check Google Play services and your connection, then try again.',
          _ => error.message ?? 'Could not check this photo. Try another one.',
        };
      });
    } on Object catch (error) {
      debugPrint('Photo check failed: $error');
      if (mounted) {
        setState(() => _error = 'Could not check this photo. Try another one.');
      }
    } finally {
      if (mounted) {
        setState(() {
          _picking = false;
          _analyzing = false;
        });
      }
    }
  }

  @override
  void dispose() {
    unawaited(_detector.dispose());
    super.dispose();
  }

  @override
  Widget build(BuildContext context) {
    final theme = Theme.of(context);
    final colors = theme.colorScheme;
    final result = _result;
    return Scaffold(
      body: SafeArea(
        child: Center(
          child: SingleChildScrollView(
            padding: const EdgeInsets.all(24),
            child: ConstrainedBox(
              constraints: const BoxConstraints(maxWidth: 420),
              child: Column(
                crossAxisAlignment: CrossAxisAlignment.stretch,
                children: [
                  Row(
                    children: [
                      Icon(Icons.center_focus_strong, color: colors.primary),
                      const SizedBox(width: 8),
                      Expanded(
                        child: Text(
                          'Passive Liveness',
                          style: theme.textTheme.titleMedium,
                        ),
                      ),
                    ],
                  ),
                  const SizedBox(height: 28),
                  Text(
                    'Check a selfie',
                    style: theme.textTheme.headlineLarge?.copyWith(
                      fontWeight: FontWeight.bold,
                    ),
                  ),
                  const SizedBox(height: 8),
                  const Text(
                    'Center one face in even light. The detector analyzes '
                    'the whole photo on this device.',
                  ),
                  const SizedBox(height: 20),
                  ClipRRect(
                    borderRadius: BorderRadius.circular(24),
                    child: ColoredBox(
                      color: const Color(0xFFE1EFEC),
                      child: AspectRatio(
                        aspectRatio: 1.25,
                        child: _photo == null
                            ? Icon(
                                Icons.face_rounded,
                                size: 96,
                                color: colors.primary,
                              )
                            : Image.memory(
                                _photo!,
                                fit: BoxFit.contain,
                                semanticLabel: 'Selected photo',
                                errorBuilder: (_, __, ___) =>
                                    const Icon(Icons.broken_image_outlined),
                              ),
                      ),
                    ),
                  ),
                  const SizedBox(height: 16),
                  Semantics(
                    liveRegion: true,
                    child: Row(
                      children: [
                        if (_analyzing)
                          const SizedBox.square(
                            dimension: 20,
                            child: CircularProgressIndicator(strokeWidth: 2),
                          )
                        else
                          Icon(
                            _error != null
                                ? Icons.error_outline
                                : result == null
                                    ? Icons.info_outline
                                    : result.isReal
                                        ? Icons.check_circle_outline
                                        : Icons.warning_amber_rounded,
                            color:
                                _error != null ? colors.error : colors.primary,
                          ),
                        const SizedBox(width: 10),
                        Expanded(
                          child: Text(
                            _analyzing
                                ? 'Checking photo…'
                                : _error ??
                                    result?.message ??
                                    'Take or choose a photo to begin.',
                            style: theme.textTheme.titleSmall,
                          ),
                        ),
                      ],
                    ),
                  ),
                  if (result != null && _error == null)
                    Padding(
                      padding: const EdgeInsets.only(left: 34, top: 4),
                      child: Text(
                        'Model score ${result.realScore.toStringAsFixed(2)}'
                        '   ·   ${result.inferenceTime.inMilliseconds} ms',
                        style: theme.textTheme.bodySmall,
                      ),
                    ),
                  const SizedBox(height: 24),
                  FilledButton.icon(
                    onPressed:
                        _picking ? null : () => _pick(ImageSource.camera),
                    icon: const Icon(Icons.photo_camera_outlined),
                    label: Text(
                      _photo == null ? 'Take a selfie' : 'Retake selfie',
                    ),
                    style: FilledButton.styleFrom(
                      minimumSize: const Size.fromHeight(52),
                    ),
                  ),
                  const SizedBox(height: 10),
                  OutlinedButton.icon(
                    onPressed:
                        _picking ? null : () => _pick(ImageSource.gallery),
                    icon: const Icon(Icons.photo_library_outlined),
                    label: const Text('Choose a photo'),
                    style: OutlinedButton.styleFrom(
                      minimumSize: const Size.fromHeight(52),
                    ),
                  ),
                  const SizedBox(height: 18),
                  Text(
                    'This demo estimates liveness. It cannot confirm identity '
                    'or whether a face is present.',
                    textAlign: TextAlign.center,
                    style: theme.textTheme.bodySmall,
                  ),
                ],
              ),
            ),
          ),
        ),
      ),
    );
  }
}
