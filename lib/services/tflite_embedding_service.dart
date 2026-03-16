import 'dart:io';
import 'dart:typed_data';
import 'package:flutter/services.dart';
import 'package:tflite_flutter/tflite_flutter.dart';
import 'package:image/image.dart' as img;
import 'dart:math' show sqrt;

class TFLiteEmbeddingService {
  Interpreter? _interpreter;
  bool _isInitialized = false;

  // Model input/output shapes
  static const int inputSize = 224;
  static const int embeddingDim = 512;

  // ImageNet normalization (same as your preprocessing)
  static const List<double> mean = [0.485, 0.456, 0.406];
  static const List<double> std = [0.229, 0.224, 0.225];

  /// Initialize the TFLite model
  /// Use 'model_float16.tflite' for smaller size or 'model_float32.tflite' for accuracy
  Future<bool> initialize({String modelName = 'model_float16.tflite'}) async {
    try {
      print('Loading TFLite model: $modelName');

      // Method 1: Try loading via asset path
      try {
        final interpreterOptions = InterpreterOptions();  // No delegate needed now!

        _interpreter = await Interpreter.fromAsset(
          'assets/$modelName',
          options: interpreterOptions,
        );

        print('Model loaded from assets/$modelName');
      } catch (e) {
        print('Failed with assets/ prefix: $e');

        // Method 2: Load model bytes manually
        print('Trying manual asset loading...');

        final data = await rootBundle.load('assets/$modelName');
        final bytes = data.buffer.asUint8List();

        final tempDir = Directory.systemTemp;
        final tempFile = File('${tempDir.path}/$modelName');
        await tempFile.writeAsBytes(bytes);

        final interpreterOptions = InterpreterOptions();  // No delegate!

        _interpreter = await Interpreter.fromFile(
          tempFile,
          options: interpreterOptions,
        );

        print('Model loaded from temp file');
      }

      // Get input/output tensor info
      final inputShape = _interpreter!.getInputTensor(0).shape;
      final outputShape = _interpreter!.getOutputTensor(0).shape;

      print('Model loaded successfully!');
      print('  Input shape: $inputShape');
      print('  Output shape: $outputShape');

      _isInitialized = true;
      return true;

    } catch (e) {
      print('Error loading TFLite model: $e');
      _isInitialized = false;
      return false;
    }
  }

  /// Get embedding from image file
  Future<List<double>?> getImageEmbedding(File imageFile) async {
    if (!_isInitialized) {
      print('Model not initialized');
      return null;
    }

    try {
      final startTime = DateTime.now();

      final bytes = await imageFile.readAsBytes();
      img.Image? image = img.decodeImage(bytes);

      if (image == null) {
        print('Failed to decode image');
        return null;
      }

      final resized = img.copyResize(
        image,
        width: inputSize,
        height: inputSize,
        interpolation: img.Interpolation.linear,
      );

      var input = List.generate(
        1,
            (_) => List.generate(
          inputSize,
              (y) => List.generate(
            inputSize,
                (x) => List.generate(3, (c) {
              final pixel = resized.getPixel(x, y);
              final values = [pixel.r.toDouble(), pixel.g.toDouble(), pixel.b.toDouble()];
              final normalized = values[c] / 255.0;
              return (normalized - mean[c]) / std[c];
            }),
          ),
        ),
      );

      var output = List.generate(1, (_) => List.filled(embeddingDim, 0.0));

      final inferenceStart = DateTime.now();
      _interpreter!.run(input, output);
      final inferenceEnd = DateTime.now();

      List<double> embedding = List<double>.from(output[0]);

      double norm = 0.0;
      for (double val in embedding) {
        norm += val * val;
      }
      norm = sqrt(norm);

      if (norm > 0) {
        embedding = embedding.map((val) => val / norm).toList();
      }

      final endTime = DateTime.now();

      print('✓ On-device inference complete:');
      print('  Preprocessing: ${inferenceStart.difference(startTime).inMilliseconds}ms');
      print('  Inference: ${inferenceEnd.difference(inferenceStart).inMilliseconds}ms');
      print('  Total: ${endTime.difference(startTime).inMilliseconds}ms');
      print('  Embedding dim: ${embedding.length}');

      return embedding;

    } catch (e) {
      print('Error during inference: $e');
      return null;
    }
  }

  /// Preprocess image to match your Python preprocessing
  /// Returns NHWC format [1, 224, 224, 3] as Float32List
  Float32List _preprocessImage(img.Image image) {
    // 1. Resize to 224x224
    final resized = img.copyResize(
      image,
      width: inputSize,
      height: inputSize,
      interpolation: img.Interpolation.linear,
    );

    // 2. Convert to float and normalize
    final input = Float32List(1 * inputSize * inputSize * 3);

    int pixelIndex = 0;
    for (int y = 0; y < inputSize; y++) {
      for (int x = 0; x < inputSize; x++) {
        final pixel = resized.getPixel(x, y);

        // Extract RGB values (0-255)
        final r = pixel.r.toDouble();
        final g = pixel.g.toDouble();
        final b = pixel.b.toDouble();

        // Normalize to [0, 1]
        final rNorm = r / 255.0;
        final gNorm = g / 255.0;
        final bNorm = b / 255.0;

        // Apply ImageNet normalization: (x - mean) / std
        // TFLite expects NHWC format: [batch, height, width, channels]
        input[pixelIndex++] = (rNorm - mean[0]) / std[0]; // R
        input[pixelIndex++] = (gNorm - mean[1]) / std[1]; // G
        input[pixelIndex++] = (bNorm - mean[2]) / std[2]; // B
      }
    }

    return input;
  }

  /// Normalize embedding to unit vector (L2 normalization)
  List<double> _normalizeEmbedding(List<double> embedding) {
    double norm = 0.0;
    for (double val in embedding) {
      norm += val * val;
    }
    norm = sqrt(norm);

    if (norm > 0) {
      return embedding.map((val) => val / norm).toList();
    }
    return embedding;
  }

  /// Clean up resources
  void dispose() {
    _interpreter?.close();
    _interpreter = null;
    _isInitialized = false;
  }
}

// Extension to reshape lists (helper for output)
extension ListReshape on List {
  List<List<T>> reshape<T>(List<int> shape) {
    if (shape.length != 2) {
      throw ArgumentError('Only 2D reshape supported');
    }

    final result = <List<T>>[];
    for (int i = 0; i < shape[0]; i++) {
      final row = <T>[];
      for (int j = 0; j < shape[1]; j++) {
        row.add(this[i * shape[1] + j] as T);
      }
      result.add(row);
    }
    return result;
  }
}