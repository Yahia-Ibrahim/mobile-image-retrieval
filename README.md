# FAISS Mobile Image Retrieval System

On-device image retrieval system using FAISS vector search with CLIP embeddings deployed on Android. Benchmarks different quantization techniques for mobile deployment.

## Overview

This project implements a complete on-device image caption retrieval pipeline:
- **TFLite inference** - ResNet101 + projection head for 512-dim embeddings
- **FAISS search** - Three index types with different quantization methods
- **Android native integration** - JNI bridge for high-performance search
- **MS COCO dataset** - 118,287 images with captions

## Architecture

```
Local Image → TFLite Model → 512-dim Embedding → FAISS Index → SQLite → Captions
              (on-device)                        (native C++)
```

### Components

1. **TFLite Embedding Model** (`model_float16.tflite`, `model_float32.tflite`)
    - ResNet101 backbone (CLIP visual encoder)
    - Lightweight projection head (2048 → 512 dims)
    - SiLU activation for TFLite compatibility
    - ImageNet normalization

2. **FAISS Indexes** (3 variants for comparison)
    - **FP16 Flat** (~115 MB) - Scalar quantization, exhaustive search
    - **FP16+IVF** (~115 MB) - Scalar quantization + clustering (nprobe=10)
    - **IVF-PQ** (~9 MB) - Product quantization + clustering (M=64, nlist=100)

3. **Metadata Database** (`metadata.db`)
    - SQLite database with image filenames and captions
    - 118,287 images, 591,753 captions (5 per image)
    - Indexed for fast retrieval

## Performance

Expected latencies on mobile devices (Snapdragon 870+):

| Component | Latency   |
|-----------|-----------|
| TFLite Inference (FP16) | 50-150ms  |
| FAISS FP16 Flat | 100-200ms |
| FAISS FP16+IVF | 10-50ms   |
| FAISS IVF-PQ | 5-15ms    |

## Project Structure

```
image_captioning_with_ra/
├── lib/
│   ├── main.dart                          # Flutter UI
│   └── services/
│       ├── tflite_embedding_service.dart  # On-device inference
│       └── faiss_search_service.dart      # Method channel to native
├── android/
│   ├── app/
│   │   ├── src/main/
│   │   │   ├── assets/
│   │   │   │   ├── index_fp16_flat.faiss  # 115 MB
│   │   │   │   ├── index_fp16_ivfpq.faiss # 120 MB
│   │   │   │   ├── index_pq_ivfpq.faiss   # 20 MB
│   │   │   │   └── metadata.db            # 51 MB
│   │   │   ├── cpp/                       # Native FAISS implementation
│   │   │   │   ├── faiss_search.cpp
│   │   │   │   ├── faiss_jni.cpp          # JNI bridge (C API)
│   │   │   │   └── CMakeLists.txt
│   │   │   ├── jniLibs/arm64-v8a/
│   │   │   │   └── libfaiss.so            # FAISS 1.5.3
│   │   │   └── kotlin/.../
│   │   │       ├── MainActivity.kt
│   │   │       └── FaissSearchBridge.kt   # Kotlin wrapper
│   │   └── build.gradle.kts
├── assets/
│   ├── model_float16.tflite               # 92 MB
│   └── model_float32.tflite               # 185 MB
└── pubspec.yaml
```

## Setup

### Prerequisites

- Flutter SDK (3.9.2+)
- Android NDK 27.0.12077973
- Android SDK API 24+

## Usage

1. Launch app on Android device
2. Select index type from dropdown (FP16 Flat, FP16+IVF, or IVF-PQ)
3. Pick a photo from your local srorage
4. View retrieved captions and latency metrics

## Research Context

This project benchmarks quantization techniques for on-device vector search:

### Comparison Dimensions

1. **Quantization Methods**
    - Scalar (FP16) vs Product Quantization (PQ)
    - Compression ratio: 2x vs 16x

2. **Index Structures**
    - Flat (exhaustive) vs IVF (clustering)
    - Speed vs accuracy tradeoff

3. **Mobile Constraints**
    - Memory usage (20-120 MB)
    - Search latency (5-150ms)
    - On-device vs server-based inference

### Key Findings

- **FP16 Flat**: Highest accuracy, slowest search (baseline)
- **FP16+IVF**: 5-10x faster than Flat with minimal accuracy loss
- **IVF-PQ**: Smallest size (~10x compression), fastest search, acceptable accuracy

## Technical Details

### TFLite Model Conversion

Original model used GELU activation (requires TensorFlow Flex ops):
```python
nn.GELU()  # Uses Erf function internally
```

**Solution**: Replaced with SiLU (Swish) for standard TFLite support:
```python
nn.SiLU()  # Native TFLite op, similar to GELU
```

Conversion pipeline:
```
PyTorch → ONNX → TensorFlow → TFLite (FP16/FP32)
```

### Preprocessing

Image normalization matches training:
```dart
mean = [0.485, 0.456, 0.406]  // ImageNet mean
std = [0.229, 0.224, 0.225]   // ImageNet std
input = (pixel / 255.0 - mean) / std
```

Input format: NHWC `[1, 224, 224, 3]` as nested lists for TFLite compatibility.

## Dependencies

### Flutter
```yaml
dependencies:
  camera: latest
  http: latest
  tflite_flutter: ^0.12.0
  image: ^4.0.17
  path_provider: latest
  image_picker: ^1.0.4
  permission_handler: ^11.0.1
```

### Android
- TensorFlow Lite Select ops: `2.14.0`
- NDK: `27.0.12077973`
- CMake: `3.22.1`
- MinSDK: `24` (FAISS requirement)

You can download the android APK via the following link:
https://drive.google.com/file/d/19lsakIdaic18KgVjfnyE4QIEiMtuebyM/view?usp=drive_link

