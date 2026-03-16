import 'package:flutter/material.dart';
import 'package:image_captioning_with_ra/services/tflite_embedding_service.dart';
import 'dart:io';
import 'package:image_picker/image_picker.dart';
import 'services/clip_service.dart';
import 'services/faiss_search_service.dart';
import 'package:permission_handler/permission_handler.dart';

void main() async {
  WidgetsFlutterBinding.ensureInitialized();
  runApp(const MyApp());
}

class MyApp extends StatelessWidget {
  const MyApp({super.key});

  @override
  Widget build(BuildContext context) {
    return MaterialApp(
      title: 'FAISS Image Retrieval',
      debugShowCheckedModeBanner: false,
      theme: ThemeData(primarySwatch: Colors.blue),
      home: const HomePage(),
    );
  }
}

class HomePage extends StatefulWidget {
  const HomePage({super.key});

  @override
  _HomePageState createState() => _HomePageState();
}

class _HomePageState extends State<HomePage> {

  final TFLiteEmbeddingService _tfliteService = TFLiteEmbeddingService();
  final FaissSearchService _faissService = FaissSearchService();

  String _selectedIndex = 'fp16_flat';
  bool _indexLoaded = false;
  bool _modelLoaded = false;
  Map<String, dynamic>? _searchResults;
  bool _isProcessing = false;
  File? _selectedImage;

  @override
  void initState() {
    super.initState();
    _initializeModel();
    _loadIndex();
  }

  // Initialize TFLite model
  void _initializeModel() async {
    // Use float16 for smaller size, float32 for best accuracy
    final success = await _tfliteService.initialize(
        modelName: 'model_float32.tflite'
    );

    setState(() {
      _modelLoaded = success;
    });

    if (success) {
      print('✓ TFLite model ready for on-device inference');
    } else {
      ScaffoldMessenger.of(context).showSnackBar(
          SnackBar(content: Text('Failed to load TFLite model'))
      );
    }
  }

  void _loadIndex() async {
    final success = await _faissService.loadIndex(_selectedIndex);
    setState(() {
      _indexLoaded = success;
    });
  }

  Future<void> _pickImageAndSearch() async {
    if (!_indexLoaded || _isProcessing) return;

    final ImagePicker picker = ImagePicker();
    final XFile? image = await picker.pickImage(source: ImageSource.gallery);
    print(image);

    if (image != null) {
      setState(() {
        _selectedImage = File(image.path);
        _isProcessing = true;
      });

      try {
        // Get embedding using on-device TFLite
        final embedding = await _tfliteService.getImageEmbedding(_selectedImage!);

        if (embedding == null) {
          ScaffoldMessenger.of(context).showSnackBar(
              const SnackBar(content: Text('Failed to get embedding'))
          );
          return;
        }

        // Search in FAISS
        final results = await _faissService.search(embedding, k: 5);

        setState(() {
          _searchResults = results;
        });
      } catch (e) {
        print('Error: $e');
      } finally {
        setState(() {
          _isProcessing = false;
        });
      }
    }
  }

  @override
  Widget build(BuildContext context) {
    return Scaffold(
      appBar: AppBar(
        title: const Text('FAISS Image Retrieval'),
        actions: [
          DropdownButton<String>(
            value: _selectedIndex,
            items: const [
              DropdownMenuItem(value: 'fp16_flat', child: Text('FP16 FLAT')),
              DropdownMenuItem(value: 'fp16_ivfpq', child: Text('FP16+IVF')),
              DropdownMenuItem(value: 'pq_ivfpq', child: Text('IVF-PQ')),
            ],
            onChanged: (value) {
              setState(() {
                _selectedIndex = value!;
              });
              _loadIndex();
            },
          ),
        ],
      ),
      body: Column(
        children: [
          // Image Display Area
          Expanded(
            flex: 2,
            child: Container(
              decoration: BoxDecoration(
                border: Border.all(color: Colors.grey),
                color: Colors.grey[200],
              ),
              child: _selectedImage != null
                  ? InteractiveViewer(
                      child: Image.file(
                        _selectedImage!,
                        fit: BoxFit.contain,
                      ),
                    )
                  : const Center(
                      child: Text(
                        'Select an image from gallery',
                        textAlign: TextAlign.center,
                      ),
                    ),
            ),
          ),

          // Results
          Expanded(
            flex: 3,
            child: _searchResults == null
                ? const Center(child: Text('Select an image to search'))
                : _buildResults(),
          ),
        ],
      ),
      floatingActionButton: FloatingActionButton(
        onPressed: _isProcessing ? null : _pickImageAndSearch,
        child: _isProcessing
            ? const CircularProgressIndicator(color: Colors.white)
            : const Icon(Icons.image),
      ),
    );
  }

  Widget _buildResults() {
    if (_searchResults == null || !_searchResults!['success']) {
      return const Center(child: Text('No results'));
    }

    final results = _searchResults!['results'] as List;
    final searchTime = _searchResults!['search_time_ms'] as double;

    return Column(
      children: [
        Padding(
          padding: const EdgeInsets.all(8),
          child: Text(
            'Search time: ${searchTime.toStringAsFixed(2)} ms',
            style: const TextStyle(fontSize: 18, fontWeight: FontWeight.bold),
          ),
        ),
        Expanded(
          child: ListView.builder(
            itemCount: results.length,
            itemBuilder: (context, index) {
              final result = results[index];
              final captions = result['captions'] as List;

              return Card(
                margin: const EdgeInsets.all(8),
                child: ListTile(
                  title: Text('Image: ${result['filename']}'),
                  subtitle: Column(
                    crossAxisAlignment: CrossAxisAlignment.start,
                    children: [
                      const SizedBox(height: 4),
                      const Text('Captions:', style: TextStyle(fontWeight: FontWeight.bold)),
                      ...captions.take(3).map((c) => Text('• $c')).toList(),
                    ],
                  ),
                ),
              );
            },
          ),
        ),
      ],
    );
  }
}