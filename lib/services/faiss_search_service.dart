import 'package:flutter/services.dart';

class FaissSearchService {
  static const MethodChannel _channel = MethodChannel('com.example.image_captioning_with_ra/faiss_search');

  Future<bool> loadIndex(String indexType) async {
    try {
      final result = await _channel.invokeMethod('loadIndex', {
        'indexType': indexType,
      });
      return result as bool;
    } catch (e) {
      print('Error loading index: $e');
      return false;
    }
  }

  Future<Map<String, dynamic>?> search(List<double> embedding, {int k = 5}) async {
    try {
      final result = await _channel.invokeMethod('search', {
        'embedding': embedding,
        'k': k,
      });
      return Map<String, dynamic>.from(result);
    } catch (e) {
      print('Error searching: $e');
      return null;
    }
  }
}