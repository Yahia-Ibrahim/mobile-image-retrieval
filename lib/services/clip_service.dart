import 'dart:convert';
import 'dart:io';
import 'package:http/http.dart' as http;

class ClipService {

  static const String API_URL = 'http://192.168.1.4:8000/embed-image';

  ClipService();

  Future<List<double>?> getImageEmbedding(File imageFile) async {
    try {
      final uri = Uri.parse(API_URL);

      // Create multipart request
      final request = http.MultipartRequest('POST', uri)
        ..files.add(
          await http.MultipartFile.fromPath(
            'image', // Changed from 'file' to 'image' to match Flask server
            imageFile.path,
          ),
        );

      final streamedResponse = await request.send();
      final response = await http.Response.fromStream(streamedResponse);

      print('CLIP Server Response: ${response.statusCode}');

      if (response.statusCode == 200) {
        // Parse JSON response from Flask server
        final Map<String, dynamic> data = jsonDecode(response.body);

        if (data['success'] == true) {
          final List<dynamic> embedding = data['embedding'];
          print('✓ Embedding received: ${data['embedding_dim']} dimensions');
          return embedding.map((e) => (e as num).toDouble()).toList();
        } else {
          print('Server error: ${data['error']}');
          return null;
        }
      } else {
        print('HTTP Error ${response.statusCode}: ${response.body}');
        return null;
      }
    } catch (e) {
      print('Error getting embedding: $e');
      return null;
    }
  }

  /// Test server connection
  Future<bool> testConnection() async {
    try {
      final healthUrl = API_URL.replaceAll('/embed-image', '/health');
      final response = await http.get(Uri.parse(healthUrl));

      if (response.statusCode == 200) {
        final data = jsonDecode(response.body);
        print('✓ Server healthy: ${data['model']} on ${data['device']}');
        return true;
      }
      return false;
    } catch (e) {
      print('✗ Server connection failed: $e');
      return false;
    }
  }
}