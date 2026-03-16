package com.example.image_captioning_with_ra

import io.flutter.embedding.android.FlutterActivity
import io.flutter.embedding.engine.FlutterEngine

class MainActivity: FlutterActivity() {
    private lateinit var faissSearchBridge: FaissSearchBridge

    override fun configureFlutterEngine(flutterEngine: FlutterEngine) {
        super.configureFlutterEngine(flutterEngine)

        // Initialize FAISS search bridge
        faissSearchBridge = FaissSearchBridge(this)
        faissSearchBridge.setupMethodChannel(flutterEngine)
    }

    override fun onDestroy() {
        super.onDestroy()
        faissSearchBridge.cleanup()
    }
}