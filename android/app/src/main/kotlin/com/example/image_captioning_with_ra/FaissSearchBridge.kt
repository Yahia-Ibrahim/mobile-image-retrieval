package com.example.image_captioning_with_ra

import android.content.Context
import android.database.sqlite.SQLiteDatabase
import android.os.SystemClock
import android.util.Log
import io.flutter.embedding.engine.FlutterEngine
import io.flutter.plugin.common.MethodChannel
import java.io.File
import java.io.FileOutputStream

class FaissSearchBridge(private val context: Context) {

    companion object {
        private const val TAG = "FaissSearchBridge"
        private const val CHANNEL = "com.example.image_captioning_with_ra/faiss_search"

        init {
            try {
                System.loadLibrary("faiss")
                System.loadLibrary("faiss_jni")
                Log.i(TAG, "Native libraries loaded successfully")
            } catch (e: UnsatisfiedLinkError) {
                Log.e(TAG, "Failed to load native libraries: ${e.message}")
            }
        }
    }

    private var database: SQLiteDatabase? = null

    // Native methods - these will be implemented in C++
    private external fun nativeLoadIndex(indexPath: String): Boolean
    private external fun nativeSearch(queryEmbedding: FloatArray, k: Int): LongArray?
    private external fun nativeGetLastSearchTimeMicros(): Long
    private external fun nativeGetNumVectors(): Long
    private external fun nativeGetDimension(): Int
    private external fun nativeCleanup()

    fun setupMethodChannel(flutterEngine: FlutterEngine) {
        MethodChannel(flutterEngine.dartExecutor.binaryMessenger, CHANNEL)
            .setMethodCallHandler { call, result ->
                try {
                    when (call.method) {
                        "loadIndex" -> {
                            val indexType = call.argument<String>("indexType") ?: "fp16_flat"
                            val success = loadIndexFromAssets(indexType)
                            result.success(success)
                        }
                        "search" -> {
                            val embedding = call.argument<List<Double>>("embedding")
                            val k = call.argument<Int>("k") ?: 5

                            if (embedding == null) {
                                result.error("INVALID_ARGS", "Embedding required", null)
                                return@setMethodCallHandler
                            }

                            val searchResult = performSearch(embedding, k)
                            result.success(searchResult)
                        }
                        "getIndexInfo" -> {
                            val info = getIndexInfo()
                            result.success(info)
                        }
                        else -> result.notImplemented()
                    }
                } catch (e: Exception) {
                    Log.e(TAG, "Error handling method call: ${e.message}")
                    result.error("EXCEPTION", e.message, null)
                }
            }
    }

    private fun loadIndexFromAssets(indexType: String): Boolean {
        try {
            val indexFileName = when (indexType) {
                "fp16_flat" -> "index_fp16_flat.faiss"
                "fp16_ivfpq" -> "index_fp16_ivfpq.faiss"
                "pq_ivfpq" -> "index_pq_ivfpq.faiss"
                else -> {
                    Log.e(TAG, "Unknown index type: $indexType")
                    return false
                }
            }

            // Copy index from assets to internal storage if not already there
            val indexFile = File(context.filesDir, indexFileName)
            if (!indexFile.exists()) {
                Log.i(TAG, "Copying $indexFileName from assets...")
                context.assets.open(indexFileName).use { input ->
                    FileOutputStream(indexFile).use { output ->
                        input.copyTo(output)
                    }
                }
                Log.i(TAG, "Index copied successfully")
            }

            // Load SQLite database if not already loaded
            if (database == null) {
                val dbFile = File(context.filesDir, "metadata.db")
                if (!dbFile.exists()) {
                    Log.i(TAG, "Copying metadata.db from assets...")
                    context.assets.open("metadata.db").use { input ->
                        FileOutputStream(dbFile).use { output ->
                            input.copyTo(output)
                        }
                    }
                    Log.i(TAG, "Database copied successfully")
                }
                database = SQLiteDatabase.openDatabase(
                    dbFile.absolutePath,
                    null,
                    SQLiteDatabase.OPEN_READONLY
                )
            }

            // Load FAISS index via JNI
            val success = nativeLoadIndex(indexFile.absolutePath)
            if (success) {
                val numVectors = nativeGetNumVectors()
                val dimension = nativeGetDimension()
                Log.i(TAG, "✓ Index loaded successfully:")
                Log.i(TAG, "  Vectors: $numVectors")
                Log.i(TAG, "  Dimension: $dimension")
                Log.i(TAG, "  File: ${indexFile.name}")
                Log.i(TAG, "  File size: ${indexFile.length() / (1024*1024)} MB")

                if (numVectors < 100) {
                    Log.w(TAG, "WARNING: Index has very few vectors ($numVectors)!")
                }
            } else {
                Log.e(TAG, "✗ Failed to load index: ${indexFile.name}")
            }
            return success

        } catch (e: Exception) {
            Log.e(TAG, "Error loading index: ${e.message}")
            e.printStackTrace()
            return false
        }
    }

    private fun performSearch(embedding: List<Double>, k: Int): Map<String, Any> {
        try {
            // Convert embedding to FloatArray
            val floatArray = FloatArray(embedding.size) { embedding[it].toFloat() }

            // Measure total time (including JNI overhead)
            val startTime = SystemClock.elapsedRealtimeNanos()

            // Perform search via JNI
            val indices = nativeSearch(floatArray, k)

            val endTime = SystemClock.elapsedRealtimeNanos()
            val totalTimeMs = (endTime - startTime) / 1_000_000.0

            if (indices == null || indices.isEmpty()) {
                return mapOf(
                    "success" to false,
                    "error" to "Search failed or returned no results"
                )
            }

            // Get native search time
            val nativeSearchTimeUs = nativeGetLastSearchTimeMicros()
            val nativeSearchTimeMs = nativeSearchTimeUs / 1000.0

            // Retrieve captions from SQLite
            val results = mutableListOf<Map<String, Any>>()

            for (idx in indices) {
                val captions = getCaptionsForIndex(idx)
                if (captions != null) {
                    results.add(captions)
                }
            }

            return mapOf(
                "success" to true,
                "results" to results,
                "search_time_ms" to totalTimeMs,
                "native_search_time_ms" to nativeSearchTimeMs,
                "num_results" to results.size
            )

        } catch (e: Exception) {
            Log.e(TAG, "Error performing search: ${e.message}")
            e.printStackTrace()
            return mapOf(
                "success" to false,
                "error" to (e.message ?: "Unknown error")
            )
        }
    }

    private fun getCaptionsForIndex(idx: Long): Map<String, Any>? {
        try {
            val db = database ?: return null

            // CRITICAL FIX: FAISS index corresponds to the ORDER in which
            // embeddings were added, which matches the order in metadata.pkl
            // So idx 0 = first image in metadata, idx 1 = second image, etc.
            //
            // We need to select the (idx+1)th row from images table
            // ordered by the primary key 'id' (which preserves insertion order)

            val cursor = db.rawQuery(
                """
                SELECT i.image_id, i.filename, GROUP_CONCAT(c.caption, '|||') as captions
                FROM images i
                LEFT JOIN captions c ON i.image_id = c.image_id
                WHERE i.id = ?
                GROUP BY i.image_id
                """,
                arrayOf((idx + 1).toString())  // id is 1-indexed, FAISS idx is 0-indexed
            )

            cursor.use {
                if (it.moveToFirst()) {
                    val imageId = it.getLong(0)
                    val filename = it.getString(1)
                    val captionsStr = it.getString(2)
                    val captions = captionsStr?.split("|||") ?: emptyList()

                    return mapOf(
                        "index" to idx,
                        "image_id" to imageId,
                        "filename" to filename,
                        "captions" to captions
                    )
                }
            }

        } catch (e: Exception) {
            Log.e(TAG, "Error getting captions for index $idx: ${e.message}")
        }

        return null
    }

    private fun getIndexInfo(): Map<String, Any> {
        return mapOf(
            "num_vectors" to nativeGetNumVectors(),
            "dimension" to nativeGetDimension()
        )
    }

    fun cleanup() {
        database?.close()
        database = null
        nativeCleanup()
    }
}