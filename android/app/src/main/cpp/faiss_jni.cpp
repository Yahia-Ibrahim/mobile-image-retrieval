#include <jni.h>
#include <string>
#include <vector>
#include <android/log.h>
#include "faiss_search.h"

#define LOG_TAG "FaissJNI"
#define LOGI(...) __android_log_print(ANDROID_LOG_INFO, LOG_TAG, __VA_ARGS__)
#define LOGE(...) __android_log_print(ANDROID_LOG_ERROR, LOG_TAG, __VA_ARGS__)

// Global FaissSearch instance
static FaissSearch* g_faissSearch = nullptr;

// Helper function to get FaissSearch instance
static FaissSearch* getFaissSearch() {
    if (g_faissSearch == nullptr) {
        g_faissSearch = new FaissSearch();
    }
    return g_faissSearch;
}

extern "C" JNIEXPORT jboolean JNICALL
Java_com_example_image_1captioning_1with_1ra_FaissSearchBridge_nativeLoadIndex(
        JNIEnv* env,
        jobject /* this */,
        jstring indexPath) {

    const char* pathStr = env->GetStringUTFChars(indexPath, nullptr);
    std::string path(pathStr);
    env->ReleaseStringUTFChars(indexPath, pathStr);

    LOGI("Loading index from: %s", path.c_str());

    FaissSearch* search = getFaissSearch();
    bool success = search->loadIndex(path);

    if (success) {
        LOGI("Index loaded successfully. Vectors: %ld, Dimension: %d",
             search->getNumVectors(), search->getDimension());
    } else {
        LOGE("Failed to load index");
    }

    return success ? JNI_TRUE : JNI_FALSE;
}

extern "C" JNIEXPORT jlongArray JNICALL
Java_com_example_image_1captioning_1with_1ra_FaissSearchBridge_nativeSearch(
        JNIEnv* env,
        jobject /* this */,
        jfloatArray queryEmbedding,
        jint k) {

    FaissSearch* search = getFaissSearch();

    if (!search->isLoaded()) {
        LOGE("Index not loaded");
        return nullptr;
    }

    // Convert Java float array to C++ vector
    jsize length = env->GetArrayLength(queryEmbedding);
    jfloat* elements = env->GetFloatArrayElements(queryEmbedding, nullptr);

    std::vector<float> query(elements, elements + length);
    env->ReleaseFloatArrayElements(queryEmbedding, elements, JNI_ABORT);

    LOGI("Search input - dimension: %d, k: %d", length, k);
    LOGI("Query first 5 values: %.4f %.4f %.4f %.4f %.4f",
         query[0], query[1], query[2], query[3], query[4]);

    // Perform search
    std::vector<long> indices = search->search(query, k);

    if (indices.empty()) {
        LOGE("Search returned empty results");
        return nullptr;
    }

    // Log what was found
    LOGI("Search completed in %ld microseconds", search->getLastSearchTimeMicros());
    LOGI("Returned %zu indices", indices.size());
    for (size_t i = 0; i < indices.size(); i++) {
        LOGI("  Result %zu: index=%ld", i, indices[i]);
    }

    // Convert results to Java long array
    jlongArray result = env->NewLongArray(indices.size());
    std::vector<jlong> jIndices(indices.begin(), indices.end());
    env->SetLongArrayRegion(result, 0, indices.size(), jIndices.data());

    return result;
}

extern "C" JNIEXPORT jlong JNICALL
Java_com_example_image_1captioning_1with_1ra_FaissSearchBridge_nativeGetLastSearchTimeMicros(
        JNIEnv* env,
        jobject /* this */) {

    FaissSearch* search = getFaissSearch();
    return static_cast<jlong>(search->getLastSearchTimeMicros());
}

extern "C" JNIEXPORT jlong JNICALL
Java_com_example_image_1captioning_1with_1ra_FaissSearchBridge_nativeGetNumVectors(
        JNIEnv* env,
        jobject /* this */) {

    FaissSearch* search = getFaissSearch();
    return static_cast<jlong>(search->getNumVectors());
}

extern "C" JNIEXPORT jint JNICALL
Java_com_example_image_1captioning_1with_1ra_FaissSearchBridge_nativeGetDimension(
        JNIEnv* env,
        jobject /* this */) {

    FaissSearch* search = getFaissSearch();
    return static_cast<jint>(search->getDimension());
}

extern "C" JNIEXPORT void JNICALL
Java_com_example_image_1captioning_1with_1ra_FaissSearchBridge_nativeCleanup(
        JNIEnv* env,
jobject /* this */) {

if (g_faissSearch != nullptr) {
delete g_faissSearch;
g_faissSearch = nullptr;
LOGI("Cleaned up FaissSearch instance");
}
}