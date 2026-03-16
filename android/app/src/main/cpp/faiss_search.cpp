#include "faiss_search.h"
#include "faiss/Index.h"
#include "faiss/index_io.h"
#include <faiss/IndexHNSW.h>
#include <cmath>
#include <chrono>
#include <stdexcept>

#ifdef __ANDROID__
#include <android/log.h>
#define LOG_TAG "FaissSearch"
#define LOGI(...) __android_log_print(ANDROID_LOG_INFO, LOG_TAG, __VA_ARGS__)
#else
#define LOGI(...)
#endif

FaissSearch::FaissSearch()
        : index_(nullptr), lastSearchTimeMicros_(0) {
}

FaissSearch::~FaissSearch() {
    // unique_ptr will automatically clean up
}

bool FaissSearch::loadIndex(const std::string& indexPath) {
    try {
        index_.reset(faiss::read_index(indexPath.c_str()));

        if (!index_) {
            return false;
        }

        // Try casting to IndexHNSW first
        auto* hnsw = dynamic_cast<faiss::IndexHNSW*>(index_.get());
        if (hnsw) {
            hnsw->hnsw.efSearch = 128;  // Increase for better accuracy
            LOGI("IndexHNSW detected, efSearch set to %d", hnsw->hnsw.efSearch);
            return true;
        }

        // Try casting to IndexHNSWSQ (HNSW with Scalar Quantizer)
        auto* hnswsq = dynamic_cast<faiss::IndexHNSWSQ*>(index_.get());
        if (hnswsq) {
            hnswsq->hnsw.efSearch = 128;  // Increase for better accuracy
            LOGI("IndexHNSWSQ detected, efSearch set to %d", hnswsq->hnsw.efSearch);
            return true;
        }

        return true;

    } catch (const std::exception& e) {
        index_.reset();
        return false;
    }
}

std::vector<long> FaissSearch::search(const std::vector<float>& query, int k) {
    std::vector<long> result;

    if (!index_ || query.empty()) {
        return result;
    }

    auto* hnsw = dynamic_cast<faiss::IndexHNSW*>(index_.get());
    if (hnsw) {
        LOGI("IndexHNSW, HNSW efSearch set to %d", hnsw->hnsw.efSearch);
    }
    auto* hnswsq = dynamic_cast<faiss::IndexHNSWSQ*>(index_.get());
    if (hnswsq) {
        LOGI("IndexHNSWSQ detected, efSearch set to %d", hnswsq->hnsw.efSearch);
    }

    // Verify dimension matches
    if (query.size() != static_cast<size_t>(index_->d)) {
        return result;
    }

    // Normalize query for cosine similarity
    std::vector<float> normalizedQuery = query;
    normalizeVector(normalizedQuery);

    // Prepare output arrays
    std::vector<faiss::Index::idx_t> indices(k);
    std::vector<float> distances(k);

    // Initialize with sentinel values to detect if FAISS writes to them
    for (int i = 0; i < k; i++) {
        indices[i] = -999;
        distances[i] = -999.0f;
    }

    // Perform search with timing
    auto startTime = std::chrono::high_resolution_clock::now();

    try {
        index_->search(1, normalizedQuery.data(), k, distances.data(), indices.data());
    } catch (const std::exception& e) {
        return result;
    }

    auto endTime = std::chrono::high_resolution_clock::now();
    lastSearchTimeMicros_ = std::chrono::duration_cast<std::chrono::microseconds>(
            endTime - startTime).count();

    // DEBUG: Log what FAISS actually returned
    LOGI("Raw FAISS search results:");
    for (int i = 0; i < k; i++) {
        LOGI("  [%d] idx=%ld, dist=%.4f", i, (long)indices[i], distances[i]);
    }

    // Check if FAISS returned valid results
    bool allInvalid = true;
    for (int i = 0; i < k; i++) {
        if (indices[i] >= 0) {
            allInvalid = false;
        }
    }

    if (allInvalid) {
        // Search failed - all indices are -1 or negative
        return result;
    }

    // Convert to output format (filter out -1 values)
    result.reserve(k);
    for (int i = 0; i < k; i++) {
        if (indices[i] >= 0) {
            result.push_back(static_cast<long>(indices[i]));
        }
    }

    return result;
}

long FaissSearch::getLastSearchTimeMicros() const {
    return lastSearchTimeMicros_;
}

long FaissSearch::getNumVectors() const {
    return index_ ? index_->ntotal : 0;
}

int FaissSearch::getDimension() const {
    return index_ ? index_->d : 0;
}

bool FaissSearch::isLoaded() const {
    return index_ != nullptr;
}

void FaissSearch::normalizeVector(std::vector<float>& vec) {
    float norm = 0.0f;
    for (float val : vec) {
        norm += val * val;
    }
    norm = std::sqrt(norm);

    if (norm > 0.0f) {
        for (float& val : vec) {
            val /= norm;
        }
    }
}