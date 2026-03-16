#ifndef FAISS_SEARCH_H
#define FAISS_SEARCH_H

#include <vector>
#include <string>
#include <memory>

// Forward declare FAISS Index to avoid including full header
namespace faiss {
    struct Index;
}

class FaissSearch {
public:
    FaissSearch();
    ~FaissSearch();

    // Load a FAISS index from file
    bool loadIndex(const std::string& indexPath);

    // Search for k nearest neighbors
    // Returns vector of indices (empty if failed)
    std::vector<long> search(const std::vector<float>& query, int k);

    // Get last search time in microseconds
    long getLastSearchTimeMicros() const;

    // Get index info
    long getNumVectors() const;
    int getDimension() const;
    bool isLoaded() const;

private:
    std::unique_ptr<faiss::Index> index_;
    long lastSearchTimeMicros_;

    // Normalize vector for cosine similarity
    void normalizeVector(std::vector<float>& vec);
};

#endif // FAISS_SEARCH_H