#include <algorithm>
#include <chrono>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <limits>
#include <memory>
#include <string>
#include <vector>

#include "sandwichedlbf/sandwichedlbf.h"
#include "str2uint64_hash.h"
#include "utils/utils.h"

using NativeBloom = bloomfilter::BloomFilter<uint64_t, false>;

constexpr double LN2 = 0.693147180559945;
constexpr std::size_t BLOOM_METADATA = 3 * sizeof(std::size_t) + sizeof(double) + sizeof(int) + sizeof(uint64_t);
constexpr std::size_t WORD_BITS = 8 * sizeof(uint64_t);

struct Allocation {
    std::size_t front_words = 0, backup_words = 0, backup_keys = 0;
    float threshold = 0;
    double model_fpr = 0, estimated_fpr = std::numeric_limits<double>::infinity();
};

int probes(double bits_per_key) {
    return std::max(1, static_cast<int>(bits_per_key * LN2 + 0.5));
}

double bloom_rate(std::size_t words, std::size_t keys) {
    if (!keys) return 0;
    const double bits_per_key = WORD_BITS * double(words) / keys;
    const int k = probes(bits_per_key);
    return std::pow(-std::expm1(-k / bits_per_key), k);
}

Allocation allocate(const std::vector<float>& scores, std::size_t members, std::size_t words) {
    std::vector<float> positive(scores.begin(), scores.begin() + members);
    std::vector<float> negative(scores.begin() + members, scores.end());
    std::sort(positive.begin(), positive.end());
    std::sort(negative.begin(), negative.end());
    const float low = std::min(positive.front(), negative.front());
    const float high = std::max(positive.back(), negative.back());
    // Preserve the author's threshold grid and include the two unpartitioned endpoints.
    std::vector<float> thresholds{low, std::nextafter(high, std::numeric_limits<float>::infinity())};
    for (int i = 1; i < 100; ++i) thresholds.push_back(low + (high - low) * i / 100);

    Allocation best;
    for (float threshold : thresholds) {
        const auto backup_keys = std::size_t(std::lower_bound(positive.begin(), positive.end(), threshold) - positive.begin());
        const auto accepted = negative.end() - std::lower_bound(negative.begin(), negative.end(), threshold);
        const double q = double(accepted) / negative.size();
        double ideal_words = 1;
        if (backup_keys > 0 && backup_keys < members && q < 1) {
            // Stationary point of p_front * (q + (1-q) * p_backup), with ideal Bloom rates.
            if (q == 0) ideal_words = words - 1;
            else ideal_words = backup_keys * std::log((members - backup_keys) * (1-q) / (backup_keys * q))
                               / (WORD_BITS * LN2 * LN2);
        }
        ideal_words = std::clamp(ideal_words, 1.0, double(words - 1));
        for (auto back : {std::size_t{1}, words - 1, std::size_t(std::floor(ideal_words)),
                          std::size_t(std::ceil(ideal_words))}) {
            const auto front = words - back;
            const auto estimated = bloom_rate(front, members) * (q + (1-q) * bloom_rate(back, backup_keys));
            if (estimated < best.estimated_fpr) best = {front, back, backup_keys, threshold, q, estimated};
        }
    }
    return best;
}

std::vector<float> training_scores(SandwichedLBF& model, const std::string& features, std::size_t rounds) {
    const auto rows = load_data(features);
    std::vector<float> scores;
    scores.reserve(rows.size());
    constexpr std::size_t BATCH = 8192;
    for (std::size_t i = 0; i < rows.size(); i += BATCH) {
        const std::vector<std::vector<float>> batch(rows.begin() + i, rows.begin() + std::min(i + BATCH, rows.size()));
        const auto prefixes = model.calibrate(batch).first;
        for (const auto& prefix : prefixes) {
            if (prefix.size() != rounds || !std::isfinite(prefix.back())) {
                throw std::runtime_error("Unexpected score from the native XGBoost model");
            }
            scores.push_back(prefix.back());
        }
    }
    return scores;
}

void set_parameters(NativeBloom& bloom, std::size_t member_count, uint64_t seed) {
    bloom.bits_per_item = double(bloom.bitCount) / std::max(member_count, std::size_t{1});
    bloom.k = member_count ? probes(bloom.bits_per_item) : 1;
    bloom.hasher.setSeed(seed);
}

int main(int argc, char** argv) {
    if (argc != 8) {
        std::cerr << "usage: construct_sandwich_fixed MODEL ROUNDS TRAIN_FEATURES MEMBER_KEYS BYTES SEED OUTPUT\n";
        return 2;
    }
    try {
        const std::string model_type = "xgboost";
        const std::size_t rounds = std::stoull(argv[2]);
        const std::size_t budget = std::stoull(argv[5]);
        const uint64_t seed = std::stoull(argv[6]);
        const std::size_t model_bytes = std::filesystem::file_size(argv[1]);
        // The author loader reads the length-prefixed XGBoost bytes as written by train_xgboost.
        const std::size_t metadata = 3 * sizeof(std::size_t) + model_type.size() + 2 * sizeof(bool)
                                     + sizeof(float) + 2 * BLOOM_METADATA;
        if (!rounds || budget < model_bytes + metadata + 2 * sizeof(uint64_t)) {
            throw std::runtime_error("The budget cannot hold the model and two native Bloom words");
        }
        const auto keys = load_key(argv[4]);
        SandwichedLBF model;
        model.load_trained_ml_model(argv[1], model_type);
        const auto scores = training_scores(model, argv[3], rounds);
        if (keys.empty() || scores.size() <= keys.size()) {
            throw std::runtime_error("Expected member rows followed by training nonmembers");
        }
        const auto words = (budget - model_bytes - metadata) / sizeof(uint64_t);
        const auto chosen = allocate(scores, keys.size(), words);
        NativeBloom front(chosen.front_words * WORD_BITS, 1.0);
        std::unique_ptr<uint64_t[]> front_storage(front.data);
        NativeBloom backup(chosen.backup_words * WORD_BITS, 1.0);
        std::unique_ptr<uint64_t[]> backup_storage(backup.data);
        set_parameters(front, keys.size(), seed);
        set_parameters(backup, chosen.backup_keys, seed + 1);
        for (std::size_t i = 0; i < keys.size(); ++i) {
            const auto hash = str2uint64_hash(keys[i]);
            front.Add(hash);
            if (scores[i] < chosen.threshold) backup.Add(hash);
        }

        std::ifstream trained(argv[1], std::ios::binary);
        std::ofstream out(argv[7], std::ios::binary);
        if (!trained) throw std::runtime_error("Cannot read the trained model");
        out.exceptions(std::ios::badbit | std::ios::failbit);
        auto write = [&](const auto& field) { out.write(reinterpret_cast<const char*>(&field), sizeof(field)); };
        write(model_type.size());
        out.write(model_type.data(), model_type.size());
        write(rounds);
        write(std::size_t{2});
        out << trained.rdbuf();
        write(true);  // Model trained and assembly configured, in author file order.
        write(true);
        write(chosen.threshold);
        front.serialize(out);
        backup.serialize(out);
        out.close();
        const auto used = std::filesystem::file_size(argv[7]);
        if (used != model_bytes + metadata + words * sizeof(uint64_t) || used > budget) {
            throw std::runtime_error("The serialized size disagrees with the native byte budget");
        }
        std::cout << nlohmann::json({{"used_bytes", used}, {"scorer_bytes", model_bytes}, {"metadata_bytes", metadata},
            {"front_bytes", front.SizeInBytes()}, {"backup_bytes", backup.SizeInBytes()}, {"backup_keys", chosen.backup_keys},
            {"threshold_logit", chosen.threshold}, {"training_model_fpr", chosen.model_fpr}, {"estimated_fpr", chosen.estimated_fpr}})
                  .dump() << '\n';
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
