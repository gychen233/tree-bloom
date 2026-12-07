#include <algorithm>
#include <chrono>
#include <cstdint>
#include <iostream>
#include <string>
#include <vector>

#include "utils/utils.h"
#include "str2uint64_hash.h"

#if METHOD == 1
#include "bloom/bloom.h"
using NativeFilter = Bloom;
#elif METHOD == 2
#include "sandwichedlbf/sandwichedlbf.h"
using NativeFilter = SandwichedLBF;
#elif METHOD == 3
#include "clbf/clbf.h"
using NativeFilter = CLBF;
#else
#error Unsupported METHOD
#endif

int main(int argc, char** argv) {
    if (argc != 4) {
        std::cerr << "usage: native_single MODEL KEYS FEATURES\n";
        return 1;
    }
    NativeFilter filter;
    filter.load_model(argv[1]);
    const auto keys = load_key(argv[2]);
    std::vector<uint64_t> hashed_keys;
    hashed_keys.reserve(keys.size());
    for (const auto& key : keys) {
        hashed_keys.push_back(str2uint64_hash(key));
    }
    if (keys.empty()) {
        return 2;
    }

#if METHOD == 1
    auto query_batch = [&](const std::vector<uint64_t>& keys) { return filter.contains_all(keys); };
    const auto author_batch = query_batch(hashed_keys);
#else
    const auto features = load_data(argv[3]);
    if (keys.size() != features.size()) {
        return 2;
    }
    std::vector<std::vector<std::vector<float>>> one_row;
    one_row.reserve(features.size());
    for (const auto& row : features) {
        one_row.push_back({row});
    }
    auto query_batch = [&](const std::vector<std::vector<float>>& rows, const std::vector<uint64_t>& keys) {
        return filter.contains_all(rows, keys);
    };
    const auto author_batch = query_batch(features, hashed_keys);
#endif

    std::vector<uint64_t> one_key(1);
    auto query_online = [&](std::size_t index) {
        one_key[0] = str2uint64_hash(keys[index]);
        // The author-defined scalar entry points throw; call the original API with one query.
#if METHOD == 1
        return query_batch(one_key).front();
#else
        return query_batch(one_row[index], one_key).front();
#endif
    };

    std::size_t accepted = 0;
    for (std::size_t i = 0; i < keys.size(); ++i) {
        const auto actual = query_online(i);
        if (actual != author_batch[i]) {
            std::cerr << "Author batch and single-query results differ at index " << i << "\n";
            return 3;
        }
        accepted += actual == bloomfilter::Status::Ok;
    }

    std::vector<double> results;
    for (int repeat = 0; repeat < 9; ++repeat) {
        const auto start = std::chrono::steady_clock::now();
        std::size_t checksum = 0;
        for (std::size_t i = 0; i < keys.size(); ++i) {
            checksum += query_online(i) == bloomfilter::Status::Ok;
        }
        const auto end = std::chrono::steady_clock::now();
        if (checksum != accepted) {
            return 4;
        }
        results.push_back(std::chrono::duration<double, std::nano>(end - start).count() / keys.size());
    }
    auto sorted = results;
    std::sort(sorted.begin(), sorted.end());
    std::cout << "{\"query_ns\":" << sorted[sorted.size() / 2]
              << ",\"query_sample\":" << keys.size() << ",\"query_accepted\":" << accepted
              << ",\"query_round_ns\":[";
    for (std::size_t i = 0; i < results.size(); ++i) {
        if (i) {
            std::cout << ',';
        }
        std::cout << results[i];
    }
    std::cout << "]}\n";
}
