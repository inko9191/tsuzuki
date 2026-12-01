// egemma-engine-test MODEL_DIR DIM: an encode that throws while its compute encoder is open (EGEMMA_TEST_FAULT) leaves
// the engine working: the next call returns what an engine that never failed returns. Run by
// scripts/test_native_safety.py, under the Metal validation layer (which aborts on an encoder left open).
#import <Foundation/Foundation.h>
#include "engine.h"
#include <cmath>
#include <cstdlib>
#include <iostream>
#include <stdexcept>

int main(int argc, char** argv) {
    @autoreleasepool {
        if (argc != 3) { std::cerr << "usage: egemma-engine-test MODEL_DIR DIM\n"; return 2; }
        try {
            const std::string model = argv[1];
            const size_t dim = std::stoul(argv[2]);
            setenv("EGEMMA_TEST_FAULT", "encode_once", 1);
            egemma::Engine faulty(model, "fp32");
            unsetenv("EGEMMA_TEST_FAULT");
            egemma::Engine clean(model, "fp32");
            const int32_t ids[] = {2, 5, 7, 9, 3, 4, 0, 0};
            const int32_t mask[] = {1, 1, 1, 1, 1, 1, 0, 0};
            try {
                faulty.encode(ids, mask, 2, 4, dim);
                std::cerr << "the fault did not happen\n";
                return 1;
            } catch (const std::runtime_error& error) {
                if (std::string(error.what()).find("test fault") == std::string::npos) throw;
            }
            double worst = 0;
            for (int round = 0; round < 3; ++round) {
                auto a = faulty.encode(ids, mask, 2, 4, dim), b = clean.encode(ids, mask, 2, 4, dim);
                if (a.size() != b.size()) { std::cerr << "size mismatch\n"; return 1; }
                for (size_t i = 0; i < a.size(); ++i) worst = std::max(worst, double(std::fabs(a[i] - b[i])));
            }
            std::cout << "{\"ok\": " << (worst < 1e-6 ? "true" : "false") << ", \"max_diff\": " << worst << "}\n";
            return worst < 1e-6 ? 0 : 1;
        } catch (const std::exception& error) {
            std::cerr << "egemma-engine-test: " << error.what() << '\n';
            return 1;
        }
    }
}
