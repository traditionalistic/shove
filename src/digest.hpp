#pragma once

#include "model.hpp"

#ifdef __APPLE__
#include <CommonCrypto/CommonDigest.h>
#else
#include <openssl/evp.h>
#endif

namespace shove {

using Hash = std::array<Byte, 32>;

class Digest {
#ifdef __APPLE__
    CC_SHA256_CTX state;
#else
    std::unique_ptr<EVP_MD_CTX, decltype(&EVP_MD_CTX_free)> state{EVP_MD_CTX_new(), EVP_MD_CTX_free};
#endif

public:
    Digest() {
#ifdef __APPLE__
        CC_SHA256_Init(&state);
#else
        if (!state || !EVP_DigestInit_ex(state.get(), EVP_sha256(), nullptr))
            throw std::runtime_error("cannot initialize SHA-256");
#endif
    }

    void update(View chunk) {
#ifdef __APPLE__
        CC_SHA256_Update(&state, chunk.data(), CC_LONG(chunk.size()));
#else
        if (!EVP_DigestUpdate(state.get(), chunk.data(), chunk.size()))
            throw std::runtime_error("SHA-256 update failed");
#endif
    }

    Hash finish() {
        Hash result;
#ifdef __APPLE__
        CC_SHA256_Final(result.data(), &state);
#else
        if (!EVP_DigestFinal_ex(state.get(), result.data(), nullptr))
            throw std::runtime_error("SHA-256 finalization failed");
#endif
        return result;
    }
};

} // namespace shove
