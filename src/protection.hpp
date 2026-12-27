#pragma once

#include "model.hpp"

#ifdef SHOVE_PASSWORDS
#include <sodium.h>
#ifdef SHOVE_LIBBSD
#include <bsd/readpassphrase.h>
#else
#include <readpassphrase.h>
#endif
#include <cerrno>
#include <cstring>
#include <istream>
#include <string>
#include <system_error>
#include <type_traits>
#include <unistd.h>
#endif

namespace shove::protection {

enum class Password { none, prompt, stdin_line };
constexpr std::array<Byte, 4> magic{'S', 'H', 'E', '1'};

#ifdef SHOVE_PASSWORDS

// SHE1 fixes the KDF cost and record size so input cannot raise resource limits.
constexpr std::size_t record_size = 256u << 10;
constexpr std::size_t overhead = crypto_secretstream_xchacha20poly1305_ABYTES;
constexpr std::size_t max_password = 512;

// sodium_free wipes the allocation on every exit, including exceptions.
template<class T>
using Secret = std::unique_ptr<T, decltype(&sodium_free)>;

template<class T>
inline Secret<T> secret() {
    static_assert(std::is_trivial_v<T> && alignof(T) == 1);
    if (sodium_init() < 0) throw std::runtime_error("cannot initialize libsodium");
    auto storage = static_cast<T*>(sodium_malloc(sizeof(T)));
    if (!storage) throw std::bad_alloc();
    return Secret<T>(std::construct_at(storage), sodium_free);
}

using Passphrase = std::array<char, max_password + 2>;
using Key = std::array<Byte, crypto_secretstream_xchacha20poly1305_KEYBYTES>;
using State = crypto_secretstream_xchacha20poly1305_state;

inline std::size_t read_password(Passphrase& text, Password source, const char* prompt) {
    std::size_t n = 0;
    if (source == Password::stdin_line) {
        if (::isatty(STDIN_FILENO))
            throw std::runtime_error(
                "--password-stdin requires redirected input, use --password for a terminal");
        // Avoid retaining a second copy in a buffered input stream.
        while (n < text.size()) {
            auto count = ::read(STDIN_FILENO, &text[n], 1);
            if (count < 0 && errno == EINTR) continue;
            if (count < 0) throw std::system_error(errno, std::generic_category(), "reading password");
            if (!count) break;
            if (text[n] == '\n') {
                if (n && text[n - 1] == '\r') --n;
                break;
            }
            if (text[n] == '\0') throw std::runtime_error("invalid password character");
            ++n;
        }
    } else {
        // readpassphrase appends a NUL and silently discards excess input.
        // Reserve one extra byte and detect embedded NULs before the terminator.
        text.fill(1);
        if (!::isatty(STDIN_FILENO) ||
            !::readpassphrase(prompt, text.data(), text.size(), RPP_ECHO_OFF | RPP_REQUIRE_TTY))
            throw std::runtime_error("password required, use --password-stdin without a terminal");
        n = std::strlen(text.data());
        if (std::memchr(text.data() + n + 1, '\0', text.size() - n - 1))
            throw std::runtime_error("invalid password character");
    }
    if (!n) throw std::runtime_error("empty password");
    if (n > max_password)
        throw std::runtime_error("password too long (maximum " + std::to_string(max_password) +
                                 " bytes)");
    if (std::memchr(text.data(), '\r', n)) throw std::runtime_error("invalid password character");
    return n;
}

inline Secret<Key> derive(Password source, const Byte* salt, bool creating) {
    auto pass = secret<Passphrase>();
    auto n = read_password(*pass, source, creating ? "New password: " : "Password: ");
    if (creating && source == Password::prompt) {
        auto check = secret<Passphrase>();
        auto m = read_password(*check, source, "Confirm password: ");
        if (n != m || sodium_memcmp(pass->data(), check->data(), n) != 0)
            throw std::runtime_error("passwords do not match");
    }
    auto key = secret<Key>();
    if (crypto_pwhash(key->data(), key->size(), pass->data(), n, salt, 3, 64u << 20,
                      crypto_pwhash_ALG_ARGON2ID13) != 0)
        throw std::runtime_error("cannot derive encryption key");
    return key;
}

[[noreturn]] inline void invalid() {
    throw std::runtime_error("wrong password or damaged encrypted archive");
}

// Each record authenticates the full public header. The inner header stays encrypted.
class Stream {
protected:
    static constexpr auto salt_offset = magic.size();
    static constexpr auto nonce_offset = salt_offset + crypto_pwhash_SALTBYTES;
    std::array<Byte, nonce_offset + crypto_secretstream_xchacha20poly1305_HEADERBYTES> header;
    Secret<State> state = secret<State>();
    std::array<Byte, record_size> plain;
    std::array<Byte, record_size + overhead> cipher;

    Stream() { std::copy(magic.begin(), magic.end(), header.begin()); }
    ~Stream() { sodium_memzero(plain.data(), plain.size()); }

    void initialize(Password source, bool creating) {
        auto salt = header.data() + salt_offset;
        auto nonce = header.data() + nonce_offset;
        if (creating) randombytes_buf(salt, crypto_pwhash_SALTBYTES);
        auto key = derive(source, salt, creating);
        if (creating) {
            if (crypto_secretstream_xchacha20poly1305_init_push(state.get(), nonce, key->data()) != 0)
                throw std::runtime_error("cannot initialize encryption");
        } else if (crypto_secretstream_xchacha20poly1305_init_pull(state.get(), nonce, key->data()) !=
                   0) {
            invalid();
        }
    }
};

class Writer : private Stream {
    std::size_t used = 0;

    View seal(Byte tag) {
        if (crypto_secretstream_xchacha20poly1305_push(state.get(), cipher.data(), nullptr,
                                                       plain.data(), used, header.data(), header.size(),
                                                       tag) != 0)
            throw std::runtime_error("archive encryption failed");
        auto sealed = View(cipher).first(used + overhead);
        used = 0;
        return sealed;
    }

public:
    explicit Writer(Password source) { initialize(source, true); }

    View prefix() const { return header; }

    void write(View data, auto emit) {
        // A full record can still be the last one and need TAG_FINAL.
        while (!data.empty()) {
            if (used == record_size) emit(seal(crypto_secretstream_xchacha20poly1305_TAG_MESSAGE));
            auto n = std::min(record_size - used, data.size());
            std::memcpy(plain.data() + used, data.data(), n);
            data = data.subspan(n);
            used += n;
        }
    }

    View finish() { return seal(crypto_secretstream_xchacha20poly1305_TAG_FINAL); }
};

class Reader : private Stream {
    std::uint64_t left;
    View ready;

    void fill(std::istream& file) {
        auto n = std::min<std::uint64_t>(left, record_size);
        if (!n || !file.read(reinterpret_cast<char*>(cipher.data()), n + overhead)) invalid();
        Byte tag;
        if (crypto_secretstream_xchacha20poly1305_pull(state.get(), plain.data(), nullptr, &tag,
                                                       cipher.data(), n + overhead, header.data(),
                                                       header.size()) != 0)
            invalid();
        left -= n;
        if (tag != (left ? crypto_secretstream_xchacha20poly1305_TAG_MESSAGE
                         : crypto_secretstream_xchacha20poly1305_TAG_FINAL))
            invalid();
        ready = View(plain).first(n);
    }

public:
    // The caller has already consumed and checked the magic.
    Reader(Password source, std::istream& file, std::uint64_t size) {
        if (size <= header.size() + overhead) invalid();
        auto body = size - header.size();
        auto tail = body % cipher.size();
        if (tail && tail <= overhead) invalid();
        auto records = body / cipher.size() + (tail != 0);
        left = body - records * overhead;
        if (!file.read(reinterpret_cast<char*>(header.data() + magic.size()),
                       header.size() - magic.size()))
            invalid();
        initialize(source, false);
    }

    std::uint64_t remaining() const { return left + ready.size(); }

    void read(std::istream& file, std::span<Byte> out) {
        while (!out.empty()) {
            if (ready.empty()) fill(file);
            auto n = std::min(ready.size(), out.size());
            std::memcpy(out.data(), ready.data(), n);
            ready = ready.subspan(n);
            out = out.subspan(n);
        }
    }
};

#else

[[noreturn]] inline void unavailable() {
    throw std::runtime_error("password protection unavailable in this build");
}

#endif

} // namespace shove::protection
