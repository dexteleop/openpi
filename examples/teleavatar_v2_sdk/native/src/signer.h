#pragma once
#include "talite_abi_checks.h"
#include <openssl/evp.h>
#include <memory>
#include <functional>
#include <string>

struct Signer {
    explicit Signer(const std::string& file);
    std::unique_ptr<EVP_PKEY, decltype(&EVP_PKEY_free)> key{nullptr, EVP_PKEY_free};
    uint16_t scheme{};
    void verify_leaf(const std::string& cert) const;
    static int32_t sign(void*, uint16_t, const uint8_t*, size_t, uint8_t*, size_t) noexcept;
};
struct Identity {
    std::string pki, cert, key;
    bool renewed = false;
};
struct CertOptions {
    std::string pki_dir = "pki", cert_path, key_path, login_url, issue_url, hardware_id;
    std::string cert_environment = "TEST", platform_code, username, password;
    int http_timeout_ms = 15000;
    void resolve_defaults();
};
using EnrollFn = void (*)(const CertOptions&);
void enroll_certificates(const CertOptions&);
Identity certificates(CertOptions, bool enroll, EnrollFn issue = enroll_certificates,
                      std::function<bool()> cancelled = {});
void check_ca(const std::string& file);
void check_server_key(const std::string& cert, const std::string& key, const std::string& ca,
                      const std::string& environment);
