#include "signer.h"
#include <openssl/http.h>
#include <openssl/pem.h>
#include <openssl/rsa.h>
#include <openssl/sha.h>
#include <sstream>
#include <iomanip>
#include <openssl/x509v3.h>
#include <sys/file.h>
#include <fcntl.h>
#include <unistd.h>
#include <cstdlib>
#include <filesystem>
#include <stdexcept>
#include <vector>
#include <cstring>
#include <chrono>
#include <thread>
#include <cerrno>

namespace fs = std::filesystem;
namespace {
template <class T, auto D> struct Deleter { void operator()(T* p) const {
    if (p) D(p);
} };
template <class T, auto D> using Ptr = std::unique_ptr<T, Deleter<T, D>>;
auto bio(const std::string& path) {
    Ptr<BIO, BIO_free> b(BIO_new_file(path.c_str(), "rb"));
    if (!b) throw std::runtime_error("Cannot read " + path);
    return b;
}
auto leaf(const std::string& path) {
    auto b = bio(path);
    Ptr<X509, X509_free> x(PEM_read_bio_X509(b.get(), nullptr, nullptr, nullptr));
    if (!x) throw std::runtime_error("Invalid PEM certificate: " + path);
    return x;
}
std::string identity_field(X509* x, const char* oid_text) {
    Ptr<ASN1_OBJECT, ASN1_OBJECT_free> oid(OBJ_txt2obj(oid_text, 1));
    if (!oid) throw std::bad_alloc();
    auto* ext = X509_get_ext(x, X509_get_ext_by_OBJ(x, oid.get(), -1));
    if (!ext) throw std::runtime_error("Missing identity attribute");
    auto* raw = X509_EXTENSION_get_data(ext);
    auto* data = ASN1_STRING_get0_data(raw);
    Ptr<ASN1_UTF8STRING, ASN1_UTF8STRING_free> value(d2i_ASN1_UTF8STRING(nullptr, &data, ASN1_STRING_length(raw)));
    if (!value) throw std::runtime_error("Invalid identity attribute");
    return std::string(reinterpret_cast<const char*>(ASN1_STRING_get0_data(value.get())), ASN1_STRING_length(value.get()));
}

void verify_chain(X509* x, BIO* b, const fs::path& ca, int purpose) {
    Ptr<X509_STORE, X509_STORE_free> store(X509_STORE_new());
    Ptr<X509_STORE_CTX, X509_STORE_CTX_free> ctx(X509_STORE_CTX_new());
    auto cleanup = [](STACK_OF(X509)* s) {
        sk_X509_pop_free(s, X509_free);
    };
    std::unique_ptr<STACK_OF(X509), decltype(cleanup)> chain(sk_X509_new_null(), cleanup);
    if (!chain) throw std::bad_alloc();
    while (auto* raw = PEM_read_bio_X509(b, nullptr, nullptr, nullptr)) {
        Ptr<X509, X509_free> cert(raw);
        if (sk_X509_push(chain.get(), cert.get()) <= 0) throw std::bad_alloc();
        cert.release();
    }
    if (!store || !ctx || !X509_STORE_load_file(store.get(), ca.c_str())
       || !X509_STORE_CTX_init(ctx.get(), store.get(), x, chain.get()) || !X509_STORE_CTX_set_purpose(ctx.get(), purpose) || X509_verify_cert(ctx.get()) != 1)
        throw std::runtime_error("Certificate chain verification failed");
}
talite_cert_options sdk_options(const CertOptions& o) {
    auto value = [](const std::string& s) { return s.empty() ? nullptr : s.c_str(); };
    return {value(o.pki_dir), value(o.cert_path), value(o.key_path), value(o.login_url),
            value(o.issue_url), value(o.hardware_id), value(o.cert_environment), value(o.platform_code),
            value(o.username), value(o.password), o.http_timeout_ms};
}
void validate(const CertOptions& o, const Identity& id) {
    auto opt = o;
    opt.cert_path = id.cert;
    opt.key_path = id.key;
    auto options = sdk_options(opt);
    char error[TALITE_CERT_ERROR_MAX]{};
    if (!talite_cert_inspect(&options, error, sizeof(error))) throw std::runtime_error(error);
    auto b = bio(id.cert);
    Ptr<X509, X509_free> x(PEM_read_bio_X509(b.get(), nullptr, nullptr, nullptr));
    if (!x) throw std::runtime_error("Invalid client certificate");
    if (identity_field(x.get(), "1.3.6.1.4.1.65533.3.1") != o.cert_environment)
        throw std::runtime_error("Certificate environment mismatch");
    const char* hardware_id = o.hardware_id.empty() ? std::getenv("TA2_HARDWARE_ID") : o.hardware_id.c_str();
    if (hardware_id && *hardware_id && identity_field(x.get(), "1.3.6.1.4.1.65533.2") != hardware_id)
        throw std::runtime_error("Certificate hardware identity mismatch");
    verify_chain(x.get(), b.get(), fs::path(o.pki_dir)/"ca.pem", X509_PURPOSE_SSL_CLIENT);
}
bool prod_endpoint(const std::string& url) {
    char* host = nullptr;
    if (url.empty() || !OSSL_HTTP_parse_url(url.c_str(), nullptr, nullptr, &host, nullptr, nullptr,
                                            nullptr, nullptr, nullptr)) return false;
    size_t len = std::strlen(host);
    if (len && host[len-1] == '.') host[--len] = 0;
    bool ok = len && OPENSSL_strcasecmp(host, "idp-test.infra.dexteleop.com") != 0 &&
                     OPENSSL_strcasecmp(host, "nexus-test.infra.dexteleop.com") != 0;
    OPENSSL_free(host);
    return ok;
}
struct FileLock {
    int fd;
    FileLock(const fs::path& file, int timeout_ms, const std::function<bool()>& cancelled)
        :fd(open(file.c_str(), O_CREAT|O_RDWR|O_CLOEXEC, 0600)) {
        if (fd < 0) throw std::runtime_error("Cannot open enrollment lock");
        auto deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(timeout_ms);
        while (flock(fd, LOCK_EX | LOCK_NB)) {
            if ((errno != EWOULDBLOCK && errno != EINTR) || (cancelled && cancelled()) ||
                std::chrono::steady_clock::now() >= deadline) {
                ::close(fd);
                throw std::runtime_error("Enrollment lock unavailable, timed out or cancelled");
            }
            std::this_thread::sleep_for(std::chrono::milliseconds(5));
        }
    }
    ~FileLock() {
        ::close(fd);
    }
};
}
Signer::Signer(const std::string& file) {
    auto b = bio(file);
    key.reset(PEM_read_bio_PrivateKey(b.get(), nullptr, [](char*, int, int, void*) { return 0; }, nullptr));
    if (!key) throw std::runtime_error("Invalid or encrypted signing key");
    if (EVP_PKEY_is_a(key.get(), "RSA")) {
        scheme = TALITE_SIGSCHEME_RSA_PSS_RSAE_SHA256;
        return;
    }
    char group[64] {
        };
    if (EVP_PKEY_get_group_name(key.get(), group, sizeof(group), nullptr) == 1) {
        if (std::strcmp(group, "prime256v1") == 0) scheme = TALITE_SIGSCHEME_ECDSA_SECP256R1_SHA256;
        if (std::strcmp(group, "secp384r1") == 0) scheme = TALITE_SIGSCHEME_ECDSA_SECP384R1_SHA384;
    }
    if (!scheme) throw std::runtime_error("Unsupported signature group");
}
int32_t Signer::sign(void* user, uint16_t s, const uint8_t* msg, size_t len, uint8_t* out, size_t cap) noexcept {
    auto* self = static_cast<Signer*>(user);
    if (!self || self->scheme != s || !msg || !out) return -1;
    Ptr<EVP_MD_CTX, EVP_MD_CTX_free> ctx(EVP_MD_CTX_new());
    auto* md = s == TALITE_SIGSCHEME_ECDSA_SECP384R1_SHA384 ? EVP_sha384() : EVP_sha256();
    EVP_PKEY_CTX* pk = nullptr;
    if (!ctx || EVP_DigestSignInit(ctx.get(), &pk, md, nullptr, self->key.get()) != 1) return -1;
    if (s == TALITE_SIGSCHEME_RSA_PSS_RSAE_SHA256 && (EVP_PKEY_CTX_set_rsa_padding(pk, RSA_PKCS1_PSS_PADDING) != 1
        || EVP_PKEY_CTX_set_rsa_pss_saltlen(pk, -1) != 1 || EVP_PKEY_CTX_set_rsa_mgf1_md(pk, md) != 1)) return -1;
    size_t need = 0;
    if (EVP_DigestSign(ctx.get(), nullptr, &need, msg, len) != 1 || need>cap || need>INT32_MAX) return -1;
    return EVP_DigestSign(ctx.get(), out, &need, msg, len) == 1 ? static_cast<int32_t>(need) : -1;
}
void check_ca(const std::string& f) {
    auto x = leaf(f);
    if (X509_check_ca(x.get()) <= 0) throw std::runtime_error("Invalid CA");
}
void Signer::verify_leaf(const std::string& file) const {
    auto x = leaf(file);
    if (X509_check_private_key(x.get(), key.get()) != 1) throw std::runtime_error("Certificate key mismatch");
    if (X509_cmp_current_time(X509_get0_notBefore(x.get())) >= 0 || X509_cmp_current_time(X509_get0_notAfter(x.get())) <= 0)
        throw std::runtime_error("Certificate validity period");
}
void check_server_key(const std::string& cert, const std::string& key, const std::string& ca,
                      const std::string& environment) {
    Signer(key).verify_leaf(cert);
    auto b = bio(cert);
    Ptr<X509, X509_free> x(PEM_read_bio_X509(b.get(), nullptr, nullptr, nullptr));
    if (!x || !(X509_get_extension_flags(x.get()) & EXFLAG_XKUSAGE) ||
        !(X509_get_extended_key_usage(x.get()) & XKU_SSL_SERVER))
        throw std::runtime_error("Listener requires serverAuth EKU");
    if (identity_field(x.get(), "1.3.6.1.4.1.65533.3.1") != environment)
        throw std::runtime_error("Listener certificate environment mismatch");
    verify_chain(x.get(), b.get(), ca, X509_PURPOSE_SSL_SERVER);
}
void enroll_certificates(const CertOptions& o) {
    auto options = sdk_options(o);
    char error[TALITE_CERT_ERROR_MAX]{};
    if (!talite_cert_ensure_valid(&options, nullptr, error, sizeof(error))) throw std::runtime_error(error);
}
void CertOptions::resolve_defaults() {
    if (pki_dir.empty()) pki_dir = "pki";
    if (cert_environment.empty()) cert_environment = "TEST";
    if (cert_environment != "TEST" && cert_environment != "PROD") throw std::runtime_error("Invalid PKI environment");
}
Identity certificates(CertOptions o, bool enroll, EnrollFn issue, std::function<bool()> cancelled) {
    o.resolve_defaults();
    auto root = fs::absolute(o.pki_dir);
    check_ca(root/"ca.pem");
    auto resolve = [&](const std::string& p, const char* fallback) { return p.empty()?root/fallback:fs::absolute(p); };
    Identity source{root, resolve(o.cert_path, "cert.pem"), resolve(o.key_path, "key.pem")};
    // Keep explicit caller paths authoritative. The open-source SDK opens pki/cert.pem.
    auto active = root/"joint-current";
    if (!o.cert_path.empty() || !o.key_path.empty()) {
        const std::string paths = source.cert+'\0'+source.key;
        unsigned char digest[SHA256_DIGEST_LENGTH];
        SHA256(reinterpret_cast<const unsigned char*>(paths.data()), paths.size(), digest);
        std::ostringstream suffix;
        for (auto ch : digest) suffix<<std::hex<<std::setw(2)<<std::setfill('0')<<unsigned(ch);
        active += ("-"+suffix.str());
    }
    auto selected = [&] {
        if (!fs::exists(active)) return source;
        auto dir = fs::canonical(active);
        return Identity{dir, dir/"cert.pem", dir/"key.pem"};
    };
    if (!enroll) {
        auto id = selected();
        validate(o, id);
        return id;
    }
    if (o.http_timeout_ms <= 0) throw std::runtime_error("Invalid HTTP timeout");
    if (o.cert_environment == "PROD" && (!prod_endpoint(o.login_url) || !prod_endpoint(o.issue_url)))
        throw std::runtime_error("Explicit PROD enrollment endpoints required");
    FileLock lock(root/".joint-enroll.lock", o.http_timeout_ms, cancelled);
    if (cancelled && cancelled()) throw std::runtime_error("Enrollment cancelled");
    source = selected();
    try {
        validate(o, source);
        return source;
    } catch (const std::runtime_error& e) {
        auto present = [](const char* n) { auto* v = std::getenv(n); return v && *v; };
        if (!present("TA2_ACCESS_TOKEN") && ((o.username.empty() && !present("TA2_USERNAME")) ||
                                             (o.password.empty() && !present("TA2_PASSWORD"))))
            throw std::runtime_error(std::string(e.what()) + ". Noninteractive enrollment requires credentials");
    }
    std::string pattern = (root/".joint-identity-XXXXXX").string();
    if (!mkdtemp(pattern.data())) throw std::runtime_error("Cannot stage identity");
    fs::path dir = pattern;
    try {
        Identity staged{dir, dir/"cert.pem", dir/"key.pem", true};
        fs::copy_file(root/"ca.pem", dir/"ca.pem");
        o.cert_path = staged.cert;
        o.key_path = staged.key;
        o.pki_dir = dir;
        if (cancelled && cancelled()) throw std::runtime_error("Enrollment cancelled");
        issue(o);
        validate(o, staged);
        if (cancelled && cancelled()) throw std::runtime_error("Enrollment cancelled");
        auto tmp = root/".joint-current.tmp";
        fs::remove(tmp);
        fs::create_directory_symlink(dir.filename(), tmp);
        fs::rename(tmp, active);
        return staged;
    } catch (...) {
        fs::remove_all(dir);
        throw;
    }
}
