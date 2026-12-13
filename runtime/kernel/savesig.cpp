// Save-game signatures.
//
// The XDK signs a roamable save file with HMAC-SHA1 under the title's own signature key, which the kernel exports
// as XboxSignatureKey and takes from the XBE certificate (cert +0xC0; +0xD0 for the 16 alternate keys). It is the
// same on every console, so a save moves between consoles, xemu and this runtime; the game refuses one whose
// trailing 20 bytes do not match. Earlier builds left the key zero, so their saves carry a zero-key signature
// and a save from a console fails here. InitSignatureKeys sets the keys; MigrateSaveSignatures re-signs the
// saves an earlier build wrote (the original folder is copied away first).
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <vector>

#include "core/log.h"
#include "kernel/crypto.h"
#include "kernel/kernel.h"

namespace kernel {

namespace fs = std::filesystem;

namespace {

constexpr uint32_t kCertPointer = 0x10118;  // XBE header: address of the certificate
constexpr uint32_t kSigKeyOffset = 0xC0;
constexpr uint32_t kAltKeysOffset = 0xD0;
uint8_t g_key[16] = {};
uint32_t g_title_id = 0;  // the running title: only its saves are migrated
bool g_have_key = false;

bool IsZero(const uint8_t* p, size_t n) {
    for (size_t i = 0; i < n; i++)
        if (p[i]) return false;
    return true;
}

bool ReadAll(const fs::path& p, std::vector<uint8_t>& out) {
    std::ifstream f(p, std::ios::binary);
    if (!f) return false;
    out.assign(std::istreambuf_iterator<char>(f), {});
    return true;
}

bool Matches(const std::vector<uint8_t>& d, const uint8_t* key) {
    uint8_t mac[20];
    crypto::Hmac(key, 16, d.data(), d.size() - 20, nullptr, 0, mac);
    return std::memcmp(mac, d.data() + d.size() - 20, 20) == 0;
}

}  // namespace

void InitSignatureKeys() {
    uint32_t cert = R32(kCertPointer);
    if (!cert) return;
    g_title_id = R32(cert + 8);  // certificate: title id
    std::memcpy(g_key, HostPtr(cert + kSigKeyOffset), 16);
    g_have_key = !IsZero(g_key, 16);
    if (!g_have_key) return;  // an XBE without a key: leave the exports zero as before
    std::memcpy(HostPtr(DataAddress(325)), g_key, 16);
    std::memcpy(HostPtr(DataAddress(354)), HostPtr(cert + kAltKeysOffset), 16 * 16);
}

void MigrateSaveSignatures(const std::string& data_dir) {
    if (!g_have_key) return;
    std::error_code ec;
    fs::path udata = fs::path(data_dir) / "E" / "UDATA";
    if (!fs::is_directory(udata, ec)) return;
    const uint8_t zero[16] = {};
    fs::path backup;
    int fixed = 0, kept = 0;
    char title_dir[16];
    std::snprintf(title_dir, sizeof title_dir, "%08x", g_title_id);
    fs::path title_path = udata / title_dir;  // not other titles' saves
    if (!fs::is_directory(title_path, ec)) return;
    struct { fs::path path; } title{title_path};
    {
        for (fs::directory_iterator it(title.path, ec), end; !ec && it != end; it.increment(ec)) {
            const fs::directory_entry& save = *it;
            if (!save.is_directory(ec)) continue;
            std::vector<fs::path> todo;
            std::vector<std::vector<uint8_t>> data;
            for (fs::directory_iterator fit(save.path(), ec), fend; !ec && fit != fend; fit.increment(ec)) {
                const fs::directory_entry& file = *fit;
                if (!file.is_regular_file(ec)) continue;
                std::vector<uint8_t> d;
                if (!ReadAll(file.path(), d) || d.size() <= 20) continue;
                if (Matches(d, g_key)) { kept++; continue; }
                if (!Matches(d, zero)) continue;
                todo.push_back(file.path());
                data.push_back(std::move(d));
            }
            if (todo.empty()) continue;
            if (backup.empty()) {
                auto t = std::chrono::system_clock::to_time_t(std::chrono::system_clock::now());
                char stamp[32];
                std::strftime(stamp, sizeof stamp, "%Y%m%d-%H%M%S", std::localtime(&t));
                backup = fs::path(data_dir) / "save-backup" / (std::string("zero-key-signatures-") + stamp);
            }
            fs::path dst = backup / title.path.filename() / save.path().filename();
            fs::create_directories(dst, ec);
            fs::copy(save.path(), dst, fs::copy_options::recursive | fs::copy_options::overwrite_existing, ec);
            if (ec) {  // no copy, no change
                LOGE("saves: could not back up %s: %s", save.path().string().c_str(), ec.message().c_str());
                continue;
            }
            for (size_t i = 0; i < todo.size(); i++) {
                auto& d = data[i];
                crypto::Hmac(g_key, 16, d.data(), d.size() - 20, nullptr, 0, d.data() + d.size() - 20);
                fs::path tmp = todo[i];
                tmp += ".tmp";
                bool wrote;
                {
                    std::ofstream o(tmp, std::ios::binary | std::ios::trunc);
                    o.write(reinterpret_cast<const char*>(d.data()), std::streamsize(d.size()));
                    o.close();  // the flush happens here: check it before the save is replaced
                    wrote = !o.fail();
                }
                if (!wrote) {
                    LOGE("saves: could not write %s", tmp.string().c_str());
                    fs::remove(tmp, ec);
                    continue;
                }
                fs::rename(tmp, todo[i], ec);
                if (ec) LOGE("saves: could not replace %s: %s", todo[i].string().c_str(), ec.message().c_str());
                else fixed++;
            }
        }
    }
    if (fixed) LOGR("saves: re-signed %d save file(s) written with the old zero key; originals copied to %s", fixed, backup.string().c_str());
    else LOGI("saves: %d signed save file(s) checked, none to migrate", kept);
}

}  // namespace kernel
