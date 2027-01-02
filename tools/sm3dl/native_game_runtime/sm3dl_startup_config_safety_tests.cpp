// B46 host tests:
// 1. RunExceptionSelfTest() exercises main + worker thread unwinding, RAII
//    destructor cleanup (_Unwind_Resume), and rethrow (_Unwind_Resume_or_Rethrow).
// 2. Startup configuration file readers (control config, TopScreen UI config,
//    graphics settings persistence, Ship::Config) handle malformed JSON and
//    wrong field types cleanly without throwing exceptions.
#include "sm3dl_exception_selftest.h"
#include "sm3dl_native_control_config.h"

#include "fast/sm3dl/graphics_settings_persistence.h"
#include "ship/config/Config.h"
#include "ship/resource/archive/O2rArchive.h"

#include <nlohmann/json.hpp>
#include <zip.h>

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

namespace {

int gFailures = 0;

void Require(bool condition, const char* what) {
    if (!condition) {
        std::fprintf(stderr, "FAIL: %s\n", what);
        ++gFailures;
    }
}

void WriteFile(const std::filesystem::path& path, const std::string& content) {
    std::ofstream out(path, std::ios::binary | std::ios::trunc);
    out << content;
}

void TestExceptionSelfTest() {
    const auto result = Sm3dlNativeGame::RunExceptionSelfTest();
    Require(result.MainOk, "exception selftest main thread ok");
    Require(result.ThreadOk, "exception selftest worker thread ok");
    Require(result.MainDtors == 2, "exception selftest main dtors == 2");
    Require(result.ThreadDtors == 2, "exception selftest worker dtors == 2");
    Require(result.Passed(), "exception selftest Passed()");
}

void TestControlConfigSafety() {
    const std::string schema(Sm3dlNativeGame::kNativeControlConfigSchema);
    const std::vector<std::string> badInputs{
        "{malformed",
        "[1, 2, 3]",
        "{\"schema\": 42}",
        "{\"schema\": \"" + schema + "\", \"aim\": {\"mouse_degrees_per_pixel\": \"fast\"}}",
        "{\"schema\": \"" + schema + "\", \"aim\": {\"invert_x\": 1}}",
        "{\"schema\": \"" + schema + "\", \"free_camera\": {\"mouse_units_per_pixel\": true}}",
        "{\"schema\": \"" + schema + "\", \"calibration\": {\"controller_guid\": 123}}",
        "{\"schema\": \"" + schema + "\", \"calibration\": {\"controller_serial\": false}}",
        "{\"schema\": \"" + schema + "\", \"controller_touchpad\": {\"index\": \"0\"}}",
    };
    for (const auto& text : badInputs) {
        Sm3dlNativeGame::NativeControlConfig cfg;
        std::string error;
        bool ok = true;
        try {
            ok = Sm3dlNativeGame::ParseNativeControlConfigText(text, &cfg, &error);
        } catch (...) {
            Require(false, "ParseNativeControlConfigText threw on bad input");
            continue;
        }
        Require(!ok && !error.empty(), "ParseNativeControlConfigText rejected bad input with error");
    }

    Sm3dlNativeGame::NativeControlConfig roundTrip;
    std::string serialized;
    std::string error;
    Require(Sm3dlNativeGame::SerializeNativeControlConfigText(
                Sm3dlNativeGame::NativeControlPreset(Sm3dlNativeGame::NativeControlProfile::Controller),
                &serialized, &error),
            "SerializeNativeControlConfigText succeeded");
    Require(Sm3dlNativeGame::ParseNativeControlConfigText(serialized, &roundTrip, &error),
            "ParseNativeControlConfigText round-trip succeeded");
}

void TestGraphicsSettingsSafety() {
    const Fast::Sm3dl::GraphicsSettings defaults{};
    nlohmann::json doc = Fast::Sm3dl::SerializeGraphicsSettings(defaults);
    // Inject wrong scalar types, negative unsigned values, and huge out-of-range numbers.
    if (doc.contains("Presentation") && doc["Presentation"].is_object()) {
        doc["Presentation"]["VSync"] = "not-a-bool";
    }
    if (doc.contains("Output") && doc["Output"].is_object()) {
        doc["Output"]["ResolutionScale"] = "not-a-number";
    }
    if (doc.contains("SchemaVersion")) {
        doc["SchemaVersion"] = -5;
    }
    try {
        const auto loaded = Fast::Sm3dl::DeserializeGraphicsSettings(doc, defaults);
        Require(!loaded.Issues.empty(), "DeserializeGraphicsSettings recorded issues for bad scalar fields");
    } catch (...) {
        Require(false, "DeserializeGraphicsSettings threw on bad scalar fields");
    }
}

void TestShipConfigSafety() {
    const auto root = std::filesystem::temp_directory_path() /
                      ("sm3dl_startup_config_safety_" + std::to_string(std::rand()));
    std::filesystem::create_directories(root);

    const auto missing = root / "missing.json";
    const auto malformed = root / "malformed.json";
    const auto nonObject = root / "array.json";
    const auto valid = root / "valid.json";

    WriteFile(malformed, "{broken");
    WriteFile(nonObject, "[1, 2, 3]");
    WriteFile(valid, "{\"Section\": {\"Key\": 42}}");

    try {
        Ship::Config cfgMissing(missing.string());
        Require(cfgMissing.GetInt("Section.Key", 7) == 7, "Ship::Config missing file returns default");

        Ship::Config cfgMalformed(malformed.string());
        Require(cfgMalformed.GetInt("Section.Key", 8) == 8, "Ship::Config malformed JSON returns default");

        Ship::Config cfgArray(nonObject.string());
        Require(cfgArray.GetInt("Section.Key", 9) == 9, "Ship::Config non-object JSON returns default");

        Ship::Config cfgValid(valid.string());
        Require(cfgValid.GetInt("Section.Key", 0) == 42, "Ship::Config valid JSON reads value");
    } catch (...) {
        Require(false, "Ship::Config threw while loading config file");
    }

    std::error_code ec;
    std::filesystem::remove_all(root, ec);
}

void TestO2rArchiveReadOnlyAndLazyWrite() {
    const auto root = std::filesystem::temp_directory_path() /
                      ("sm3dl_o2r_archive_test_" + std::to_string(std::rand()));
    std::error_code ec;
    std::filesystem::remove_all(root, ec);
    std::filesystem::create_directories(root, ec);
    const auto zipPath = root / "test.o2r";

    // Seed a valid ZIP archive via libzip.
    {
        int err = 0;
        zip_t* z = zip_open(zipPath.string().c_str(), ZIP_CREATE | ZIP_TRUNCATE, &err);
        Require(z != nullptr, "libzip created temporary archive");
        if (z != nullptr) {
            const std::string seed = "hello_o2r";
            zip_source_t* src = zip_source_buffer(z, seed.data(), seed.size(), 0);
            Require(src != nullptr && zip_file_add(z, "seed.txt", src, ZIP_FL_ENC_UTF_8) >= 0,
                    "libzip added seed.txt");
            Require(zip_close(z) == 0, "libzip closed seed archive");
        }
    }

    Ship::O2rArchive archive(zipPath.string());
    Require(archive.Open(), "O2rArchive::Open succeeds with ZIP_RDONLY");

    const auto seedFile = archive.LoadFile("seed.txt");
    Require(seedFile != nullptr && seedFile->IsLoaded && seedFile->Buffer != nullptr &&
                std::string(seedFile->Buffer->begin(), seedFile->Buffer->end()) == "hello_o2r",
            "O2rArchive::LoadFile reads seed entry via pooled read-only handle");

    const std::vector<uint8_t> addedPayload = {'n', 'e', 'w', '_', 'd', 'a', 't', 'a'};
    Require(archive.WriteFile("added/entry.bin", addedPayload),
            "O2rArchive::WriteFile lazily opens ZIP_CREATE and commits entry");

    const auto addedFile = archive.LoadFile("added/entry.bin");
    Require(addedFile != nullptr && addedFile->IsLoaded && addedFile->Buffer != nullptr &&
                addedFile->Buffer->size() == addedPayload.size() &&
                std::equal(addedPayload.begin(), addedPayload.end(),
                           reinterpret_cast<const uint8_t*>(addedFile->Buffer->data())),
            "O2rArchive::LoadFile reads newly written entry");

    const auto seedAfterWrite = archive.LoadFile("seed.txt");
    Require(seedAfterWrite != nullptr && seedAfterWrite->IsLoaded && seedAfterWrite->Buffer != nullptr &&
                std::string(seedAfterWrite->Buffer->begin(), seedAfterWrite->Buffer->end()) == "hello_o2r",
            "O2rArchive::LoadFile still reads original entry after WriteFile");

    Require(archive.Close(), "O2rArchive::Close succeeds cleanly");
    Require(!archive.WriteFile("after_close.bin", addedPayload),
            "O2rArchive::WriteFile rejects writes after Close()");

    std::filesystem::remove_all(root, ec);
}

}  // namespace

int main() {
    TestExceptionSelfTest();
    TestControlConfigSafety();
    TestGraphicsSettingsSafety();
    TestShipConfigSafety();
    TestO2rArchiveReadOnlyAndLazyWrite();
    if (gFailures != 0) {
        std::fprintf(stderr, "%d startup config safety test(s) failed\n", gFailures);
        return 1;
    }
    std::printf("sm3dl_startup_config_safety_tests: all passed\n");
    return 0;
}
