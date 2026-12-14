#include "sm3dl_host_audio_stream.h"

#include <array>
#include <cstdint>
#include <exception>
#include <iostream>
#include <stdexcept>
#include <vector>

void RunNativeFrameRateTests();
void RunNativeA32SceneViewProbeTests();
void RunNativeA32TimingProbeTests();
void RunNativeTemporalEventLedgerTests();

namespace {

void RunHostAudioVolumeTests() {
    using namespace Sm3dlNativeGame;
    const auto require = [](bool cond, const char* msg) {
        if (!cond) {
            throw std::runtime_error(msg);
        }
    };

    SetHostAudioVolumePercent(150);
    require(HostAudioVolumePercent() == 100, "volume clamps above 100");
    SetHostAudioVolumePercent(-20);
    require(HostAudioVolumePercent() == 0, "volume clamps below 0");
    SetHostAudioVolumePercent(50);
    require(HostAudioVolumePercent() == 50, "volume stores valid percent");

    std::array<int16_t, 5> samples{1000, -1000, 32767, -32768, 1};
    auto copy = samples;
    ScaleHostAudioSamples(copy.data(), copy.size(), 100);
    require(copy == samples, "100% volume is bit-identical");

    copy = samples;
    ScaleHostAudioSamples(copy.data(), copy.size(), 50);
    require(copy[0] == 500 && copy[1] == -500 && copy[2] == 16384 && copy[3] == -16384 && copy[4] == 1,
            "50% volume rounds symmetrically without overflow");

    copy = samples;
    ScaleHostAudioSamples(copy.data(), copy.size(), 0);
    for (int16_t s : copy) {
        require(s == 0, "0% volume outputs exact silence");
    }

    // Inline HostAudioStream applies master volume to emitted samples.
    std::vector<int16_t> played;
    HostAudioStream::Options opts;
    opts.InputRate = 48000;
    opts.OutputRate = 48000;
    opts.Thread = false;
    opts.Stretch = false;
    HostAudioStream::Sink sink;
    sink.Buffered = []() -> int32_t { return 2048; };
    sink.Play = [&played](const int16_t* data, size_t count) {
        played.insert(played.end(), data, data + count);
    };
    SetHostAudioVolumePercent(50);
    {
        HostAudioStream stream(opts, std::move(sink));
        std::vector<int16_t> input(2000, 1000);
        stream.Submit(input);
    }
    require(!played.empty(), "HostAudioStream emitted audio samples");
    for (int16_t s : played) {
        require(s == 500, "HostAudioStream scaled emitted samples by 50%");
    }
    SetHostAudioVolumePercent(100);
}

} // namespace

int main() {
    try {
        RunNativeFrameRateTests();
        RunNativeA32SceneViewProbeTests();
        RunNativeA32TimingProbeTests();
        RunNativeTemporalEventLedgerTests();
        RunHostAudioVolumeTests();
        std::cout << "sm3dl native game runtime tests passed\n";
        return 0;
    } catch (const std::exception& ex) {
        std::cerr << "sm3dl native game runtime tests failed: " << ex.what() << '\n';
        return 1;
    }
}
