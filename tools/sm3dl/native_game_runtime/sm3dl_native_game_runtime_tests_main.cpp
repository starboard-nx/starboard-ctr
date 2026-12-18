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

    // Menu pause fades smoothly to silence without bumping conceal events, then fades smoothly back in.
    {
        std::vector<int16_t> fadeOutSamples;
        std::vector<int16_t> fadeInSamples;
        bool capturingFadeIn = false;
        int32_t fakeBuffered = 2048;
        HostAudioStream::Options fopts;
        fopts.InputRate = 48000;
        fopts.OutputRate = 48000;
        fopts.TargetFrames = 4096;
        fopts.DeviceFrames = 512;
        fopts.Thread = false;
        fopts.Stretch = true;
        HostAudioStream::Sink fsink;
        fsink.Buffered = [&fakeBuffered]() -> int32_t { return fakeBuffered; };
        fsink.Play = [&](const int16_t* data, size_t count) {
            if (capturingFadeIn) {
                fadeInSamples.insert(fadeInSamples.end(), data, data + count);
            } else {
                fadeOutSamples.insert(fadeOutSamples.end(), data, data + count);
            }
        };
        SetHostAudioMenuPaused(false);
        HostAudioStream stream(fopts, std::move(fsink));
        // Prime stream with steady tone (period 128 frames, DC-free square-ish or constant 10000).
        std::vector<int16_t> tone(4096 * 2, 10000);
        fakeBuffered = 4096;
        stream.Submit(tone);
        fadeOutSamples.clear();

        // Pause menu opens: stream fades down cleanly over ~35 ms (~1680 frames) and then goes idle.
        SetHostAudioMenuPaused(true);
        fakeBuffered = 1024;
        for (int i = 0; i < 30; ++i) {
            stream.Pump();
        }
        const size_t afterFadeOut = fadeOutSamples.size();
        require(afterFadeOut >= 1500U * 2U && afterFadeOut <= 3200U * 2U,
                "menu pause emitted brief smooth fade-out tail");
        require(fadeOutSamples.front() > 9000, "fade-out begins near full amplitude");
        require(fadeOutSamples.back() == 0, "fade-out reaches exact silence");
        // Additional pumps while menu stays open emit nothing and record zero conceal events.
        stream.Pump();
        stream.Pump();
        require(fadeOutSamples.size() == afterFadeOut, "paused stream stops emitting once faded to silence");
        require(stream.GetStats().ConcealEvents == 0U, "menu pause does not count as dropout concealment");

        // Resume: music swells smoothly from 0 back up to 10000 over ~100 ms (~4800 frames).
        capturingFadeIn = true;
        SetHostAudioMenuPaused(false);
        std::vector<int16_t> resumeChunk(8000 * 2, 10000);
        stream.Submit(resumeChunk);
        require(fadeInSamples.size() >= 6000U * 2U, "resume emitted fade-in samples");
        require(fadeInSamples.front() < 500, "fade-in starts gently from near silence");
        require(fadeInSamples.back() == 10000, "fade-in recovers to full amplitude");
        require(stream.GetStats().GameSpeed >= 0.99, "game speed resets cleanly after menu pause");
    }
    SetHostAudioMenuPaused(false);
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
