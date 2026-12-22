#include "sm3dl_host_audio_stream.h"
#include "starboard_ui_sfx.h"

#include <array>
#include <cmath>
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

void RunSwitchAudioCadenceHeadroomTests() {
    using namespace Sm3dlNativeGame;
    const auto require = [](bool cond, const char* msg) {
        if (!cond) {
            throw std::runtime_error(msg);
        }
    };

    // Simulate Switch 48 kHz SDL audio (1024-frame atomic pulls every 21.333 ms)
    // beating against 60 Hz 3DS DSP submits (32728 Hz, ~545.47 frames every 16.667 ms)
    // plus 4 ms audio-worker polls. At the default 2560-frame target, steady 60 FPS
    // playback and brief <=35 ms hitches must never trigger false concealments or WSOLA edits.
    auto simulate = [&](int32_t targetFrames, bool injectShortHitch, bool injectLongStall) {
        double nowSec = 0.0;
        int32_t deviceQueued = targetFrames;
        HostAudioStream::Options opts;
        opts.InputRate = 32728;
        opts.OutputRate = 48000;
        opts.TargetFrames = targetFrames;
        opts.DeviceFrames = 1024;
        opts.Thread = false;
        opts.Stretch = true;
        opts.Clock = [&nowSec]() -> double { return nowSec; };

        HostAudioStream::Sink sink;
        sink.Buffered = [&deviceQueued]() -> int32_t { return deviceQueued; };
        sink.Play = [&deviceQueued](const int16_t*, size_t sampleCount) {
            deviceQueued += static_cast<int32_t>(sampleCount / 2U);
        };

        SetHostAudioTargetFramesOverride(0);
        SetHostAudioMenuPaused(false);
        SetHostAudioVolumePercent(100);
        HostAudioStream stream(opts, std::move(sink));

        // Deterministic periodic stereo waveform (period 80 frames) so WSOLA has clean pitch.
        auto makeChunk = [](size_t frames, size_t startPhase) {
            std::vector<int16_t> buf(frames * 2U);
            for (size_t i = 0; i < frames; ++i) {
                const size_t p = (startPhase + i) % 80U;
                const int16_t v = (p < 40U) ? 8000 : -8000;
                buf[i * 2U] = v;
                buf[i * 2U + 1U] = v;
            }
            return buf;
        };

        // Prime the stream with one initial chunk.
        size_t phase = 0U;
        stream.Submit(makeChunk(640U, phase));
        phase += 640U;

        const double sdlPeriod = 1024.0 / 48000.0;
        const double gamePeriod = 1.0 / 60.0;
        const double pollPeriod = 0.004;
        double nextSdl = sdlPeriod;
        double nextGame = gamePeriod;
        double nextPoll = pollPeriod;
        double fracInput = 0.0;
        bool hitchDone = false;
        bool stallDone = false;

        for (int step = 0; step < 3000; ++step) {
            const double nextEvent = std::min({nextSdl, nextGame, nextPoll});
            nowSec = nextEvent;
            if (nextEvent == nextSdl) {
                deviceQueued = std::max(0, deviceQueued - 1024);
                nextSdl += sdlPeriod;
            } else if (nextEvent == nextGame) {
                const double exactFrames = 32728.0 / 60.0 + fracInput;
                const size_t frames = static_cast<size_t>(exactFrames);
                fracInput = exactFrames - static_cast<double>(frames);
                stream.Submit(makeChunk(frames, phase));
                phase += frames;
                if (injectShortHitch && !hitchDone && nowSec >= 3.0) {
                    hitchDone = true;
                    nextGame += 0.035; // 35 ms single-frame hitch
                } else if (injectLongStall && !stallDone && nowSec >= 3.0) {
                    stallDone = true;
                    nextGame += 0.160; // 160 ms genuine stall
                } else {
                    nextGame += gamePeriod;
                }
            } else {
                stream.Pump();
                nextPoll += pollPeriod;
            }
        }
        return stream.GetStats();
    };

    const auto steady2880 = simulate(2880, false, false);
    require(steady2880.ConcealEvents == 0U && steady2880.ConcealedFrames == 0U,
            "2880-frame Switch target must have 0 concealments at steady 60 FPS");
    require(steady2880.InsertedFrames == 0U && steady2880.RemovedFrames == 0U,
            "2880-frame Switch target must perform 0 WSOLA edits at steady 60 FPS");
    require(steady2880.DeviceStarvations == 0U,
            "2880-frame Switch target must have 0 device starvations at steady 60 FPS");

    const auto hitch2880 = simulate(2880, true, false);
    require(hitch2880.ConcealEvents == 0U && hitch2880.DeviceStarvations == 0U,
            "2880-frame Switch target must absorb a 35 ms hitch with 0 concealments and 0 starvations");

    const auto stall2880 = simulate(2880, false, true);
    require(stall2880.ConcealEvents >= 1U && stall2880.DeviceStarvations == 0U,
            "2880-frame Switch target must conceal a 160 ms stall cleanly without starving the device");

    const auto steady1920 = simulate(1920, false, false);
    require(steady1920.DeviceStarvations == 0U && steady1920.ConcealEvents == 0U,
            "1920-frame Shortest Switch target must hold steady 60 FPS without concealment loops");
}

void RunUiSfxAndMenuPauseKeepAliveTests() {
    using namespace Sm3dlNativeGame;
    const auto require = [](bool cond, const char* msg) {
        if (!cond) {
            throw std::runtime_error(msg);
        }
    };

    // 1. Pure UiSfxMixer: every event produces bounded, non-silent stereo audio
    //    that decays back to inactive, and 0% master or 0% SFX is exact silence.
    {
        StarboardCtr::UiSfxMixer mixer;
        require(!mixer.Active(), "fresh UiSfxMixer starts inactive");
        const std::array<StarboardCtr::UiSfxEvent, 8> allEvents{{
            StarboardCtr::UiSfxEvent::Open,
            StarboardCtr::UiSfxEvent::Close,
            StarboardCtr::UiSfxEvent::Cursor,
            StarboardCtr::UiSfxEvent::Tab,
            StarboardCtr::UiSfxEvent::Confirm,
            StarboardCtr::UiSfxEvent::Cancel,
            StarboardCtr::UiSfxEvent::Equip,
            StarboardCtr::UiSfxEvent::Tick,
        }};
        for (const auto ev : allEvents) {
            mixer.Clear();
            mixer.Trigger(ev);
            require(mixer.Active(), "triggered UI SFX event becomes active");
            std::vector<int16_t> buf(12000U * 2U, 0);
            mixer.Mix(buf.data(), 12000U, 48000U, 100, 100);
            int32_t peak = 0;
            for (int16_t s : buf) {
                peak = std::max<int32_t>(peak, std::abs(static_cast<int32_t>(s)));
            }
            require(peak >= 1200 && peak <= 24000, "UI SFX peak stays audible and comfortably below clipping");
            require(!mixer.Active(), "UI SFX event completes cleanly within 250 ms");
        }

        // 0% SFX or 0% Master produces exact digital silence.
        mixer.Clear();
        mixer.Trigger(StarboardCtr::UiSfxEvent::Confirm);
        std::vector<int16_t> silent(4800U * 2U, 0);
        mixer.Mix(silent.data(), 4800U, 48000U, 100, 0);
        for (int16_t s : silent) {
            require(s == 0, "0% SFX volume produces exact silence");
        }
        mixer.Clear();
        mixer.Trigger(StarboardCtr::UiSfxEvent::Open);
        mixer.Mix(silent.data(), 4800U, 48000U, 0, 100);
        for (int16_t s : silent) {
            require(s == 0, "0% Master volume produces exact silence");
        }
    }

    // 2. HostAudioStream with KeepAliveOnMenuPause keeps queue alive during
    //    interactive pause for immediate UI SFX, while SetHostAudioSuspended(true)
    //    clears UI SFX and stops feeding the sink so blocking OS applets drain to 0.
    {
        StarboardCtr::ClearUiSfx();
        SetHostAudioVolumePercent(100);
        SetHostAudioSfxVolumePercent(100);
        SetHostAudioSuspended(false);
        SetHostAudioMenuPaused(false);

        int32_t fakeBuffered = 2880;
        std::vector<int16_t> played;
        HostAudioStream::Options opts;
        opts.InputRate = 48000;
        opts.OutputRate = 48000;
        opts.TargetFrames = 2880;
        opts.DeviceFrames = 512;
        opts.Thread = false;
        opts.Stretch = true;
        opts.KeepAliveOnMenuPause = true;

        HostAudioStream::Sink sink;
        sink.Buffered = [&fakeBuffered]() -> int32_t { return fakeBuffered; };
        sink.Play = [&played, &fakeBuffered](const int16_t* data, size_t count) {
            played.insert(played.end(), data, data + count);
            fakeBuffered += static_cast<int32_t>(count / 2U);
        };

        HostAudioStream stream(opts, std::move(sink));
        std::vector<int16_t> tone(2048U * 2U, 6000);
        stream.Submit(tone);
        played.clear();

        // Enter interactive menu pause + trigger Open chime.
        SetHostAudioMenuPaused(true);
        StarboardCtr::TriggerUiSfx(StarboardCtr::UiSfxEvent::Open);
        fakeBuffered = 1024;
        for (int i = 0; i < 6; ++i) {
            stream.Pump();
        }
        played.clear();

        // Once faded out, simulate device draining below pauseFloor and trigger Cursor.
        fakeBuffered = 512;
        StarboardCtr::TriggerUiSfx(StarboardCtr::UiSfxEvent::Cursor);
        stream.Pump();
        require(!played.empty(), "KeepAliveOnMenuPause emits audio while interactively paused");
        int32_t peak = 0;
        for (int16_t s : played) {
            peak = std::max<int32_t>(peak, std::abs(static_cast<int32_t>(s)));
        }
        require(peak >= 800, "interactive pause keepalive mixes triggered UI SFX audibly");

        // Hard OS suspend clears UI SFX and emits nothing so device drains to 0.
        played.clear();
        fakeBuffered = 0;
        StarboardCtr::TriggerUiSfx(StarboardCtr::UiSfxEvent::Confirm);
        SetHostAudioSuspended(true);
        require(!StarboardCtr::HasActiveUiSfx(), "SetHostAudioSuspended(true) clears pending UI SFX");
        stream.Pump();
        stream.Pump();
        require(played.empty(), "hard audio suspend emits zero samples so OS applets drain to 0");

        SetHostAudioSuspended(false);
        SetHostAudioMenuPaused(false);
        StarboardCtr::ClearUiSfx();
    }
}

} // namespace

int main() {
    try {
        RunNativeFrameRateTests();
        RunNativeA32SceneViewProbeTests();
        RunNativeA32TimingProbeTests();
        RunNativeTemporalEventLedgerTests();
        RunHostAudioVolumeTests();
        RunSwitchAudioCadenceHeadroomTests();
        RunUiSfxAndMenuPauseKeepAliveTests();
        std::cout << "sm3dl native game runtime tests passed\n";
        return 0;
    } catch (const std::exception& ex) {
        std::cerr << "sm3dl native game runtime tests failed: " << ex.what() << '\n';
        return 1;
    }
}
