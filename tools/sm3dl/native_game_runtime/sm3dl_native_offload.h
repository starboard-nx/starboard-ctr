#pragma once

// Work taken off the game thread (Switch core 0), each part switchable for
// A/B on the console. Every part leaves the image, the audio and the order
// the guest observes unchanged (tests: sm3dl_native_offload_tests).
//
// Switch: sdmc:/switch/sm3dl/config/offload_<part>; absent = on, "0" = the
// previous code path. Desktop: SM3DL_OFFLOAD=1 turns every part on,
// SM3DL_OFFLOAD_<PART>=0/1 one part (all off by default off the Switch).
//
//  capture: PICA submission capture (inside the guest's GX commands): the
//           draw packet is built where the queue keeps it (one ~11 KiB copy
//           less per draw), texture hashes in one pass over the bytes,
//           geometry hashes only when a savestate asks for them, index
//           ranges remembered with the cached index bytes.
//  plan:    the deferred placeholder is written in place in the accumulator
//           (no ~16 KiB plan moved three times per draw) and closing a guest
//           frame hands the pending vector over instead of moving each plan.
//  perf:    logs/perf.txt lines are written by a service thread (the SD
//           write and file open leave the game thread; the line is the same).
//  actors:  the actor walk for the grass collider bridge (read only by the
//           Vulkan/NRI grass) is skipped on the GL backend.

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstdio>
#include <deque>
#include <fstream>
#include <mutex>
#include <optional>
#include <string>
#include <string_view>
#include <thread>

#include "starboard_title_identity.h"

namespace Sm3dlNativeGame {

struct NativeOffloadOptions {
    bool Capture = false;
    bool Plan = false;
    bool Perf = false;
    bool Actors = false;
};

// "0" (first word) disables, anything else (also empty) enables.
[[nodiscard]] inline bool ParseOffloadSwitch(std::string_view text) {
    size_t begin = 0U;
    while (begin < text.size() &&
           (text[begin] == ' ' || text[begin] == '\t' || text[begin] == '\r' ||
            text[begin] == '\n'))
        ++begin;
    size_t end = begin;
    while (end < text.size() && text[end] != ' ' && text[end] != '\t' &&
           text[end] != '\r' && text[end] != '\n')
        ++end;
    const std::string_view word = text.substr(begin, end - begin);
    return !(word == "0" || word == "off" || word == "false");
}

inline NativeOffloadOptions ReadNativeOffloadOptions() {
    NativeOffloadOptions options;
#if defined(__SWITCH__)
    const auto part = [](const char* name) {
        std::ifstream input(
            StarboardCtr::GetTitleIdentity().SwitchConfigPath(
                std::string("offload_") + name));
        if (!input) return true;
        std::string text;
        std::getline(input, text);
        return ParseOffloadSwitch(text);
    };
#else
    const char* all = std::getenv("SM3DL_OFFLOAD");
    const bool allOn = all != nullptr && ParseOffloadSwitch(all) && std::string_view(all) != "";
    const auto part = [allOn](const char* name) {
        std::string variable = "SM3DL_OFFLOAD_";
        for (const char* c = name; *c != '\0'; ++c)
            variable.push_back(static_cast<char>(*c >= 'a' && *c <= 'z' ? *c - 'a' + 'A' : *c));
        const char* value = std::getenv(variable.c_str());
        return value != nullptr ? ParseOffloadSwitch(value) : allOn;
    };
#endif
    options.Capture = part("capture");
    options.Plan = part("plan");
    options.Perf = part("perf");
    options.Actors = part("actors");
    return options;
}

// The name a log takes when it is set aside: NAME.txt -> NAME.old.txt (the
// start-up rotation in sm3dl_native_game.cpp uses the same names).
inline std::string RotatedLogPath(std::string_view path) {
    if (path.size() >= 4U && path.substr(path.size() - 4U) == ".txt") {
        return std::string(path.substr(0U, path.size() - 4U)) + ".old.txt";
    }
    return std::string(path) + ".old";
}

// Appends lines to one file from a service thread, in submission order.
// Push never waits for the file: it takes a mutex the writer holds only to
// pop (never during the write) and drops the line when the queue is full.
class AsyncLineWriter final {
  public:
    // gatherMs: after the first line of a batch arrives the writer waits up
    // to this long for more (or until the queue is half full) before it
    // opens the file, so a stream of single lines costs one open per
    // gatherMs instead of one per line (on the console's SD card an open,
    // write and close takes about 30 ms and keeps the card busy).
    // rotateBytes (0: never): once the file is larger after a write, it is
    // set aside as RotatedLogPath (replacing the previous one) and the next
    // write starts a new file, so a session of many hours keeps the log at
    // about twice that size on the card (the start-up rotation alone let
    // perf.txt grow by 5-15 MB an hour).
    explicit AsyncLineWriter(std::string path, size_t maxQueued = 32U, uint32_t gatherMs = 0U,
                             uint64_t rotateBytes = 0U)
        : mPath(std::move(path)), mMaxQueued(maxQueued == 0U ? 1U : maxQueued), mGatherMs(gatherMs),
          mRotateBytes(rotateBytes) {}
    ~AsyncLineWriter() { Stop(); }
    AsyncLineWriter(const AsyncLineWriter&) = delete;
    AsyncLineWriter& operator=(const AsyncLineWriter&) = delete;

    // Pre-starts the writer thread during setup so the first live Push() never
    // pays threadCreate latency on the game or render thread.
    void Start() {
        std::lock_guard lock(mMutex);
        if (!mThread.joinable() && !mStopped) {
            mThread = std::thread([this] { Loop(); });
        }
    }

    // False when the line was dropped (queue full).
    bool Push(std::string text) {
        bool notify = false;
        {
            std::lock_guard lock(mMutex);
            if (!mThread.joinable() && !mStopped) {
                mThread = std::thread([this] { Loop(); });
            }
            if (mQueue.size() >= mMaxQueued) {
                ++mDropped;
                return false;
            }
            mQueue.push_back(std::move(text));
            notify = mWaiting;
        }
        if (notify) mReady.notify_one();
        return true;
    }
    // Writes everything queued and joins the thread (idempotent).
    void Stop() {
        {
            std::lock_guard lock(mMutex);
            mStopped = true;
        }
        mReady.notify_all();
        if (mThread.joinable()) mThread.join();
    }
    [[nodiscard]] uint64_t Dropped() const {
        std::lock_guard lock(mMutex);
        return mDropped;
    }
    [[nodiscard]] uint64_t Written() const noexcept {
        return mWritten.load(std::memory_order_relaxed);
    }
    [[nodiscard]] uint64_t Opens() const noexcept {
        return mOpens.load(std::memory_order_relaxed);
    }
    [[nodiscard]] uint64_t Rotations() const noexcept {
        return mRotations.load(std::memory_order_relaxed);
    }
    // Nanoseconds the writer thread spent opening/writing the file.
    [[nodiscard]] uint64_t WriteNanoseconds() const noexcept {
        return mWriteNanoseconds.load(std::memory_order_relaxed);
    }

  private:
    void Loop() {
        std::deque<std::string> batch;
        std::unique_lock lock(mMutex);
        for (;;) {
            if (mQueue.empty()) {
                if (mStopped) return;
                mWaiting = true;
                mReady.wait(lock, [&] { return mStopped || !mQueue.empty(); });
                mWaiting = false;
                continue;
            }
            if (mGatherMs != 0U && !mStopped) {
                mWaiting = true;
                mReady.wait_for(lock, std::chrono::milliseconds(mGatherMs),
                                [&] { return mStopped || mQueue.size() * 2U >= mMaxQueued; });
                mWaiting = false;
            }
            batch.swap(mQueue);
            lock.unlock();
            const auto started = std::chrono::steady_clock::now();
            bool rotate = false;
            {
                std::ofstream output(mPath, std::ios::app | std::ios::binary);
                for (const std::string& text : batch) {
                    output.write(text.data(), static_cast<std::streamsize>(text.size()));
                }
                if (mRotateBytes != 0U && output) {
                    const std::streamoff end = output.tellp();
                    rotate = end > 0 && static_cast<uint64_t>(end) > mRotateBytes;
                }
            }
            if (rotate) {
                // Horizon's FS cannot rename over an existing file: the old one goes first.
                const std::string old = RotatedLogPath(mPath);
                std::remove(old.c_str());
                if (std::rename(mPath.c_str(), old.c_str()) == 0) {
                    mRotations.fetch_add(1U, std::memory_order_relaxed);
                }
            }
            mWriteNanoseconds.fetch_add(
                static_cast<uint64_t>(std::chrono::duration_cast<std::chrono::nanoseconds>(
                                          std::chrono::steady_clock::now() - started)
                                          .count()),
                std::memory_order_relaxed);
            mWritten.fetch_add(batch.size(), std::memory_order_relaxed);
            mOpens.fetch_add(1U, std::memory_order_relaxed);
            batch.clear();
            lock.lock();
        }
    }

    std::string mPath;
    size_t mMaxQueued;
    uint32_t mGatherMs = 0U;
    uint64_t mRotateBytes = 0U;
    mutable std::mutex mMutex;
    std::condition_variable mReady;
    std::deque<std::string> mQueue;
    std::thread mThread;
    bool mWaiting = false;
    bool mStopped = false;
    uint64_t mDropped = 0U;
    std::atomic<uint64_t> mWritten{0};
    std::atomic<uint64_t> mOpens{0};
    std::atomic<uint64_t> mRotations{0};
    std::atomic<uint64_t> mWriteNanoseconds{0};
};

} // namespace Sm3dlNativeGame
