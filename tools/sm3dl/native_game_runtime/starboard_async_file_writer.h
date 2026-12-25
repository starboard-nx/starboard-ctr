#pragma once

#include <condition_variable>
#include <cstdio>
#include <deque>
#include <fstream>
#include <mutex>
#include <optional>
#include <string>
#include <thread>
#include <utility>

namespace StarboardCtr {

// Persistent, joinable background writer for small setting/flag files.
// Coalesces repeated updates to the same path so rapid UI toggles never stall
// Core 0 on Switch FAT32 SD writes (50-90 ms per synchronous open/unlink),
// never detaches threads (libnx-safe), and drains all queued writes on
// Shutdown() or FlushIfPending().
class CoalescingAsyncFileWriter {
  public:
    CoalescingAsyncFileWriter() = default;
    CoalescingAsyncFileWriter(const CoalescingAsyncFileWriter&) = delete;
    CoalescingAsyncFileWriter& operator=(const CoalescingAsyncFileWriter&) = delete;

    ~CoalescingAsyncFileWriter() { Shutdown(); }

    void Enqueue(std::string path, std::optional<std::string> text) {
        if (path.empty()) {
            return;
        }
        bool writeSync = false;
        {
            std::lock_guard<std::mutex> lock(mMutex);
            if (mShutdown) {
                writeSync = true;
            } else {
                bool coalesced = false;
                for (auto& entry : mQueue) {
                    if (entry.Path == path) {
                        entry.Text = std::move(text);
                        coalesced = true;
                        break;
                    }
                }
                if (!coalesced) {
                    mQueue.push_back(Entry{std::move(path), std::move(text)});
                }
                if (!mWorker.joinable()) {
                    mStopRequested = false;
                    mWorker = std::thread([this]() { WorkerLoop(); });
                }
            }
        }
        if (writeSync) {
            WriteDirect(path, text);
            return;
        }
        mCv.notify_one();
    }

    // Waits only when `path` is currently queued or mid-write, keeping reads
    // sequentially consistent with prior Enqueue() calls without stalling on
    // unrelated paths.
    void FlushIfPending(const std::string& path) {
        if (path.empty()) {
            return;
        }
        std::unique_lock<std::mutex> lock(mMutex);
        mDoneCv.wait(lock, [&]() { return !IsPendingLocked(path); });
    }

    void Flush() {
        std::unique_lock<std::mutex> lock(mMutex);
        mDoneCv.wait(lock, [&]() { return mQueue.empty() && !mWriting; });
    }

    void Shutdown() {
        std::thread workerToJoin;
        {
            std::lock_guard<std::mutex> lock(mMutex);
            mShutdown = true;
            mStopRequested = true;
            workerToJoin = std::move(mWorker);
        }
        mCv.notify_all();
        if (workerToJoin.joinable()) {
            workerToJoin.join();
        }
        std::lock_guard<std::mutex> lock(mMutex);
        mDoneCv.notify_all();
    }

    [[nodiscard]] uint64_t CompletedWriteCount() const {
        std::lock_guard<std::mutex> lock(mMutex);
        return mCompletedWrites;
    }

  private:
    struct Entry {
        std::string Path;
        std::optional<std::string> Text;
    };

    static void WriteDirect(const std::string& path, const std::optional<std::string>& text) {
        if (text.has_value()) {
            std::ofstream out(path, std::ios::binary | std::ios::trunc);
            out << *text;
        } else {
            std::remove(path.c_str());
        }
    }

    bool IsPendingLocked(const std::string& path) const {
        if (mWriting && mActivePath == path) {
            return true;
        }
        for (const auto& entry : mQueue) {
            if (entry.Path == path) {
                return true;
            }
        }
        return false;
    }

    void WorkerLoop() {
        for (;;) {
            Entry next;
            {
                std::unique_lock<std::mutex> lock(mMutex);
                mCv.wait(lock, [&]() { return !mQueue.empty() || mStopRequested; });
                if (mQueue.empty()) {
                    if (mStopRequested) {
                        break;
                    }
                    continue;
                }
                next = std::move(mQueue.front());
                mQueue.pop_front();
                mWriting = true;
                mActivePath = next.Path;
            }
            WriteDirect(next.Path, next.Text);
            {
                std::lock_guard<std::mutex> lock(mMutex);
                mWriting = false;
                mActivePath.clear();
                ++mCompletedWrites;
            }
            mDoneCv.notify_all();
        }
    }

    mutable std::mutex mMutex;
    std::condition_variable mCv;
    std::condition_variable mDoneCv;
    std::deque<Entry> mQueue;
    std::string mActivePath;
    bool mWriting = false;
    bool mStopRequested = false;
    bool mShutdown = false;
    uint64_t mCompletedWrites = 0U;
    std::thread mWorker;
};

} // namespace StarboardCtr
