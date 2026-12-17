#pragma once

#include "fast/sm3dl/grass_types.h"
#include "fast/renderer3ds/pica_frame_timing.h"

#include <mutex>
#include <optional>
#include <deque>
#include <span>
#include <vector>

namespace Fast::Sm3dl {

class GrassInteractionBridge final {
  public:
    static GrassInteractionBridge& Instance();
    void PublishPlayer(const std::array<float, 3>& position, float radius,
                       float halfHeight, uint64_t frameId);
    void PublishPlayer(const std::array<float, 3>& position,
                       const std::array<float, 3>& velocity, float radius,
                       float halfHeight, uint64_t frameId, uint64_t stableId,
                       uint64_t contextId);
    [[nodiscard]] std::optional<GrassInteractor> LatestPlayer() const;
    // Complete native-frame snapshots, selected on the same clock as geometry.
    void PublishFrame(uint64_t sourceFrame, std::span<const GrassInteractor> actors);
    void SelectSample(const Renderer3ds::PicaFrameTemporalSample& sample);
    [[nodiscard]] std::vector<GrassInteractor> LatestActors() const;
    void Reset();

  private:
    mutable std::mutex mMutex;
    std::optional<GrassInteractor> mPlayer;
    struct Frame {
        uint64_t Id = 0;
        std::vector<GrassInteractor> Actors;
    };
    std::deque<Frame> mFrames;
    std::vector<GrassInteractor> mActors;
    Renderer3ds::PicaFrameTemporalSample mSample{};
    uint64_t mPresentationId = 0;
};

} // namespace Fast::Sm3dl
