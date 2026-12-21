#include "ship/controller/physicaldevice/ConnectedPhysicalDeviceManager.h"
#include "ship/controller/physicaldevice/SDLControllerSetup.h"
#include <spdlog/spdlog.h>

namespace Ship {
namespace {
std::atomic<bool> gSwitchCrossedShoulders{true};

#if defined(__SWITCH__)
void ApplySwitchControllerMapping() {
    // devkitPro's SDL2 maps the console pad by position (Xbox layout: a:b1,
    // b:b0, x:b3, y:b2), which swaps A/B and X/Y against their labels. The 3DS
    // has the same labelled layout as the Switch, so map by label (libnx
    // HidNpadButton order: A, B, X, Y = b0..b3). Titles that mirror ZL/ZR onto
    // L/R cross shoulders so 3DS L/R land on ZL/ZR (b8/b9); titles with
    // distinct ZL/ZR actions map L/R (b6/b7) and ZL/ZR (b8/b9) 1:1 by label.
    const char* mapping = gSwitchCrossedShoulders.load(std::memory_order_acquire)
        ? "000038f853776974636820436f6e7400,Switch Controller,a:b0,b:b1,x:b2,y:b3,"
          "back:b11,dpdown:b15,dpleft:b12,dpright:b14,dpup:b13,leftshoulder:b8,leftstick:b4,"
          "lefttrigger:b6,leftx:a0,lefty:a1,rightshoulder:b9,rightstick:b5,righttrigger:b7,"
          "rightx:a2,righty:a3,start:b10,"
        : "000038f853776974636820436f6e7400,Switch Controller,a:b0,b:b1,x:b2,y:b3,"
          "back:b11,dpdown:b15,dpleft:b12,dpright:b14,dpup:b13,leftshoulder:b6,leftstick:b4,"
          "lefttrigger:b8,leftx:a0,lefty:a1,rightshoulder:b7,rightstick:b5,righttrigger:b9,"
          "rightx:a2,righty:a3,start:b10,";
    if (SDL_GameControllerAddMapping(mapping) < 0) {
        SPDLOG_WARN("Switch label-order controller mapping rejected: {}", SDL_GetError());
    }
}
#endif
} // namespace

void ConnectedPhysicalDeviceManager::SetSwitchCrossedShoulders(bool crossed) noexcept {
    gSwitchCrossedShoulders.store(crossed, std::memory_order_release);
#if defined(__SWITCH__)
    if (SDL_WasInit(SDL_INIT_GAMECONTROLLER) != 0) {
        ApplySwitchControllerMapping();
    }
#endif
}

bool ConnectedPhysicalDeviceManager::SwitchCrossedShoulders() noexcept {
    return gSwitchCrossedShoulders.load(std::memory_order_acquire);
}

ConnectedPhysicalDeviceManager::ConnectedPhysicalDeviceManager() {
}

ConnectedPhysicalDeviceManager::~ConnectedPhysicalDeviceManager() {
    Shutdown();
}

bool ConnectedPhysicalDeviceManager::Initialize(const std::string& mappingDatabasePath) {
    if (mInitialized) {
        return true;
    }
    SDL_SetHint(SDL_HINT_JOYSTICK_THREAD, "1");
    ConfigureSDLControllerCapabilities();
    if (SDL_InitSubSystem(SDL_INIT_GAMECONTROLLER) != 0) {
        SPDLOG_ERROR("SDL controller initialization failed: {}", SDL_GetError());
        return false;
    }
    mInitialized = true;
    if (!mappingDatabasePath.empty()) {
        const int added = SDL_GameControllerAddMappingsFromFile(mappingDatabasePath.c_str());
        if (added < 0) {
            SPDLOG_WARN("Controller mappings unavailable at '{}': {}. SDL built-in mappings remain active.",
                        mappingDatabasePath, SDL_GetError());
        } else {
            SPDLOG_INFO("Loaded {} SDL controller mappings from '{}'", added, mappingDatabasePath);
        }
    }
#if defined(__SWITCH__)
    ApplySwitchControllerMapping();
#endif
    RefreshConnectedSDLGamepads();
    SPDLOG_INFO("SDL controllers initialized: {} joystick(s), {} mapped gamepad(s)",
                SDL_NumJoysticks(), mConnectedSDLGamepads.size());
    return true;
}

void ConnectedPhysicalDeviceManager::Shutdown() {
    // The window host can already have called SDL_Quit, which closes handles.
    if (SDL_WasInit(SDL_INIT_GAMECONTROLLER) != 0) {
        for (const auto& [id, controller] : mConnectedSDLGamepads) {
            SDL_GameControllerClose(controller);
        }
        if (mInitialized) {
            SDL_QuitSubSystem(SDL_INIT_GAMECONTROLLER);
        }
    }
    mInitialized = false;
    mConnectedSDLGamepads.clear();
    mConnectedSDLGamepadNames.clear();
    mIgnoredInstanceIds.clear();
    mDeviceRevision.fetch_add(1U, std::memory_order_release);
}

std::unordered_map<int32_t, SDL_GameController*>
ConnectedPhysicalDeviceManager::GetConnectedSDLGamepadsForPort(uint8_t portIndex) {
    std::unordered_map<int32_t, SDL_GameController*> result;

    for (const auto& [instanceId, gamepad] : mConnectedSDLGamepads) {
        if (!PortIsIgnoringInstanceId(portIndex, instanceId)) {
            result[instanceId] = gamepad;
        }
    }

    return result;
}

std::unordered_map<int32_t, SDL_GameController*> ConnectedPhysicalDeviceManager::GetAllConnectedSDLGamepads() {
    return mConnectedSDLGamepads;
}

std::unordered_map<int32_t, std::string> ConnectedPhysicalDeviceManager::GetConnectedSDLGamepadNames() {
    return mConnectedSDLGamepadNames;
}

std::unordered_set<int32_t> ConnectedPhysicalDeviceManager::GetIgnoredInstanceIdsForPort(uint8_t portIndex) {
    return mIgnoredInstanceIds[portIndex];
}

bool ConnectedPhysicalDeviceManager::PortIsIgnoringInstanceId(uint8_t portIndex, int32_t instanceId) {
    const auto it = mIgnoredInstanceIds.find(portIndex);
    return it != mIgnoredInstanceIds.end() && it->second.contains(instanceId);
}

void ConnectedPhysicalDeviceManager::IgnoreInstanceIdForPort(uint8_t portIndex, int32_t instanceId) {
    mIgnoredInstanceIds[portIndex].insert(instanceId);
    mDeviceRevision.fetch_add(1U, std::memory_order_release);
}

void ConnectedPhysicalDeviceManager::UnignoreInstanceIdForPort(uint8_t portIndex, int32_t instanceId) {
    mIgnoredInstanceIds[portIndex].erase(instanceId);
    mDeviceRevision.fetch_add(1U, std::memory_order_release);
}

void ConnectedPhysicalDeviceManager::HandlePhysicalDeviceConnect(int32_t sdlDeviceIndex) {
    RefreshConnectedSDLGamepads();
}

void ConnectedPhysicalDeviceManager::HandlePhysicalDeviceDisconnect(int32_t sdlJoystickInstanceId) {
    RefreshConnectedSDLGamepads();
}

void ConnectedPhysicalDeviceManager::RefreshConnectedSDLGamepads() {
    if (SDL_WasInit(SDL_INIT_GAMECONTROLLER) == 0) {
        return;
    }
    bool changed = false;
    for (auto iterator = mConnectedSDLGamepads.begin(); iterator != mConnectedSDLGamepads.end();) {
        if (SDL_GameControllerGetAttached(iterator->second) == SDL_TRUE) {
            ++iterator;
            continue;
        }
        const auto id = iterator->first;
        SDL_GameControllerClose(iterator->second);
        mConnectedSDLGamepadNames.erase(id);
        for (auto& [port, ignored] : mIgnoredInstanceIds) {
            ignored.erase(id);
        }
        iterator = mConnectedSDLGamepads.erase(iterator);
        changed = true;
    }
    static SDL_JoystickGUID sZeroGuid;

    for (int32_t i = 0; i < SDL_NumJoysticks(); i++) {

        SDL_JoystickGUID deviceGUID = SDL_JoystickGetDeviceGUID(i);
        if (SDL_memcmp(&deviceGUID, &sZeroGuid, sizeof(deviceGUID)) == 0) {
            SPDLOG_WARN(
                "Calling SDL JoystickGetDeviceGUID with index ({:d}) returned zero GUID. This is likely due to an "
                "invalid index. Refer to https://wiki.libsdl.org/SDL2/SDL_JoystickGetDeviceGUID for more information.",
                i);
            continue;
        }

        char deviceGuidCStr[33] = "";
        SDL_JoystickGetGUIDString(deviceGUID, deviceGuidCStr, sizeof(deviceGuidCStr));

        if (!SDL_IsGameController(i)) {
            SPDLOG_WARN("SDL Joystick (GUID: {}) not recognized as gamepad."
                        "This is likely due to a missing mapping string in gamecontrollerdb.txt."
                        "Refer to https://github.com/mdqinc/SDL_GameControllerDB for more information.",
                        deviceGuidCStr);
            continue;
        }

        const auto existingId = SDL_JoystickGetDeviceInstanceID(i);
        if (mConnectedSDLGamepads.contains(existingId)) {
            continue;
        }

        auto gamepad = SDL_GameControllerOpen(i);
        if (gamepad == nullptr) {
            SPDLOG_ERROR("SDL GameControllerOpen error (GUID: {}): {}", deviceGuidCStr, SDL_GetError());
            continue;
        }

        auto instanceId = SDL_JoystickInstanceID(SDL_GameControllerGetJoystick(gamepad));
        if (instanceId < 0) {
            SPDLOG_ERROR("SDL JoystickInstanceID error (GUID: {}): {}", deviceGuidCStr, SDL_GetError());
            SDL_GameControllerClose(gamepad);
            continue;
        }

        std::string gamepadName;
        auto name = SDL_GameControllerName(gamepad);
        if (name == nullptr) {
            gamepadName = deviceGuidCStr;
            SPDLOG_WARN("SDL_GameControllerName returned null. Setting name to GUID \"{}\" instead.", gamepadName);
        } else {
            gamepadName = name;
        }

        mConnectedSDLGamepads[instanceId] = gamepad;
        mConnectedSDLGamepadNames[instanceId] = gamepadName;
        changed = true;

        for (uint8_t port = 1; port < 4; port++) {
            mIgnoredInstanceIds[port].insert(instanceId);
        }
    }
    if (changed) {
        mDeviceRevision.fetch_add(1U, std::memory_order_release);
    }
}
} // namespace Ship
