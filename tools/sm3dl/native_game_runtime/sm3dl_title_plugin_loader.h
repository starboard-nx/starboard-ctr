#pragma once

#include <filesystem>
#include <string>

namespace Sm3dlNativeGame {
// Set once, before the first ABI query. The module stays loaded for process life.
void ConfigureTitlePlugin(const std::filesystem::path& path);
// Non-empty when Switch dynamic title plugin loading failed; empty otherwise.
const std::string& SwitchTitlePluginLoadError() noexcept;
// Where the Switch title plugin was mapped ("base=0x... size=0x... mode=...");
// empty before it loads. Atmosphere crash reports give absolute addresses:
// address - base is the offset in the plugin file's mapped image.
const std::string& SwitchTitlePluginMapping() noexcept;
// Number of AOT functions exported by the loaded title plugin (0 before load).
size_t SwitchTitlePluginFunctionCount() noexcept;
// Stops any plugin sampler thread and unmaps the Switch title plugin's code
// memory before returning to nx-hbloader (required so envSetNextLoad's
// svcSetHeapSize(0) succeeds instead of failing with 0xD401). Safe to call
// even if no plugin was loaded.
void UnloadTitlePlugin() noexcept;
}
