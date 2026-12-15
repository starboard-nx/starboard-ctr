#pragma once

// Minimal forward declaration for standalone shader-pack CLI builds where
// sm3dl_native_pica_frontend.h is included for register/draw structs only and
// JSON serialization entry points are never linked.
namespace nlohmann {
class json;
} // namespace nlohmann
