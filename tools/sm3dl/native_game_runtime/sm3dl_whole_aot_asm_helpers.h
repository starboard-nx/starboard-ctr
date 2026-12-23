#pragma once

#include "sm3dl_native_whole_aot_runtime.h"

#include <cstdint>

namespace Sm3dlNativeGame {

struct Sm3dlAsmRead64Result {
    uint64_t Value = 0U;
    uint32_t Ok = 0U;
    uint32_t FaultAddress = 0U;
};
static_assert(sizeof(Sm3dlAsmRead64Result) == 16U);

struct CtrFastMathTables {
    uint32_t AtanIdxTableAddr = 0U;
    uint32_t SinCosTableAddr = 0U;
};
void SetCtrFastMathTables(const CtrFastMathTables& tables) noexcept;
CtrFastMathTables GetCtrFastMathTables() noexcept;

struct CtrFastRuntimeExtraConfig {
    uint32_t SeadSlotArrayDefaultSlotOff = 0U;
    uint32_t NwBchVramFlagAddr = 0U;
    uint32_t KclCollisionInitPc = 0U;
    uint32_t KclCollisionInitNewPc = 0U;
    uint32_t KclCollisionInitGlobAddr = 0U;
};
void SetCtrFastRuntimeExtraConfig(const CtrFastRuntimeExtraConfig& config) noexcept;
CtrFastRuntimeExtraConfig GetCtrFastRuntimeExtraConfig() noexcept;

} // namespace Sm3dlNativeGame

extern "C" {

// Typed memory access helpers for direct AArch64 assembly AOT shards.
// Return layout for Read8/16/32: (1ULL << 32) | value on success, 0 on fault.
uint64_t sm3dl_asm_read8(
    const Sm3dlNativeGame::NativeA32Memory* memory, uint32_t address);
uint64_t sm3dl_asm_read16(
    const Sm3dlNativeGame::NativeA32Memory* memory, uint32_t address);
uint64_t sm3dl_asm_read32(
    const Sm3dlNativeGame::NativeA32Memory* memory, uint32_t address);
Sm3dlNativeGame::Sm3dlAsmRead64Result sm3dl_asm_read64(
    const Sm3dlNativeGame::NativeA32Memory* memory, uint32_t address);

// Write8/16/32 return 1 on success, 0 on fault.
// Write64 returns (1ULL << 32) on success, faultAddress in low 32 bits on fault.
uint32_t sm3dl_asm_write8(
    Sm3dlNativeGame::NativeA32Memory* memory, uint32_t address, uint32_t value);
uint32_t sm3dl_asm_write16(
    Sm3dlNativeGame::NativeA32Memory* memory, uint32_t address, uint32_t value);
uint32_t sm3dl_asm_write32(
    Sm3dlNativeGame::NativeA32Memory* memory, uint32_t address, uint32_t value);
uint64_t sm3dl_asm_write64(
    Sm3dlNativeGame::NativeA32Memory* memory, uint32_t address, uint64_t value);

// Multi-word block transfers (LDM/STM) preserving ReadWordsFast/WriteWordsFast
// fast paths, exact fault order, and partial-write semantics.
// LDM returns (1ULL << 32) | loadedPcValue on success, faultAddress on fault.
// STM returns (1ULL << 32) on success, faultAddress on fault.
uint64_t sm3dl_asm_ldm(
    const Sm3dlNativeGame::NativeA32Memory* memory,
    uint32_t firstAddress,
    uint32_t regMask,
    uint32_t* stateRegs);
uint64_t sm3dl_asm_stm(
    Sm3dlNativeGame::NativeA32Memory* memory,
    uint32_t firstAddress,
    uint32_t regMask,
    uint32_t pcPlus8,
    const uint32_t* stateRegs);

// Register-specified ARM32 barrel shifter: returns (carry << 32) | value.
uint64_t sm3dl_asm_shift_reg(
    uint32_t value, uint32_t shiftType, uint32_t amount, uint32_t oldCarry) noexcept;

// Control-flow, block-hook, and exit helpers.
Sm3dlNativeGame::Sm3dlWholeAotFlow sm3dl_asm_block_limit(
    Sm3dlNativeGame::Sm3dlWholeAotContext* context, uint32_t pc) noexcept;
Sm3dlNativeGame::Sm3dlWholeAotFlow sm3dl_asm_memory_fault(
    Sm3dlNativeGame::Sm3dlWholeAotContext* context, uint32_t pc, uint32_t address) noexcept;
Sm3dlNativeGame::Sm3dlWholeAotFlow sm3dl_asm_svc(
    Sm3dlNativeGame::Sm3dlWholeAotContext* context, uint32_t pc, uint32_t imm) noexcept;
Sm3dlNativeGame::Sm3dlWholeAotFlow sm3dl_asm_call_external(
    Sm3dlNativeGame::Sm3dlWholeAotContext* context,
    uint32_t target,
    Sm3dlNativeGame::Sm3dlWholeAotFrame* frame,
    Sm3dlNativeGame::Sm3dlAotArchitecturalState* state);
Sm3dlNativeGame::Sm3dlWholeAotFlow sm3dl_asm_call_indirect(
    uint32_t target,
    Sm3dlNativeGame::Sm3dlWholeAotFrame* frame,
    Sm3dlNativeGame::Sm3dlWholeAotContext* context,
    Sm3dlNativeGame::Sm3dlAotArchitecturalState* state);
void sm3dl_asm_run_block_hook(
    Sm3dlNativeGame::Sm3dlWholeAotContext* context,
    Sm3dlNativeGame::Sm3dlWholeAotFrame* frame,
    Sm3dlNativeGame::Sm3dlAotArchitecturalState* state,
    uint32_t pc);

// Bit-exact VFP and miscellaneous (PSR/media/saturating/exclusive) executors.
// vfpMode: 0 = software VFP, 1 = native AArch64 VFP, 2 = native zero-aware VFP.
// Return Sm3dlWholeAotFlowKind::Returned on normal fallthrough, or
// MemoryFault / Unsupported if the instruction faulted or is unsupported.
Sm3dlNativeGame::Sm3dlWholeAotFlow sm3dl_asm_exec_vfp(
    uint32_t raw,
    uint32_t pc,
    Sm3dlNativeGame::Sm3dlWholeAotFrame* frame,
    Sm3dlNativeGame::Sm3dlWholeAotContext* context,
    Sm3dlNativeGame::Sm3dlAotArchitecturalState* state,
    uint32_t vfpMode);
Sm3dlNativeGame::Sm3dlWholeAotFlow sm3dl_asm_exec_misc(
    uint32_t raw,
    uint32_t pc,
    Sm3dlNativeGame::Sm3dlWholeAotFrame* frame,
    Sm3dlNativeGame::Sm3dlWholeAotContext* context,
    Sm3dlNativeGame::Sm3dlAotArchitecturalState* state);

// Fast-ABI native Yaz0/SZS decompressor hooks (C++ implementation + AArch64 fast-ABI trampolines).
Sm3dlNativeGame::Sm3dlWholeAotFlow sm3dl_native_yaz0_decomp_fast_c(
    Sm3dlNativeGame::Sm3dlWholeAotContext* context,
    Sm3dlNativeGame::Sm3dlAotArchitecturalState* state) noexcept;
Sm3dlNativeGame::Sm3dlWholeAotFlow sm3dl_native_yaz0_stream_fast_c(
    Sm3dlNativeGame::Sm3dlWholeAotContext* context,
    Sm3dlNativeGame::Sm3dlAotArchitecturalState* state) noexcept;

// Fast-ABI native RVCT libc/memory/string/division hooks.
Sm3dlNativeGame::Sm3dlWholeAotFlow sm3dl_native_memcpy_fast_c(
    Sm3dlNativeGame::Sm3dlWholeAotContext* context,
    Sm3dlNativeGame::Sm3dlAotArchitecturalState* state) noexcept;
Sm3dlNativeGame::Sm3dlWholeAotFlow sm3dl_native_memmove_fast_c(
    Sm3dlNativeGame::Sm3dlWholeAotContext* context,
    Sm3dlNativeGame::Sm3dlAotArchitecturalState* state) noexcept;
Sm3dlNativeGame::Sm3dlWholeAotFlow sm3dl_native_memclr_fast_c(
    Sm3dlNativeGame::Sm3dlWholeAotContext* context,
    Sm3dlNativeGame::Sm3dlAotArchitecturalState* state) noexcept;
Sm3dlNativeGame::Sm3dlWholeAotFlow sm3dl_native_memset_fast_c(
    Sm3dlNativeGame::Sm3dlWholeAotContext* context,
    Sm3dlNativeGame::Sm3dlAotArchitecturalState* state) noexcept;
Sm3dlNativeGame::Sm3dlWholeAotFlow sm3dl_native_strlen_fast_c(
    Sm3dlNativeGame::Sm3dlWholeAotContext* context,
    Sm3dlNativeGame::Sm3dlAotArchitecturalState* state) noexcept;
Sm3dlNativeGame::Sm3dlWholeAotFlow sm3dl_native_strcmp_fast_c(
    Sm3dlNativeGame::Sm3dlWholeAotContext* context,
    Sm3dlNativeGame::Sm3dlAotArchitecturalState* state) noexcept;
Sm3dlNativeGame::Sm3dlWholeAotFlow sm3dl_native_streq_fast_c(
    Sm3dlNativeGame::Sm3dlWholeAotContext* context,
    Sm3dlNativeGame::Sm3dlAotArchitecturalState* state) noexcept;
Sm3dlNativeGame::Sm3dlWholeAotFlow sm3dl_native_sead_random_u32_fast_c(
    Sm3dlNativeGame::Sm3dlWholeAotContext* context,
    Sm3dlNativeGame::Sm3dlAotArchitecturalState* state) noexcept;
Sm3dlNativeGame::Sm3dlWholeAotFlow sm3dl_native_vec3_add_fast_c(
    Sm3dlNativeGame::Sm3dlWholeAotContext* context,
    Sm3dlNativeGame::Sm3dlAotArchitecturalState* state) noexcept;
Sm3dlNativeGame::Sm3dlWholeAotFlow sm3dl_native_vec3_sub_fast_c(
    Sm3dlNativeGame::Sm3dlWholeAotContext* context,
    Sm3dlNativeGame::Sm3dlAotArchitecturalState* state) noexcept;
Sm3dlNativeGame::Sm3dlWholeAotFlow sm3dl_native_vec3_mul_fast_c(
    Sm3dlNativeGame::Sm3dlWholeAotContext* context,
    Sm3dlNativeGame::Sm3dlAotArchitecturalState* state) noexcept;
Sm3dlNativeGame::Sm3dlWholeAotFlow sm3dl_native_vec3_div_fast_c(
    Sm3dlNativeGame::Sm3dlWholeAotContext* context,
    Sm3dlNativeGame::Sm3dlAotArchitecturalState* state) noexcept;
Sm3dlNativeGame::Sm3dlWholeAotFlow sm3dl_native_mtx34_mult_vec_fast_c(
    Sm3dlNativeGame::Sm3dlWholeAotContext* context,
    Sm3dlNativeGame::Sm3dlAotArchitecturalState* state) noexcept;
Sm3dlNativeGame::Sm3dlWholeAotFlow sm3dl_native_mtx33_mult_vec_fast_c(
    Sm3dlNativeGame::Sm3dlWholeAotContext* context,
    Sm3dlNativeGame::Sm3dlAotArchitecturalState* state) noexcept;
Sm3dlNativeGame::Sm3dlWholeAotFlow sm3dl_native_mtx34_mult_vec_sr_fast_c(
    Sm3dlNativeGame::Sm3dlWholeAotContext* context,
    Sm3dlNativeGame::Sm3dlAotArchitecturalState* state) noexcept;
Sm3dlNativeGame::Sm3dlWholeAotFlow sm3dl_native_mtx34_mult_fast_c(
    Sm3dlNativeGame::Sm3dlWholeAotContext* context,
    Sm3dlNativeGame::Sm3dlAotArchitecturalState* state) noexcept;
Sm3dlNativeGame::Sm3dlWholeAotFlow sm3dl_native_mtx44_copy_fast_c(
    Sm3dlNativeGame::Sm3dlWholeAotContext* context,
    Sm3dlNativeGame::Sm3dlAotArchitecturalState* state) noexcept;
Sm3dlNativeGame::Sm3dlWholeAotFlow sm3dl_native_set_mtx34_fast_c(
    Sm3dlNativeGame::Sm3dlWholeAotContext* context,
    Sm3dlNativeGame::Sm3dlAotArchitecturalState* state) noexcept;
Sm3dlNativeGame::Sm3dlWholeAotFlow sm3dl_native_set_mtx44_fast_c(
    Sm3dlNativeGame::Sm3dlWholeAotContext* context,
    Sm3dlNativeGame::Sm3dlAotArchitecturalState* state) noexcept;
Sm3dlNativeGame::Sm3dlWholeAotFlow sm3dl_native_gr_make_padding_fast_c(
    Sm3dlNativeGame::Sm3dlWholeAotContext* context,
    Sm3dlNativeGame::Sm3dlAotArchitecturalState* state) noexcept;
Sm3dlNativeGame::Sm3dlWholeAotFlow sm3dl_native_gr_make_jump_fast_c(
    Sm3dlNativeGame::Sm3dlWholeAotContext* context,
    Sm3dlNativeGame::Sm3dlAotArchitecturalState* state) noexcept;
Sm3dlNativeGame::Sm3dlWholeAotFlow sm3dl_native_gr_jump_helper_put_fast_c(
    Sm3dlNativeGame::Sm3dlWholeAotContext* context,
    Sm3dlNativeGame::Sm3dlAotArchitecturalState* state) noexcept;
Sm3dlNativeGame::Sm3dlWholeAotFlow sm3dl_native_gr_uniform_load_fast_c(
    Sm3dlNativeGame::Sm3dlWholeAotContext* context,
    Sm3dlNativeGame::Sm3dlAotArchitecturalState* state) noexcept;
Sm3dlNativeGame::Sm3dlWholeAotFlow sm3dl_native_critsec_enter_fast_c(
    sm3dl::recomp::a32::GuestState* guest,
    Sm3dlNativeGame::Sm3dlWholeAotContext* context,
    Sm3dlNativeGame::Sm3dlAotArchitecturalState* state,
    uint32_t isResume,
    uint32_t resumePc) noexcept;
Sm3dlNativeGame::Sm3dlWholeAotFlow sm3dl_native_critsec_leave_fast_c(
    sm3dl::recomp::a32::GuestState* guest,
    Sm3dlNativeGame::Sm3dlWholeAotContext* context,
    Sm3dlNativeGame::Sm3dlAotArchitecturalState* state,
    uint32_t isResume,
    uint32_t resumePc) noexcept;
Sm3dlNativeGame::Sm3dlWholeAotFlow sm3dl_native_vec3_scale_fast_c(
    sm3dl::recomp::a32::GuestState* guest,
    Sm3dlNativeGame::Sm3dlWholeAotContext* context,
    Sm3dlNativeGame::Sm3dlAotArchitecturalState* state) noexcept;
Sm3dlNativeGame::Sm3dlWholeAotFlow sm3dl_native_vec3_div_scalar_fast_c(
    sm3dl::recomp::a32::GuestState* guest,
    Sm3dlNativeGame::Sm3dlWholeAotContext* context,
    Sm3dlNativeGame::Sm3dlAotArchitecturalState* state) noexcept;
Sm3dlNativeGame::Sm3dlWholeAotFlow sm3dl_native_vec3_mul_add_fast_c(
    sm3dl::recomp::a32::GuestState* guest,
    Sm3dlNativeGame::Sm3dlWholeAotContext* context,
    Sm3dlNativeGame::Sm3dlAotArchitecturalState* state) noexcept;
Sm3dlNativeGame::Sm3dlWholeAotFlow sm3dl_native_vec3_cross_fast_c(
    Sm3dlNativeGame::Sm3dlWholeAotContext* context,
    Sm3dlNativeGame::Sm3dlAotArchitecturalState* state) noexcept;
Sm3dlNativeGame::Sm3dlWholeAotFlow sm3dl_native_vec3_normalize_fast_c(
    sm3dl::recomp::a32::GuestState* guest,
    Sm3dlNativeGame::Sm3dlWholeAotContext* context,
    Sm3dlNativeGame::Sm3dlAotArchitecturalState* state) noexcept;
Sm3dlNativeGame::Sm3dlWholeAotFlow sm3dl_native_mtx34_copy_fast_c(
    Sm3dlNativeGame::Sm3dlWholeAotContext* context,
    Sm3dlNativeGame::Sm3dlAotArchitecturalState* state) noexcept;
Sm3dlNativeGame::Sm3dlWholeAotFlow sm3dl_native_cxa_guard_acquire_fast_c(
    Sm3dlNativeGame::Sm3dlWholeAotContext* context,
    Sm3dlNativeGame::Sm3dlAotArchitecturalState* state) noexcept;
Sm3dlNativeGame::Sm3dlWholeAotFlow sm3dl_native_aeabi_vec_ctor_fast_c(
    sm3dl::recomp::a32::GuestState* guest,
    Sm3dlNativeGame::Sm3dlWholeAotContext* context,
    Sm3dlNativeGame::Sm3dlAotArchitecturalState* state) noexcept;
Sm3dlNativeGame::Sm3dlWholeAotFlow sm3dl_native_aeabi_vec_dtor_fast_c(
    sm3dl::recomp::a32::GuestState* guest,
    Sm3dlNativeGame::Sm3dlWholeAotContext* context,
    Sm3dlNativeGame::Sm3dlAotArchitecturalState* state) noexcept;
Sm3dlNativeGame::Sm3dlWholeAotFlow sm3dl_native_thumb_ptr_null_or_zero_fast_c(
    Sm3dlNativeGame::Sm3dlWholeAotContext* context,
    Sm3dlNativeGame::Sm3dlAotArchitecturalState* state) noexcept;
Sm3dlNativeGame::Sm3dlWholeAotFlow sm3dl_native_thumb_memcmp_fast_c(
    Sm3dlNativeGame::Sm3dlWholeAotContext* context,
    Sm3dlNativeGame::Sm3dlAotArchitecturalState* state) noexcept;
Sm3dlNativeGame::Sm3dlWholeAotFlow sm3dl_native_thumb_wcslen_fast_c(
    Sm3dlNativeGame::Sm3dlWholeAotContext* context,
    Sm3dlNativeGame::Sm3dlAotArchitecturalState* state) noexcept;
Sm3dlNativeGame::Sm3dlWholeAotFlow sm3dl_native_thumb_wcsncmp_fast_c(
    Sm3dlNativeGame::Sm3dlWholeAotContext* context,
    Sm3dlNativeGame::Sm3dlAotArchitecturalState* state) noexcept;
Sm3dlNativeGame::Sm3dlWholeAotFlow sm3dl_native_mtx33_copy_fast_c(
    Sm3dlNativeGame::Sm3dlWholeAotContext* context,
    Sm3dlNativeGame::Sm3dlAotArchitecturalState* state) noexcept;
Sm3dlNativeGame::Sm3dlWholeAotFlow sm3dl_native_mtx34_from_m33_v3_fast_c(
    Sm3dlNativeGame::Sm3dlWholeAotContext* context,
    Sm3dlNativeGame::Sm3dlAotArchitecturalState* state) noexcept;
Sm3dlNativeGame::Sm3dlWholeAotFlow sm3dl_native_mtx33_mult_fast_c(
    Sm3dlNativeGame::Sm3dlWholeAotContext* context,
    Sm3dlNativeGame::Sm3dlAotArchitecturalState* state) noexcept;
Sm3dlNativeGame::Sm3dlWholeAotFlow sm3dl_native_list_node_insert_front_fast_c(
    Sm3dlNativeGame::Sm3dlWholeAotContext* context,
    Sm3dlNativeGame::Sm3dlAotArchitecturalState* state) noexcept;
Sm3dlNativeGame::Sm3dlWholeAotFlow sm3dl_native_list_node_erase_fast_c(
    Sm3dlNativeGame::Sm3dlWholeAotContext* context,
    Sm3dlNativeGame::Sm3dlAotArchitecturalState* state) noexcept;
Sm3dlNativeGame::Sm3dlWholeAotFlow sm3dl_native_ptr_array_set_buffer_fast_c(
    Sm3dlNativeGame::Sm3dlWholeAotContext* context,
    Sm3dlNativeGame::Sm3dlAotArchitecturalState* state) noexcept;
Sm3dlNativeGame::Sm3dlWholeAotFlow sm3dl_native_atan_idx_core_fast_c(
    sm3dl::recomp::a32::GuestState* guest,
    Sm3dlNativeGame::Sm3dlWholeAotContext* context,
    Sm3dlNativeGame::Sm3dlAotArchitecturalState* state) noexcept;
Sm3dlNativeGame::Sm3dlWholeAotFlow sm3dl_native_sincos_idx_fast_c(
    Sm3dlNativeGame::Sm3dlWholeAotContext* context,
    Sm3dlNativeGame::Sm3dlAotArchitecturalState* state) noexcept;
Sm3dlNativeGame::Sm3dlWholeAotFlow sm3dl_native_nw_eflk_find_fast_c(
    Sm3dlNativeGame::Sm3dlWholeAotContext* context,
    Sm3dlNativeGame::Sm3dlAotArchitecturalState* state) noexcept;
Sm3dlNativeGame::Sm3dlWholeAotFlow sm3dl_native_nw_slnk_find_fast_c(
    Sm3dlNativeGame::Sm3dlWholeAotContext* context,
    Sm3dlNativeGame::Sm3dlAotArchitecturalState* state) noexcept;
Sm3dlNativeGame::Sm3dlWholeAotFlow sm3dl_native_res_table_find_fast_c(
    Sm3dlNativeGame::Sm3dlWholeAotContext* context,
    Sm3dlNativeGame::Sm3dlAotArchitecturalState* state) noexcept;

#if defined(__aarch64__) && defined(__ELF__)
void sm3dl_fast_yaz0_decomp_entry() noexcept;
void sm3dl_fast_yaz0_stream_entry() noexcept;
void sm3dl_fast_aeabi_idivmod_entry() noexcept;
void sm3dl_fast_aeabi_uidivmod_entry() noexcept;
void sm3dl_fast_aeabi_ldivmod_entry() noexcept;
void sm3dl_fast_aeabi_uldivmod_entry() noexcept;
void sm3dl_fast_aeabi_f2lz_entry() noexcept;
void sm3dl_fast_aeabi_f2ulz_entry() noexcept;
void sm3dl_fast_memcpy_entry() noexcept;
void sm3dl_fast_memmove_entry() noexcept;
void sm3dl_fast_memclr_entry() noexcept;
void sm3dl_fast_memset_entry() noexcept;
void sm3dl_fast_strlen_entry() noexcept;
void sm3dl_fast_strcmp_entry() noexcept;
void sm3dl_fast_streq_entry() noexcept;
void sm3dl_fast_sead_random_u32_entry() noexcept;
void sm3dl_fast_get_phys_addr_entry() noexcept;
void sm3dl_fast_vec3_add_entry() noexcept;
void sm3dl_fast_vec3_sub_entry() noexcept;
void sm3dl_fast_vec3_mul_entry() noexcept;
void sm3dl_fast_vec3_div_entry() noexcept;
void sm3dl_fast_mtx34_mult_vec_entry() noexcept;
void sm3dl_fast_mtx33_mult_vec_entry() noexcept;
void sm3dl_fast_mtx34_mult_vec_sr_entry() noexcept;
void sm3dl_fast_mtx34_mult_entry() noexcept;
void sm3dl_fast_mtx44_copy_entry() noexcept;
void sm3dl_fast_set_mtx34_entry() noexcept;
void sm3dl_fast_set_mtx44_entry() noexcept;
void sm3dl_fast_gr_make_padding_entry() noexcept;
void sm3dl_fast_gr_make_jump_entry() noexcept;
void sm3dl_fast_gr_jump_helper_put_entry() noexcept;
void sm3dl_fast_gr_uniform_load_entry() noexcept;
void sm3dl_fast_critsec_enter_entry() noexcept;
void sm3dl_fast_critsec_enter_off16_entry() noexcept;
void sm3dl_fast_critsec_leave_entry() noexcept;
void sm3dl_fast_vec3_scale_entry() noexcept;
void sm3dl_fast_vec3_div_scalar_entry() noexcept;
void sm3dl_fast_vec3_mul_add_entry() noexcept;
void sm3dl_fast_vec3_cross_entry() noexcept;
void sm3dl_fast_vec3_normalize_entry() noexcept;
void sm3dl_fast_mtx34_copy_entry() noexcept;
void sm3dl_fast_cxa_guard_acquire_entry() noexcept;
void sm3dl_fast_aeabi_vec_ctor_entry() noexcept;
void sm3dl_fast_aeabi_vec_ctor_resume_entry() noexcept;
void sm3dl_fast_aeabi_vec_ctor_resume_step_entry() noexcept;
void sm3dl_fast_aeabi_vec_dtor_entry() noexcept;
void sm3dl_fast_aeabi_vec_dtor_resume_entry() noexcept;
void sm3dl_fast_aeabi_vec_dtor_resume_step_entry() noexcept;
void sm3dl_fast_thumb_ptr_null_or_zero_entry() noexcept;
void sm3dl_fast_thumb_memcmp_entry() noexcept;
void sm3dl_fast_thumb_wcslen_entry() noexcept;
void sm3dl_fast_thumb_wcsncmp_entry() noexcept;
void sm3dl_fast_thumb_vsnprintf_entry() noexcept;
void sm3dl_fast_thumb_vswprintf_entry() noexcept;
void sm3dl_fast_thumb_mbrlen_entry() noexcept;
void sm3dl_fast_thumb_mbrtowc_entry() noexcept;
void sm3dl_fast_mtx33_copy_entry() noexcept;
void sm3dl_fast_mtx34_from_m33_v3_entry() noexcept;
void sm3dl_fast_mtx33_mult_entry() noexcept;
void sm3dl_fast_list_node_insert_front_entry() noexcept;
void sm3dl_fast_list_node_erase_entry() noexcept;
void sm3dl_fast_ptr_array_set_buffer_entry() noexcept;
void sm3dl_fast_atan_idx_core_entry() noexcept;
void sm3dl_fast_sincos_idx_entry() noexcept;
void sm3dl_fast_nw_eflk_find_entry() noexcept;
void sm3dl_fast_nw_slnk_find_entry() noexcept;
void sm3dl_fast_nw_strpair_neg1_entry() noexcept;
void sm3dl_fast_nw_strpair_u16max_entry() noexcept;
void sm3dl_fast_res_table_find_entry() noexcept;
void sm3dl_fast_sead_slot_array_find_entry() noexcept;
void sm3dl_fast_nw_bch_relocate_entry() noexcept;
void sm3dl_fast_kcl_init_entry() noexcept;
#endif

} // extern "C"
