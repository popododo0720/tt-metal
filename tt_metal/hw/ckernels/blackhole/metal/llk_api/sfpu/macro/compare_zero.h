// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstddef>
#include <cstdint>
#include <limits>
#include <type_traits>

#include "ckernel.h"
#include "ckernel_defs.h"
#include "cmath_common.h"
#include "sanitizer/api.h"
#include "sfpi.h"
#include "sfpu/eltwise.h"
#include "sfpu/operation.h"
#include "sfpu/traverse.h"
#include "tensor_shape.h"
#include "tensor_shape_coverage_math.h"

namespace llk::sfpu {

/// The comparison of each element x against zero that @ref CompareZero makes: 1 where it holds, 0 elsewhere.
enum class CompareZeroMode {
    Eq,  ///< x == 0
    Ne,  ///< x != 0
    Lt,  ///< x < 0
    Gt,  ///< x > 0
    Le,  ///< x <= 0
    Ge,  ///< x >= 0
};

class CompareZero : public Operation {
private:
    static constexpr bool is_floating(::DataFormat format) {
        return format == ::DataFormat::Float32 || format == ::DataFormat::Float16_b || format == ::DataFormat::Bfp8_b ||
               format == ::DataFormat::Bfp4_b;
    }

    static constexpr bool is_unsigned(::DataFormat format) {
        return format == ::DataFormat::UInt32 || format == ::DataFormat::UInt16;
    }

    static constexpr bool is_integral(::DataFormat format) {
        return format == ::DataFormat::Int32 || is_unsigned(format);
    }

    /// False for every @p mode, so a static_assert on it fires only in the branch that is instantiated.
    template <CompareZeroMode>
    static constexpr bool always_false = false;

    template <::DataFormat format>
    using vector_type = std::conditional_t<
        is_unsigned(format),
        sfpi::vUInt,
        std::conditional_t<is_integral(format), sfpi::vInt, sfpi::vFloat>>;

    // Int32 keeps the architecture's default integer layout, as the legacy kernels read it: sign-magnitude on
    // Wormhole, where INT32_MIN reads as 0 (tt-metal #60989), two's complement on Blackhole.
    static constexpr sfpi::DataLayout layout(::DataFormat format) {
        return format == ::DataFormat::UInt16   ? sfpi::DataLayout::U16
               : format == ::DataFormat::UInt32 ? sfpi::DataLayout::U32
                                                : sfpi::DataLayout::Default;
    }

    /**
     * Float formats. Every mode takes its compare as a lane mask: sfpi::mask() emits SFPGT / SFPLE with
     * instr_mod1 = 8, which write all ones or all zeros to the destination LREG instead of setting the lane flags.
     * The mask is ANDed with the bits of 1.0 and stored once, so a row has one Dest store, no default store and no
     * SFPENCC.
     *
     * SFPGT / SFPLE order their operands as sign-magnitude words (-0 <= +0, a NaN lies beyond the infinity of its
     * sign). The results are IEEE: +-0 equal zero and a NaN of either sign compares false, except in Ne.
     *  - Eq / Ne: |v| <= 0, |v| > 0.
     *  - Gt: v is in [+tiny, +inf], bits [1, 0x7F800000]. 0 - v as a two's-complement word puts exactly those in
     *    [0x80800000, 0xFFFFFFFF], the words that order at or below -FLT_MIN. +NaN lands in the negative
     *    denormals, +-0 on +-0 and every negative v on a positive word.
     *  - Lt: v is in [-tiny, -inf], bits [0x80000001, 0xFF800000]. The same 0 - v puts exactly those in
     *    [0x00800000, 0x7FFFFFFF], the words that order above the largest positive denormal 0x007FFFFF. -NaN lands
     *    in the positive denormals, +-0 on +-0 and every positive v on a negative word.
     *  - Ge / Le: the 1-lanes are two bit intervals (Ge: [+0, +inf] plus -0), so two compares:
     *    Ge = (-v <= 0) AND (v <= +inf), Le = (v <= 0) AND (-v <= +inf). The first takes both zeros and the whole
     *    half-line, the second drops the NaN of that sign.
     */
    template <CompareZeroMode mode, ckernel::TensorShape shape, PaddingAgnostic padding>
    [[gnu::always_inline]] static void compare_float(const std::uint32_t output, const std::uint32_t input) {
        constexpr float NEG_FLT_MIN = -std::numeric_limits<float>::min();  // 0x80800000, the largest negative normal
        constexpr float INF = std::numeric_limits<float>::infinity();
        constexpr int MAX_DENORM_BITS = 0x007FFFFF;  // the largest positive denormal

        const sfpi::vUInt one_bits = sfpi::as<sfpi::vUInt>(sfpi::vFloat(1.0f));
        sfpi::vFloat bound = 0.0f;
        if constexpr (mode == CompareZeroMode::Gt) {
            bound = NEG_FLT_MIN;
        } else if constexpr (mode == CompareZeroMode::Lt) {
            bound = sfpi::as<sfpi::vFloat>(sfpi::vInt(MAX_DENORM_BITS));
        } else if constexpr (mode == CompareZeroMode::Le || mode == CompareZeroMode::Ge) {
            bound = INF;
        }

        eltwise_unary<shape, padding>(
            output,
            input,
            [one_bits, bound](const DestRegister& out, const DestRegister& in) __attribute__((always_inline)) {
                const sfpi::vFloat x = in;
                const sfpi::vFloat zero = 0.0f;
                sfpi::vUInt m;
                if constexpr (mode == CompareZeroMode::Eq) {
                    m = sfpi::mask(sfpi::setsgn(x, 0) <= zero);
                } else if constexpr (mode == CompareZeroMode::Ne) {
                    m = sfpi::mask(sfpi::setsgn(x, 0) > zero);
                } else if constexpr (mode == CompareZeroMode::Gt) {
                    m = sfpi::mask(sfpi::as<sfpi::vFloat>(sfpi::vInt(0) - sfpi::as<sfpi::vInt>(x)) <= bound);
                } else if constexpr (mode == CompareZeroMode::Lt) {
                    m = sfpi::mask(sfpi::as<sfpi::vFloat>(sfpi::vInt(0) - sfpi::as<sfpi::vInt>(x)) > bound);
                } else if constexpr (mode == CompareZeroMode::Ge) {
                    const sfpi::vFloat neg_x = -x;
                    m = sfpi::mask(neg_x <= zero) & sfpi::mask(x <= bound);
                } else if constexpr (mode == CompareZeroMode::Le) {
                    const sfpi::vFloat neg_x = -x;
                    m = sfpi::mask(x <= zero) & sfpi::mask(neg_x <= bound);
                } else {
                    static_assert(always_false<mode>, "CompareZero: unhandled CompareZeroMode");
                }
                // All ones or all zeros -> the bits of 1.0 or 0.0.
                out = sfpi::as<sfpi::vFloat>(m & one_bits);
            });
    }

    /**
     * Int32. None of the modes needs a predicated select:
     *  - Gt / Le are one compare against zero, taken as a lane mask (all ones or all zeros) and shifted down to its
     *    top bit. The compare orders sign-magnitude words, which agrees with two's complement on which side of zero
     *    a word lies: every word with the sign bit set, INT32_MIN included, is <= 0.
     *  - Lt is the sign bit shifted down, Ge the sign bit of the complement.
     *  - Eq is the leading-zero count shifted down by 5 (the count is 32 only for 0); Ne is the sign bit of
     *    (count - 32).
     */
    template <CompareZeroMode mode, ckernel::TensorShape shape, PaddingAgnostic padding>
    [[gnu::always_inline]] static void compare_int32(const std::uint32_t output, const std::uint32_t input) {
        constexpr unsigned SIGN_BIT_SHIFT = 31;  // moves bit 31 to bit 0
        constexpr int LZ_OF_ZERO = 32;           // sfpi::lz of the all-zero word
        constexpr unsigned LOG2_LZ_OF_ZERO = 5;  // moves bit 5 of the count, set only for 32, to bit 0

        eltwise_unary<shape, padding>(
            output, input, [](const DestRegister& out, const DestRegister& in) __attribute__((always_inline)) {
                const sfpi::vInt x = in.mode<layout(::DataFormat::Int32)>();
                const sfpi::vSMag zero = 0;
                sfpi::vUInt r;
                if constexpr (mode == CompareZeroMode::Gt) {
                    r = sfpi::as<sfpi::vUInt>(sfpi::mask(sfpi::as<sfpi::vSMag>(x) > zero)) >> SIGN_BIT_SHIFT;
                } else if constexpr (mode == CompareZeroMode::Le) {
                    r = sfpi::as<sfpi::vUInt>(sfpi::mask(sfpi::as<sfpi::vSMag>(x) <= zero)) >> SIGN_BIT_SHIFT;
                } else if constexpr (mode == CompareZeroMode::Lt) {
                    r = sfpi::as<sfpi::vUInt>(x) >> SIGN_BIT_SHIFT;
                } else if constexpr (mode == CompareZeroMode::Ge) {
                    r = ~sfpi::as<sfpi::vUInt>(x) >> SIGN_BIT_SHIFT;
                } else if constexpr (mode == CompareZeroMode::Eq) {
                    r = sfpi::as<sfpi::vUInt>(sfpi::lz(x)) >> LOG2_LZ_OF_ZERO;
                } else if constexpr (mode == CompareZeroMode::Ne) {
                    r = sfpi::as<sfpi::vUInt>(sfpi::as<sfpi::vInt>(sfpi::lz(x)) - LZ_OF_ZERO) >> SIGN_BIT_SHIFT;
                } else {
                    static_assert(always_false<mode>, "CompareZero: unhandled CompareZeroMode");
                }
                out.mode<layout(::DataFormat::Int32)>() = sfpi::as<sfpi::vInt>(r);
            });
    }

    /// UInt32 and UInt16: a predicated write of 1 or 0.
    template <CompareZeroMode mode, ::DataFormat format, ckernel::TensorShape shape, PaddingAgnostic padding>
    [[gnu::always_inline]] static void compare_predicated(const std::uint32_t output, const std::uint32_t input) {
        using vType = vector_type<format>;

        eltwise_unary<shape, padding>(
            output, input, [](const DestRegister& out, const DestRegister& in) __attribute__((always_inline)) {
                const vType x = in.mode<layout(format)>();
                // The default is what the untaken side writes, so only the taken one needs the predicate.
                vType result = mode == CompareZeroMode::Ne ? 1 : 0;
                if constexpr (mode == CompareZeroMode::Eq) {
                    v_if(x == 0) { result = 1; }
                    v_endif;
                } else if constexpr (mode == CompareZeroMode::Ne) {
                    v_if(x == 0) { result = 0; }
                    v_endif;
                } else if constexpr (mode == CompareZeroMode::Lt) {
                    v_if(x < 0) { result = 1; }
                    v_endif;
                } else if constexpr (mode == CompareZeroMode::Gt) {
                    v_if(x > 0) { result = 1; }
                    v_endif;
                } else if constexpr (mode == CompareZeroMode::Le) {
                    v_if(x <= 0) { result = 1; }
                    v_endif;
                } else if constexpr (mode == CompareZeroMode::Ge) {
                    v_if(x >= 0) { result = 1; }
                    v_endif;
                } else {
                    static_assert(always_false<mode>, "CompareZero: unhandled CompareZeroMode");
                }
                // Outside the v_if: every lane must be written, and the store is what advances Dest.
                out.mode<layout(format)>() = result;
            });
    }

public:
    /**
     * @brief Reset the SFPU config and the read/write counters for @ref execute.
     *
     * @note Call before @ref execute, and again after an op that changes either.
     */
    static void init() {
        SAN_HOOK(unsupported());
        reset_sfpu_config();
        // execute walks from wherever the Dest counter is, and a hand-written SFPU walk can leave it moved.
        ckernel::math::reset_counters(ckernel::p_setrwc::SET_ABD_F);
    }

    /**
     * @brief output = (input <mode> 0) ? 1 : 0, over shape. Out of place; pass output == input to operate in place.
     *
     * @tparam mode: Comparison against zero
     * @tparam format: Format Dest holds: Float32, Float16_b, Bfp8_b, Bfp4_b, Int32, or UInt32 and UInt16 (Eq and Ne
     *         only)
     * @tparam sync: Dest sync mode, values = <SyncHalf/SyncFull>
     * @tparam shape: Region of the output and input tiles to process
     * @tparam padding: Whether the call may compute on lanes outside shape. See @ref PaddingAgnostic.
     * @param output: Dest tile the result is written to
     * @param input: Dest tile read
     * @note Call @ref init before this function.
     */
    template <
        CompareZeroMode mode,
        ::DataFormat format,
        ckernel::DstSync sync,
        ckernel::TensorShape shape,
        PaddingAgnostic padding = PaddingAgnostic::Yes>
    [[gnu::always_inline]] static void execute(const std::uint32_t output, const std::uint32_t input) {
        static_assert(
            is_floating(format) || is_integral(format),
            "CompareZero: Dest format must be Float32, Float16_b, Bfp8_b, Bfp4_b, Int32, UInt32 or UInt16");
        static_assert(
            !is_unsigned(format) || (mode != CompareZeroMode::Lt && mode != CompareZeroMode::Gt &&
                                     mode != CompareZeroMode::Le && mode != CompareZeroMode::Ge),
            "CompareZero: UInt32 and UInt16 support Eq and Ne only");
        assert_shape_walkable<shape>();
        assert_walk_agnostic<shape, padding>();
        LLK_VALIDATE_TENSOR_SHAPE_MATH("llk::sfpu::CompareZero::execute", shape);
        assert_dest_index_valid<sync>(output);
        assert_dest_index_valid<sync>(input);
        SAN_HOOK(unsupported());

        if constexpr (is_floating(format)) {
            compare_float<mode, shape, padding>(output, input);
        } else if constexpr (format == ::DataFormat::Int32) {
            compare_int32<mode, shape, padding>(output, input);
        } else {
            compare_predicated<mode, format, shape, padding>(output, input);
        }
    }

    /// @brief No-op: CompareZero leaves nothing to restore.
    static void uninit() {}
};

}  // namespace llk::sfpu
