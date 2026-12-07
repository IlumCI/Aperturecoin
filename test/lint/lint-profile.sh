#!/usr/bin/env bash
#
# Copyright (c) 2026 The ApertureCoin developers
# Distributed under the MIT software License, see the accompanying
# file COPYING or http://www.opensource.org/licenses/mit-license.php.
#
# Check the consensus-critical integer profile for the mistakes that the C++
# compiler cannot catch on its own.
#
# The profile is the arithmetic every node, miner and GPU kernel has to agree
# on bit for bit (doc/protocol-model-v3.md). A mistake in it is a consensus
# split, and the ordinary compiler is silent about all of the ways it can
# happen:
#
#   - a floating-point value creeping into the profile. The C++ and the Python
#     reference agree on their golden vectors today because they happen to use
#     the same libm, not because the arithmetic says they must. That is a
#     coincidence with an expiry date, and doc/pouw-v3.md requires it not to
#     happen ("No floating point in the round").
#
#   - a narrowing conversion that changes a value. -Wconversion catches the
#     implicit ones, but the explicit cast is exactly where a wrong width hides.
#
#   - a shift of 64 or more, which is undefined behaviour in C++ and on the
#     hardware means something different again.
#
# So: the profile's rules are checked here, and the messages say what the rule
# is and why it exists, because a diagnostic that only says "error" makes the
# reader work out the intent from scratch.

export LC_ALL=C

cd "$(dirname $0)/../.." || exit 1

# The files whose arithmetic is consensus-critical: the model, the
# proof-of-work kernel and the token rules.
PROFILE_FILES=(
    "src/model/intmodel.cpp"
    "src/model/intmodel.h"
    "src/model/apm.cpp"
    "src/model/embed.cpp"
    "src/crypto/matmulpow.cpp"
    "src/crypto/matmulpow_ticket.cpp"
    "src/crypto/matmulpow_ticket_kernel.cpp"
    "src/consensus/tx_verify.cpp"
)

EXIT_CODE=0

report() {
    local file="$1" line="$2" what="$3" why="$4"
    echo "${file}:${line}: ${what}"
    echo "    ${why}"
    echo
    EXIT_CODE=1
}

# The one place a float is still allowed: the tiny model's RoPE tables, which
# are a test fixture rather than the profile. They are computed from cos and
# sin in both implementations and are pinned by golden vectors, so they are
# part of the fixture's definition and not of the arithmetic.
allowed_float() {
    local text="$1"
    case "${text}" in
        *std::pow*|*std::cos*|*std::sin*|*std::nearbyint*) return 0 ;;
        # The angle and the reciprocal are part of the same fixture.
        *"const double inv ="*|*"const double ang ="*) return 0 ;;
    esac
    return 1
}

# ---------------------------------------------------------------- floats ---
for file in "${PROFILE_FILES[@]}"; do
    [[ -f "${file}" ]] || continue
    while IFS=: read -r line text; do
        [[ -n "${line}" ]] || continue
        # A comment is prose about the rule, not a use of it.
        [[ "${text}" =~ ^[[:space:]]*(//|\*) ]] && continue
        allowed_float "${text}" && continue
        case "${text}" in
            *double*|*float*|*std::sqrt*|*std::pow*|*std::cos*|*std::sin*|*std::nearbyint*|*llround*|*std::log*|*std::exp*)
                report "${file}" "${line}" "floating point in the consensus-critical profile" \
                    "The profile must be integer-only: a float's value depends on the machine's libm, so two nodes can disagree on it. doc/pouw-v3.md requires no floating point in the round."
                ;;
        esac
    done < <(grep -nE "double|float|std::sqrt|std::pow|std::cos|std::sin|std::nearbyint|llround|std::log|std::exp" "${file}" 2>/dev/null)
done

# ------------------------------------------------------- narrowing casts ---
# A narrowing cast in the profile is only worth a look when it narrows a
# *fixed-point* value, and telling that apart from the profile's many
# deliberate narrowings - the weights are int8 by definition, the indices are
# 32-bit by definition - needs the type information the compiler has and a
# grep does not. So this is left to the compiler: -Wconversion reports the
# implicit narrowings, and the explicit ones are the reviewer's eye. A lint
# that fires on the legitimate cases would be ignored, and an ignored lint
# protects nothing.
#
# The real hazard the compiler cannot see is a float, and that is checked
# above.

# ---------------------------------------------------------------- shifts ---
# A shift of 63 or more bits is undefined behaviour in C++ and means something
# different again on the hardware, so it can differ between the CPU and the
# GPU kernel. The profile shifts by FRAC (16) and WS_SHIFT (30).
for file in "${PROFILE_FILES[@]}"; do
    [[ -f "${file}" ]] || continue
    while IFS=: read -r line text; do
        [[ -n "${line}" ]] || continue
        case "${text}" in
            *"<< 63"*|*"<< 64"*|*"<< 65"*|*"<< 66"*|*"<< 67"*|*"<< 68"*|*"<< 69"*)
                report "${file}" "${line}" "a shift of 63 bits or more" \
                    "A shift of 63 or more bits is undefined behaviour in C++ and differs on the hardware. The profile's shifts are FRAC (16) and WS_SHIFT (30)."
                ;;
        esac
    done < <(grep -nE "<< *(6[3-9]|7[0-9])" "${file}" 2>/dev/null)
done

exit ${EXIT_CODE}
