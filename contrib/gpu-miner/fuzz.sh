#!/bin/bash
# Build the chain's parser fuzzer with AddressSanitizer and
# UndefinedBehaviorSanitizer, then run it: fuzz.sh [iterations]
#
#   contrib/gpu-miner/fuzz.sh 200000
#
# Every parser in src/parser_fuzz.cpp takes untrusted bytes, and the point is
# that a malformed one is caught by a sanitizer here instead of by a node in
# production. Set WORK to choose the scratch directory.
set -e
cd "$(dirname "$0")/../.."
WORK="${WORK:-/tmp/opencode}"
mkdir -p "$WORK"

# The SHA-256 variants the dispatcher in sha256.cpp calls: each needs its own
# instruction-set flags.
g++ -std=c++17 -c -O1 -msse4.1 -I src src/crypto/sha256_sse4.cpp -o "$WORK/sha256_sse4.o"
g++ -std=c++17 -c -O1 -msha -msse4.1 -DENABLE_SHANI -I src src/crypto/sha256_shani.cpp -o "$WORK/sha256_shani.o"
g++ -std=c++17 -c -O1 -msse4.1 -DENABLE_SSE41 -I src src/crypto/sha256_sse41.cpp -o "$WORK/sha256_sse41.o"
g++ -std=c++17 -c -O1 -mavx2 -msse4.1 -DENABLE_AVX2 -I src src/crypto/sha256_avx2.cpp -o "$WORK/sha256_avx2.o"

g++ -std=c++17 -g -O1 -fsanitize=address,undefined -fno-sanitize-recover=all \
  -DHAVE_CONFIG_H -I src/config -I src -I contrib/gpu-miner/src -I src/univalue/include -I src/secp256k1-zkp/include \
  contrib/gpu-miner/src/parser_fuzz.cpp \
  src/model/intmodel.cpp src/model/apm.cpp src/model/powv3.cpp src/model/round.cpp src/model/deltanet.cpp \
  src/model/stage.cpp src/model/optim.cpp \
  src/research/settlement.cpp src/research/attestation.cpp src/research/evaluator.cpp src/research/pool.cpp src/research/registry.cpp \
  src/crypto/matmulpow_ticket.cpp src/crypto/matmulpow_ticket_kernel.cpp \
  src/univalue/lib/univalue.cpp src/univalue/lib/univalue_get.cpp src/univalue/lib/univalue_read.cpp src/univalue/lib/univalue_write.cpp \
  contrib/gpu-miner/src/blake3_unit.c \
  src/hash.cpp src/uint256.cpp src/script/script.cpp src/primitives/transaction.cpp \
  src/crypto/sha256.cpp src/crypto/sha1.cpp src/crypto/sha512.cpp src/crypto/hmac_sha512.cpp src/crypto/ripemd160.cpp src/crypto/chacha20.cpp \
  src/util/strencodings.cpp src/util/time.cpp src/util/threadnames.cpp src/support/cleanse.cpp src/support/lockedpool.cpp \
  src/random.cpp src/randomenv.cpp src/fs.cpp src/logging.cpp src/pubkey.cpp src/key.cpp \
  "$WORK/sha256_sse4.o" "$WORK/sha256_shani.o" "$WORK/sha256_sse41.o" "$WORK/sha256_avx2.o" \
  src/secp256k1-zkp/.libs/libsecp256k1.a -o "$WORK/parser_fuzz" -lpthread -lboost_filesystem

ASAN_OPTIONS=detect_leaks=0 UBSAN_OPTIONS=halt_on_error=1 "$WORK/parser_fuzz" "${1:-200000}"
