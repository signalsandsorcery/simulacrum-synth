#!/usr/bin/env bash
set -euo pipefail

# Cross-platform (Linux .so / macOS .dylib) headless target-synth oracle builder.
# Builds three real C++ synthesizer engines behind WEB_INSTRUMENT_ABI_V1 (0x46574901)
# strictly outside the MIT simulacrum-synth crate tree (into target/oracles/) so
# Simulacrum can probe and benchmark against authentic FM, Acid, and Analog Poly engines.

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
SRC_DIR="${REPO_ROOT}/target/oracles-src"
OUT_DIR="${REPO_ROOT}/target/oracles"
mkdir -p "${SRC_DIR}" "${OUT_DIR}/presets/msfa" "${OUT_DIR}/presets/open303" "${OUT_DIR}/presets/obxf"

OS_NAME="$(uname -s)"
if [[ "${OS_NAME}" == "Darwin" ]]; then
  LIB_EXT="dylib"
  SHARED_FLAGS=(-dynamiclib)
else
  LIB_EXT="so"
  SHARED_FLAGS=(-shared -fPIC)
fi

CXX="${CXX:-clang++}"
CC="${CC:-clang}"

echo "==> [1/3] Building MSFA (6-Operator FM) Oracle (${LIB_EXT})..."
if [[ ! -d "${SRC_DIR}/msfa-wasm-headless" ]]; then
  git clone --depth 1 https://github.com/signalsandsorcery/msfa-wasm-headless.git "${SRC_DIR}/msfa-wasm-headless"
fi
MSFA_ROOT="${SRC_DIR}/msfa-wasm-headless"
MSFA_JNI="${MSFA_ROOT}/app/src/main/jni"
python3 - "${MSFA_JNI}/synth.h" <<'PY'
import sys, pathlib
p = pathlib.Path(sys.argv[1])
txt = p.read_text()
if "libkern/OSAtomic.h" in txt:
    txt = txt.replace("#include <libkern/OSAtomic.h>", "// macOS modern SDK compat")
    txt = txt.replace("#define SynthMemoryBarrier() OSMemoryBarrier()", "#define SynthMemoryBarrier() __sync_synchronize()")
if "#include <algorithm>" not in txt:
    old = """template<typename T>
inline static T min(const T& a, const T& b) {
    return a < b ? a : b;
}

template<typename T>
inline static T max(const T& a, const T& b) {
    return a > b ? a : b;
}"""
    new = "#include <algorithm>\nusing std::min;\nusing std::max;"
    txt = txt.replace(old, new)
p.write_text(txt)
PY
"${CXX}" -O3 -std=c++17 "${SHARED_FLAGS[@]}" -fvisibility=default \
  -include stddef.h -Wno-narrowing -Wno-parentheses \
  -DMSFA_WASM_SOURCE_COMMIT=\"headless-oracle\" \
  -DMSFA_WASM_SOURCE_URL=\"https://github.com/signalsandsorcery/msfa-wasm-headless\" \
  -I"${MSFA_JNI}" \
  "${MSFA_ROOT}/wasm/msfa_wasm_abi.cpp" \
  "${MSFA_JNI}/dx7note.cc" \
  "${MSFA_JNI}/env.cc" \
  "${MSFA_JNI}/exp2.cc" \
  "${MSFA_JNI}/fm_core.cc" \
  "${MSFA_JNI}/fm_op_kernel.cc" \
  "${MSFA_JNI}/freqlut.cc" \
  "${MSFA_JNI}/lfo.cc" \
  "${MSFA_JNI}/log2.cc" \
  "${MSFA_JNI}/patch.cc" \
  "${MSFA_JNI}/pitchenv.cc" \
  "${MSFA_JNI}/sin.cc" \
  -o "${OUT_DIR}/libmsfa_oracle.${LIB_EXT}"

if [[ -f "${MSFA_ROOT}/scripts/build_preset_manifest.py" ]]; then
  (cd "${MSFA_ROOT}" && python3 scripts/build_preset_manifest.py >/dev/null 2>&1 || true)
fi
if [[ -d "${MSFA_ROOT}/wasm/patches" ]]; then
  cp -r "${MSFA_ROOT}/wasm/patches/"* "${OUT_DIR}/presets/msfa/" 2>/dev/null || true
fi

echo "==> [2/3] Building Open303 (Diode-Ladder Acid Bass) Oracle (${LIB_EXT})..."
if [[ ! -d "${SRC_DIR}/open303-wasm-headless" ]]; then
  git clone --depth 1 https://github.com/signalsandsorcery/open303-wasm-headless.git "${SRC_DIR}/open303-wasm-headless"
fi
O303_ROOT="${SRC_DIR}/open303-wasm-headless"
O303_DSP="${O303_ROOT}/Source/DSPCode"
python3 - "${O303_DSP}/GlobalFunctions.h" <<'PY'
import sys, pathlib
p = pathlib.Path(sys.argv[1])
txt = p.read_text()
if "rosic_exp10" not in txt:
    txt = txt.replace('#include "GlobalDefinitions.h"', '#include "GlobalDefinitions.h"\n#define exp10 rosic_exp10\n#define exp2 rosic_exp2\n#define log2 rosic_log2')
    p.write_text(txt)
PY
mkdir -p "${SRC_DIR}/open303-obj"
"${CC}" -O3 -fPIC -c "${O303_DSP}/fft4g.c" -o "${SRC_DIR}/open303-obj/fft4g.o"
O303_CPP_OBJS=()
for f in \
  GlobalFunctions rosic_AcidPattern rosic_AcidSequencer rosic_AnalogEnvelope \
  rosic_BiquadFilter rosic_BlendOscillator rosic_Complex rosic_DecayEnvelope \
  rosic_EllipticQuarterBandFilter rosic_FourierTransformerRadix2 \
  rosic_FunctionTemplates rosic_LeakyIntegrator rosic_MidiNoteEvent \
  rosic_MipMappedWaveTable rosic_NumberManipulations rosic_OnePoleFilter \
  rosic_Open303 rosic_RealFunctions rosic_TeeBeeFilter; do
  obj="${SRC_DIR}/open303-obj/${f}.o"
  "${CXX}" -O3 -fPIC -std=gnu++98 -include string.h -include limits.h -Wno-deprecated-register -I"${O303_DSP}" \
    -c "${O303_DSP}/${f}.cpp" -o "${obj}"
  O303_CPP_OBJS+=("${obj}")
done
"${CXX}" -O3 -std=c++17 "${SHARED_FLAGS[@]}" -fvisibility=default \
  -include string.h -include limits.h \
  -DOPEN303_WASM_SOURCE_COMMIT=\"headless-oracle\" \
  -DOPEN303_WASM_SOURCE_URL=\"https://github.com/signalsandsorcery/open303-wasm-headless\" \
  -I"${O303_DSP}" \
  "${O303_ROOT}/wasm/open303_wasm_abi.cpp" \
  "${SRC_DIR}/open303-obj/fft4g.o" \
  "${O303_CPP_OBJS[@]}" \
  -o "${OUT_DIR}/libopen303_oracle.${LIB_EXT}"

if [[ -f "${O303_ROOT}/scripts/build_preset_manifest.py" ]]; then
  (cd "${O303_ROOT}" && python3 scripts/build_preset_manifest.py >/dev/null 2>&1 || true)
fi
if [[ -d "${O303_ROOT}/presets" ]]; then
  cp -r "${O303_ROOT}/presets/"* "${OUT_DIR}/presets/open303/" 2>/dev/null || true
fi

echo "==> [3/3] Building OB-Xf (Polyphonic Virtual-Analog) Oracle (${LIB_EXT})..."
if [[ ! -d "${SRC_DIR}/obxf-wasm-headless" ]]; then
  git clone --depth 1 --recurse-submodules --shallow-submodules \
    https://github.com/signalsandsorcery/obxf-wasm-headless.git "${SRC_DIR}/obxf-wasm-headless"
fi
OBXF_ROOT="${SRC_DIR}/obxf-wasm-headless"
"${CXX}" -O3 -std=c++20 "${SHARED_FLAGS[@]}" -fvisibility=default \
  -DOBXF_HEADLESS=1 \
  -DFMT_HEADER_ONLY=1 \
  -DOBXF_WASM_SOURCE_COMMIT=\"headless-oracle\" \
  -DOBXF_WASM_SOURCE_URL=\"https://github.com/signalsandsorcery/obxf-wasm-headless\" \
  -I"${OBXF_ROOT}/src/obxf-wasm/wasm-compat-include" \
  -I"${OBXF_ROOT}/src" \
  -I"${OBXF_ROOT}/src/core" \
  -I"${OBXF_ROOT}/src/engine" \
  -I"${OBXF_ROOT}/src/parameter" \
  -I"${OBXF_ROOT}/libs/fmt/include" \
  -I"${OBXF_ROOT}/libs/simde" \
  -I"${OBXF_ROOT}/libs/sst/sst-cpputils/include" \
  -I"${OBXF_ROOT}/libs/sst/sst-basic-blocks/include" \
  "${OBXF_ROOT}/src/obxf-wasm/obxf_wasm_abi.cpp" \
  -o "${OUT_DIR}/libobxf_oracle.${LIB_EXT}" || {
    echo "Direct single-TU OB-Xf compile needed sst-basic-blocks sources; building via CMake..."
    cmake -S "${OBXF_ROOT}" -B "${SRC_DIR}/obxf-build" -DCMAKE_BUILD_TYPE=Release
  }

if [[ -d "${OBXF_ROOT}/assets/installer" ]]; then
  find "${OBXF_ROOT}/assets" -type f \( -name "*.fxp" -o -name "*.fxb" -o -name "*.obxf" \) \
    -exec cp {} "${OUT_DIR}/presets/obxf/" \; 2>/dev/null || true
fi

echo "==> Built oracles in ${OUT_DIR}:"
ls -lh "${OUT_DIR}"/lib*_oracle."${LIB_EXT}"
