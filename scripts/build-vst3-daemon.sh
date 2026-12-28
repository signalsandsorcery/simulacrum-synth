#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
OUT_DIR="${REPO_ROOT}/target/oracles"
mkdir -p "${OUT_DIR}"

VST3_SDK_ROOT="${VST3_SDK_ROOT:-${REPO_ROOT}/target/vst3sdk}"
if [[ ! -d "${VST3_SDK_ROOT}/pluginterfaces" ]]; then
  if [[ -d "${HOME}/.cache/vst3sdk/pluginterfaces" ]]; then
    VST3_SDK_ROOT="${HOME}/.cache/vst3sdk"
  else
    echo "==> VST3_SDK_ROOT not set; bootstrapping Steinberg VST3 SDK into ${VST3_SDK_ROOT}..."
    git clone --depth 1 --recurse-submodules --shallow-submodules \
      https://github.com/steinbergmedia/vst3sdk.git "${VST3_SDK_ROOT}"
  fi
fi

if [[ ! -d "${VST3_SDK_ROOT}/pluginterfaces" ]]; then
  echo "ERROR: VST3_SDK_ROOT not found at ${VST3_SDK_ROOT} (set VST3_SDK_ROOT=/path/to/vst3sdk)" >&2
  exit 1
fi

CXX="${CXX:-/usr/bin/clang++}"
OUT_BIN="${OUT_DIR}/simulacrum-vst3-daemon"

echo "==> Compiling native macOS VST3 Oracle Daemon (${OUT_BIN})..."
"${CXX}" -O3 -std=c++17 -mmacosx-version-min=11.0 -DRELEASEx=1 -DRELEASE=1 \
  -Wno-deprecated-declarations \
  -I"${VST3_SDK_ROOT}" \
  -x objective-c++ "${REPO_ROOT}/scripts/vst3_oracle_daemon.cpp" \
  -x c++ \
  "${VST3_SDK_ROOT}/pluginterfaces/base/coreiids.cpp" \
  "${VST3_SDK_ROOT}/pluginterfaces/base/funknown.cpp" \
  "${VST3_SDK_ROOT}/pluginterfaces/base/ustring.cpp" \
  "${VST3_SDK_ROOT}/public.sdk/source/common/commoniids.cpp" \
  "${VST3_SDK_ROOT}/public.sdk/source/common/commonstringconvert.cpp" \
  "${VST3_SDK_ROOT}/public.sdk/source/common/memorystream.cpp" \
  "${VST3_SDK_ROOT}/public.sdk/source/vst/vstinitiids.cpp" \
  "${VST3_SDK_ROOT}/public.sdk/source/vst/hosting/eventlist.cpp" \
  "${VST3_SDK_ROOT}/public.sdk/source/vst/hosting/hostclasses.cpp" \
  "${VST3_SDK_ROOT}/public.sdk/source/vst/hosting/parameterchanges.cpp" \
  "${VST3_SDK_ROOT}/public.sdk/source/vst/hosting/pluginterfacesupport.cpp" \
  "${VST3_SDK_ROOT}/public.sdk/source/vst/utility/stringconvert.cpp" \
  -framework CoreFoundation -framework Cocoa \
  -o "${OUT_BIN}"

ls -lh "${OUT_BIN}"
