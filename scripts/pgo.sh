#!/usr/bin/env bash
# Two-stage LLVM PGO helper for Android developer builds.
#
# Stages:
#   generate  Build a debuggable, profile-instrumented package (relWithDebInfo).
#   collect   Pull raw .profraw files from the installed debug package.
#   merge     Merge raw profiles with llvm-profdata.
#   use       Build a release package with -fprofile-instr-use=<merged.profdata>.
#
# Typical flow:
#   scripts/pgo.sh generate
#   # install the generated APK, run the target game/scene, then stop emulation normally
#   scripts/pgo.sh collect
#   scripts/pgo.sh merge
#   scripts/pgo.sh use
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"

APP_ID="org.azahar_emu.azahar.mali.debug"
WORK_DIR="${REPO_ROOT}/log/pgo"
PROFILE_FILE=""
GENERATE_OUTPUT_FILE="/data/user/0/${APP_ID}/files/azahar-%p.profraw"

usage() {
    cat <<'USAGE'
Usage: scripts/pgo.sh <command> [options]

Commands:
  generate                 Build instrumented Vanilla RelWithDebInfo APK.
  collect                  Pull raw profiles from the debug package via adb.
  merge                    Merge collected .profraw files into merged.profdata.
  use                      Build release APK using merged.profdata.
  all                      Run collect, merge, then use (profile already collected).

Options:
  --out-dir <dir>          Working/output directory (default: log/pgo).
  --profile <file>         Merged .profdata path for 'use' (default: <out-dir>/merged.profdata).
  --profile-file <path>    Device-side LLVM_PROFILE_FILE template for 'generate'
                           (default: /data/user/0/org.azahar_emu.azahar.mali.debug/files/azahar-%p.profraw).
  --app-id <package>       Debug package id for 'collect' (default: org.azahar_emu.azahar.mali.debug).
  -h, --help               Show this help.

Notes:
  - 'generate' uses the relWithDebInfo debug build (package suffix .debug), which is
    debuggable so adb run-as can read its files directory.
  - Stop emulation normally (return to the game list / exit the app) before 'collect'
    so the native hook writes the profile file.
  - The PGO options are developer-only and default OFF in normal builds.
USAGE
}

die() {
    echo "error: $*" >&2
    exit 1
}

COMMAND="${1:-}"
if [[ $# -gt 0 ]]; then shift; fi
case "${COMMAND}" in
    generate|collect|merge|use|all) ;;
    -h|--help|'') usage; exit 0 ;;
    *) usage; die "unknown command: ${COMMAND}" ;;
esac

while [[ $# -gt 0 ]]; do
    case "$1" in
        --out-dir) WORK_DIR="${2:?}"; shift 2 ;;
        --profile) PROFILE_FILE="${2:?}"; shift 2 ;;
        --profile-file) GENERATE_OUTPUT_FILE="${2:?}"; shift 2 ;;
        --app-id) APP_ID="${2:?}"; shift 2 ;;
        -h|--help) usage; exit 0 ;;
        *) die "unknown argument: $1" ;;
    esac
done

find_sdk() {
    if [[ -n "${ANDROID_HOME:-}" && -d "${ANDROID_HOME}" ]]; then
        echo "${ANDROID_HOME}"
    elif [[ -n "${ANDROID_SDK_ROOT:-}" && -d "${ANDROID_SDK_ROOT}" ]]; then
        echo "${ANDROID_SDK_ROOT}"
    elif [[ -d "${REPO_ROOT}/.buildenv/opt/android-sdk" ]]; then
        echo "${REPO_ROOT}/.buildenv/opt/android-sdk"
    else
        echo ""
    fi
}

find_ndk() {
    if [[ -n "${ANDROID_NDK_HOME:-}" && -d "${ANDROID_NDK_HOME}" ]]; then
        echo "${ANDROID_NDK_HOME}"
    elif [[ -n "${ANDROID_NDK_ROOT:-}" && -d "${ANDROID_NDK_ROOT}" ]]; then
        echo "${ANDROID_NDK_ROOT}"
    else
        local sdk
        sdk="$(find_sdk)"
        if [[ -n "${sdk}" && -d "${sdk}/ndk" ]]; then
            find "${sdk}/ndk" -mindepth 1 -maxdepth 1 -type d | sort -V | tail -n 1
        fi
    fi
}

find_adb() {
    if [[ -n "${ADB:-}" && -x "${ADB}" ]]; then
        echo "${ADB}"
    elif command -v adb >/dev/null 2>&1; then
        command -v adb
    else
        local sdk
        sdk="$(find_sdk)"
        if [[ -n "${sdk}" && -x "${sdk}/platform-tools/adb" ]]; then
            echo "${sdk}/platform-tools/adb"
        fi
    fi
}

run_gradle() {
    local sdk gradle_home
    sdk="$(find_sdk)"
    if [[ -x "${REPO_ROOT}/.buildenv/tools/ninja" && ":${PATH}:" != *":${REPO_ROOT}/.buildenv/tools:"* ]]; then
        export PATH="${REPO_ROOT}/.buildenv/tools:${PATH}"
    fi
    [[ -n "${sdk}" ]] || die "Android SDK not found (set ANDROID_HOME)"
    gradle_home="${GRADLE_USER_HOME:-}"
    if [[ -z "${gradle_home}" && -d "${REPO_ROOT}/.buildenv/gradle-home" ]]; then
        gradle_home="${REPO_ROOT}/.buildenv/gradle-home"
    fi
    local env_args=(
        "ANDROID_HOME=${sdk}"
        "ANDROID_SDK_ROOT=${sdk}"
        "ANDROID_USER_HOME=${ANDROID_USER_HOME:-${REPO_ROOT}/.buildenv/android-home}"
    )
    if [[ -n "${gradle_home}" ]]; then
        env_args+=("GRADLE_USER_HOME=${gradle_home}")
    fi
    if [[ -n "${CITRA_PGO_GENERATE:-}" ]]; then
        env_args+=("CITRA_PGO_GENERATE=${CITRA_PGO_GENERATE}")
    fi
    if [[ -n "${CITRA_PGO_OUTPUT_FILE:-}" ]]; then
        env_args+=("CITRA_PGO_OUTPUT_FILE=${CITRA_PGO_OUTPUT_FILE}")
    fi
    if [[ -n "${CITRA_PGO_PROFILE:-}" ]]; then
        env_args+=("CITRA_PGO_PROFILE=${CITRA_PGO_PROFILE}")
    fi
    local init_args=()
    if [[ -f "${REPO_ROOT}/.buildenv/gradle-init.gradle" ]]; then
        init_args+=(--init-script "${REPO_ROOT}/.buildenv/gradle-init.gradle")
    fi
    (
        cd "${REPO_ROOT}/src/android"
        env "${env_args[@]}" ./gradlew "${init_args[@]}" "$@"
    )
}

latest_debug_apk() {
    find "${REPO_ROOT}/src/android/app/build/outputs/apk/vanilla/relWithDebInfo" \
        -maxdepth 1 -name '*.apk' -printf '%T@ %p\n' 2>/dev/null \
        | sort -nr | head -n 1 | cut -d' ' -f2-
}

latest_release_apk() {
    find "${REPO_ROOT}/src/android/app/build/outputs/apk/vanilla/release" \
        -maxdepth 1 -name '*.apk' -printf '%T@ %p\n' 2>/dev/null \
        | sort -nr | head -n 1 | cut -d' ' -f2-
}

cmd_generate() {
    mkdir -p "${WORK_DIR}"
    echo "[pgo] building instrumented Vanilla RelWithDebInfo APK..."
    CITRA_PGO_GENERATE=1 CITRA_PGO_OUTPUT_FILE="${GENERATE_OUTPUT_FILE}" \
        run_gradle :app:assembleVanillaRelWithDebInfo
    local apk
    apk="$(latest_debug_apk)"
    [[ -n "${apk}" && -f "${apk}" ]] || die "instrumented APK not found"
    echo "[pgo] instrumented APK: ${apk}"
    echo "[pgo] device profile path: ${GENERATE_OUTPUT_FILE}"
}

cmd_collect() {
    local adb
    adb="$(find_adb)"
    [[ -n "${adb}" && -x "${adb}" ]] || die "adb not found"
    "${adb}" get-state >/dev/null 2>&1 || die "no adb device connected"
    mkdir -p "${WORK_DIR}"
    local found=0
    while IFS= read -r name; do
        name="${name%$'\r'}"
        [[ -n "${name}" && "${name}" == azahar-*.profraw ]] || continue
        "${adb}" exec-out run-as "${APP_ID}" cat "files/${name}" > "${WORK_DIR}/${name}"
        echo "[pgo] pulled ${WORK_DIR}/${name}"
        found=$((found + 1))
    done < <("${adb}" shell run-as "${APP_ID}" ls files 2>/dev/null || true)
    if [[ "${found}" -eq 0 ]]; then
        die "no azahar-*.profraw found in ${APP_ID}/files (did you stop emulation normally?)"
    fi
    echo "[pgo] collected ${found} profile(s) in ${WORK_DIR}"
}

cmd_merge() {
    local ndk profdata
    ndk="$(find_ndk)"
    [[ -n "${ndk}" && -d "${ndk}" ]] || die "Android NDK not found"
    profdata="${ndk}/toolchains/llvm/prebuilt/linux-x86_64/bin/llvm-profdata"
    [[ -x "${profdata}" ]] || die "llvm-profdata not found at ${profdata}"
    local raws=("${WORK_DIR}"/azahar-*.profraw)
    [[ -e "${raws[0]}" ]] || die "no .profraw files in ${WORK_DIR}"
    local target="${PROFILE_FILE:-${WORK_DIR}/merged.profdata}"
    "${profdata}" merge -o "${target}" "${raws[@]}"
    echo "[pgo] merged profile: ${target}"
}

cmd_use() {
    local profile="${PROFILE_FILE:-${WORK_DIR}/merged.profdata}"
    [[ -f "${profile}" ]] || die "merged profile not found: ${profile}"
    profile="$(realpath "${profile}")"
    echo "[pgo] building release APK with profile: ${profile}"
    CITRA_PGO_PROFILE="${profile}" run_gradle :app:assembleVanillaRelease
    local apk
    apk="$(latest_release_apk)"
    [[ -n "${apk}" && -f "${apk}" ]] || die "release APK not found"
    echo "[pgo] PGO release APK: ${apk}"
}

case "${COMMAND}" in
    generate) cmd_generate ;;
    collect) cmd_collect ;;
    merge) cmd_merge ;;
    use) cmd_use ;;
    all)
        if [[ -z "${PROFILE_FILE:-}" ]]; then
            PROFILE_FILE="${WORK_DIR}/merged.profdata"
        fi
        cmd_collect
        cmd_merge
        cmd_use
        ;;
esac
