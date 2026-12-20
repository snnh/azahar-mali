#!/usr/bin/env bash
# Collect CPU profiles and scheduling traces for an Azahar profiling build.
#
# Build a non-debuggable, profileable package first:
#   ./gradlew :app:assembleVanillaRelWithDebInfoLite
#
# Then, with the game running in the target scene:
#   scripts/bench_native.sh --mode all --duration 20
#
# Outputs (under log/profile-<timestamp>/ by default):
#   stat.txt, perf.data + simpleperf-report.html, perfetto-trace, perfetto.cfg
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"

APP_ID="org.azahar_emu.azahar.mali.debug"
ACTIVITY="org.citra.citra_emu.ui.main.MainActivity"
DURATION=20
DELAY=2
FREQ=1000
MODE="all"
OUT_DIR=""
LAUNCH=0
NATIVE_LIB_DIR=""
NDK_PATH=""

usage() {
    cat <<'USAGE'
Usage: scripts/bench_native.sh [options]

Options:
  --app-id <package>          App package (default: org.azahar_emu.azahar.mali.debug)
  --activity <class>          Activity class for --launch (default: org.citra.citra_emu.ui.main.MainActivity)
  --mode <list>               Comma list of: stat,record,trace,all (default: all)
  --duration <seconds>        Collection duration per mode (default: 20)
  --delay <seconds>           Wait after checking PID / launching (default: 2)
  --freq <hz>                 simpleperf sampling frequency (default: 1000)
  --out-dir <dir>             Output directory (default: log/profile-<timestamp>)
  --launch                    Launch the activity before collecting (otherwise use the running game)
  --native-lib-dir <dir>      Unstripped lib directory for symbols (auto-detected if omitted)
  --ndk <dir>                 Android NDK path (auto-detected if omitted)
  -h, --help                  Show this help

Modes:
  stat   simpleperf stat (task-clock / cycles / instructions)
  record simpleperf record + HTML report with symbols when available
  trace  perfetto ftrace sched_switch/sched_wakeup + cpu_frequency/cpu_idle + process_stats

Requires adb, python3, and a connected device. The profiling build must be installed and
profileable (relWithDebInfoLite has the manifest overlay); release builds are not profileable.
USAGE
}

die() {
    echo "error: $*" >&2
    exit 1
}

is_uint() {
    [[ "$1" =~ ^[0-9]+$ ]]
}

while [[ $# -gt 0 ]]; do
    case "$1" in
        --app-id) APP_ID="${2:?}"; shift 2 ;;
        --activity) ACTIVITY="${2:?}"; shift 2 ;;
        --mode) MODE="${2:?}"; shift 2 ;;
        --duration) DURATION="${2:?}"; shift 2 ;;
        --delay) DELAY="${2:?}"; shift 2 ;;
        --freq) FREQ="${2:?}"; shift 2 ;;
        --out-dir) OUT_DIR="${2:?}"; shift 2 ;;
        --launch) LAUNCH=1; shift ;;
        --native-lib-dir) NATIVE_LIB_DIR="${2:?}"; shift 2 ;;
        --ndk) NDK_PATH="${2:?}"; shift 2 ;;
        -h|--help) usage; exit 0 ;;
        *) die "unknown argument: $1 (use --help)" ;;
    esac
done

is_uint "$DURATION" && (( DURATION > 0 )) || die "--duration must be a positive integer"
is_uint "$DELAY" || die "--delay must be a non-negative integer"
is_uint "$FREQ" && (( FREQ > 0 )) || die "--freq must be a positive integer"

case "$MODE" in
    all) MODES=(stat record trace) ;;
    *)
        IFS=',' read -r -a MODES <<< "$MODE"
        for mode in "${MODES[@]}"; do
            case "$mode" in
                stat|record|trace) ;;
                *) die "unknown mode: $mode" ;;
            esac
        done
        ;;
esac

ADB_BIN="${ADB:-}"
if [[ -z "$ADB_BIN" ]]; then
    if command -v adb >/dev/null 2>&1; then
        ADB_BIN="$(command -v adb)"
    elif [[ -n "${ANDROID_HOME:-}" && -x "${ANDROID_HOME}/platform-tools/adb" ]]; then
        ADB_BIN="${ANDROID_HOME}/platform-tools/adb"
    elif [[ -x "${REPO_ROOT}/.buildenv/opt/android-sdk/platform-tools/adb" ]]; then
        ADB_BIN="${REPO_ROOT}/.buildenv/opt/android-sdk/platform-tools/adb"
    fi
fi
[[ -n "$ADB_BIN" && -x "$ADB_BIN" ]] || die "adb not found (set ADB or ANDROID_HOME)"
"$ADB_BIN" get-state >/dev/null 2>&1 || die "no adb device connected"

if [[ -z "$NDK_PATH" ]]; then
    if [[ -n "${ANDROID_NDK_HOME:-}" ]]; then
        NDK_PATH="$ANDROID_NDK_HOME"
    elif [[ -n "${ANDROID_NDK_ROOT:-}" ]]; then
        NDK_PATH="$ANDROID_NDK_ROOT"
    elif [[ -d "${REPO_ROOT}/.buildenv/opt/android-sdk/ndk" ]]; then
        NDK_PATH="$(find "${REPO_ROOT}/.buildenv/opt/android-sdk/ndk" -mindepth 1 -maxdepth 1 -type d | sort -V | tail -n 1)"
    fi
fi
[[ -n "$NDK_PATH" && -d "$NDK_PATH" ]] || die "Android NDK not found (set --ndk or ANDROID_NDK_HOME)"
SIMPLEPERF_DIR="${NDK_PATH}/simpleperf"
[[ -x "${SIMPLEPERF_DIR}/bin/android/arm64/simpleperf" ]] || die "NDK simpleperf not found under ${SIMPLEPERF_DIR}"
[[ -f "${SIMPLEPERF_DIR}/app_profiler.py" ]] || die "NDK app_profiler.py not found under ${SIMPLEPERF_DIR}"

if [[ -z "$OUT_DIR" ]]; then
    OUT_DIR="${REPO_ROOT}/log/profile-$(date +%Y%m%d-%H%M%S)"
fi
mkdir -p "$OUT_DIR"

if [[ "$LAUNCH" -eq 1 ]]; then
    echo "Launching ${APP_ID}/${ACTIVITY}..."
    "$ADB_BIN" shell am start -n "${APP_ID}/${ACTIVITY}" >/dev/null || die "failed to launch activity"
fi
if [[ "$DELAY" -gt 0 ]]; then
    sleep "$DELAY"
fi

PID="$("$ADB_BIN" shell pidof -s "$APP_ID" | tr -d '\r')"
[[ -n "$PID" ]] || die "process ${APP_ID} is not running (start the game first or use --launch)"
echo "Profiling ${APP_ID} pid=${PID}, duration=${DURATION}s, freq=${FREQ}Hz, output=${OUT_DIR}"

if [[ -z "$NATIVE_LIB_DIR" ]]; then
    # Prefer the newest cxx object directory containing the unstripped shared library.
    while read -r _ path; do
        dir="$(dirname "$path")"
        if [[ -n "$dir" && -f "$dir/libcitra-android.so" ]]; then
            NATIVE_LIB_DIR="$dir"
            break
        fi
    done < <(find "${REPO_ROOT}/src/android/app/build/intermediates/cxx" \
        -name 'libcitra-android.so' -path '*/arm64-v8a/*' -printf '%T@ %p\n' 2>/dev/null \
        | sort -nr)
fi

RUN_ID="azahar-$(date +%s)-$$"
REMOTE_DIR="/data/local/tmp/${RUN_ID}"
"$ADB_BIN" shell mkdir -p "$REMOTE_DIR" || die "failed to create remote work directory"

SP_HOST="${SIMPLEPERF_DIR}/bin/android/arm64/simpleperf"
SP_DEV="${REMOTE_DIR}/simpleperf"
"$ADB_BIN" push "$SP_HOST" "$SP_DEV" >/dev/null || die "failed to push simpleperf"
"$ADB_BIN" shell chmod 755 "$SP_DEV" || die "failed to chmod simpleperf"

collect_stat() {
    echo "[stat] collecting..."
    local remote_stat="${REMOTE_DIR}/stat.txt"
    if ! "$ADB_BIN" shell "$SP_DEV" stat -p "$PID" --duration "$DURATION" -o "$remote_stat"; then
        echo "warning: simpleperf stat failed (permissions or unsupported counters)" >&2
        return 1
    fi
    "$ADB_BIN" pull "$remote_stat" "${OUT_DIR}/stat.txt" >/dev/null
    echo "[stat] saved ${OUT_DIR}/stat.txt"
}

collect_record() {
    echo "[record] collecting..."
    local args=(--pid "$PID"
        -r "-e task-clock:u -f ${FREQ} -g --duration ${DURATION}"
        -o "${OUT_DIR}/perf.data"
        --ndk_path "$NDK_PATH"
        --disable_adb_root)
    if [[ -n "$NATIVE_LIB_DIR" && -d "$NATIVE_LIB_DIR" ]]; then
        args+=(-lib "$NATIVE_LIB_DIR")
    fi
    if ! (cd "$OUT_DIR" && python3 "${SIMPLEPERF_DIR}/app_profiler.py" "${args[@]}"); then
        echo "warning: simpleperf record failed" >&2
        return 1
    fi
    echo "[record] saved ${OUT_DIR}/perf.data"
    if ! (cd "$OUT_DIR" && python3 "${SIMPLEPERF_DIR}/report_html.py" \
        -i "${OUT_DIR}/perf.data" -o "${OUT_DIR}/simpleperf-report.html" \
        --no-browser --ndk_path "$NDK_PATH"); then
        echo "warning: report_html.py failed; open perf.data with NDK simpleperf report" >&2
    else
        echo "[record] saved ${OUT_DIR}/simpleperf-report.html"
    fi
}

collect_trace() {
    echo "[trace] collecting..."
    local cfg="${OUT_DIR}/perfetto.cfg"
    local remote_trace="/data/misc/perfetto-traces/${RUN_ID}.perfetto-trace"
    cat > "$cfg" <<EOF2
buffers {
  size_kb: 65536
  fill_policy: RING_BUFFER
}
data_sources {
  config {
    name: "linux.ftrace"
    ftrace_config {
      ftrace_events: "sched/sched_switch"
      ftrace_events: "sched/sched_wakeup"
      ftrace_events: "sched/sched_wakeup_new"
      ftrace_events: "sched/sched_process_exit"
      ftrace_events: "power/cpu_frequency"
      ftrace_events: "power/cpu_idle"
      atrace_categories: "sched"
      atrace_categories: "freq"
      atrace_apps: "${APP_ID}"
      buffer_size_kb: 16384
      drain_period_ms: 250
    }
  }
}
data_sources {
  config {
    name: "linux.process_stats"
    process_stats_config {
      scan_all_processes_on_start: true
    }
  }
}
duration_ms: $((DURATION * 1000))
EOF2
    if ! "$ADB_BIN" shell perfetto -c - --txt -o "$remote_trace" < "$cfg"; then
        remote_trace="${REMOTE_DIR}/perfetto-trace"
        if ! "$ADB_BIN" shell perfetto -c - --txt -o "$remote_trace" < "$cfg"; then
            echo "warning: perfetto trace collection failed" >&2
            return 1
        fi
    fi
    "$ADB_BIN" pull "$remote_trace" "${OUT_DIR}/perfetto-trace" >/dev/null
    echo "[trace] saved ${OUT_DIR}/perfetto-trace (open with https://ui.perfetto.dev)"
}

failed=0
for mode in "${MODES[@]}"; do
    "collect_${mode}" || failed=1
    # Keep the target PID valid even if a mode restarted something unexpectedly.
    PID="$("$ADB_BIN" shell pidof -s "$APP_ID" | tr -d '\r')"
done

"$ADB_BIN" shell rm -rf "$REMOTE_DIR" >/dev/null 2>&1 || true
if [[ "$failed" -ne 0 ]]; then
    echo "One or more collectors failed; partial output is in ${OUT_DIR}" >&2
    exit 1
fi
echo "Done. Outputs in ${OUT_DIR}"
