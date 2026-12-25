#!/usr/bin/env python3
"""Summarize Azahar perf captures, GSP game intervals, and system wait breakdowns.

Set record_frame_times = 1 in [Debugging] before starting a game. Exit normally
without pausing during the capture (pauses are included), then run:
    python3 scripts/analyze_perf.py --target-fps 60 log/*_gsp.csv log/*_waits.csv
    python3 scripts/analyze_perf.py log/*_timeline.csv
The separate headerless CSV measures system work, not submission intervals.
GSP timestamps are not Android presentation timestamps or GPU execution times.

Capture CSV (header has FPS and Power(mW)): unweighted mean FPS and power, sample
count and zero-FPS sample count; frame percentiles are never inferred from
per-sample FPS. GSP series (single game_interval_ms header): sample count,
nearest-rank P95/P99 ms, counts over 1.5x / 2x frame budget and over 100 ms.
System wait CSV (_waits.csv; exact header interval_ms,emu_cpu_ms,worker_ms,
tick_ms,free_frame_ms,present_fence_ms,acquire_ms,present_ms): every row must
have all 8 fields, and all values must be finite and nonnegative. Only
emu_cpu_ms may be blank (unavailable; it is never treated as zero). For each
metric, including interval_ms and emu_cpu_ms: mean ms, nearest-rank P95/P99 ms,
max ms, and number of intervals with a nonzero value. CPU availability and
unavailable counts are reported too. interval_ms includes the frame limiter.
worker_ms covers command drain, tick_ms includes completion polls on uncached
ticks, free_frame_ms includes the queue lock, and present_fence_ms covers frame
reuse. acquire_ms and present_ms measure swapchain calls, excluding recreation.
These are host call durations, not necessarily blocked time or GPU execution.
Async calls count in the interval where they finish; timings can overlap.
--target-fps is ignored for waits and timeline: system VBlank and GSP timing differ.

Timeline CSV (_timeline.csv; exact header
event,start_us,end_us,swap_us,svc_calls,ipc_calls,gpu_commands): one system event
per waits row and one gsp event per gsp row, merged in nondecreasing end_us order.
start_us/end_us are nonnegative integer microseconds from the same steady origin;
consecutive events of the same kind must chain (start_us equals the previous end_us
of that kind). gsp rows leave swap_us, svc_calls, ipc_calls, gpu_commands blank.
For system rows swap_us is the measured StartSwap/EndSwap wall-clock accumulation in
microseconds (at most the system interval), and the last three columns are real
entry counts of BeginSVCProcessing/BeginIPCProcessing/BeginGPUProcessing in the
interval, not 1/64 samples and not durations.
A gsp gap is a gsp event with end_us - start_us > 100000 us (strictly > 100 ms);
its window is (start_us, end_us]. Covered system events are those whose end_us
(completion event time) lies in that window: an event ending at the gap end is
included, one ending at or before the gap start is excluded. This rule is stated
in the output as gap_window_rule. For each gap: covered system frame count, their
maximum system interval, system_time_covered (whether the gap lies inside the
overall system event time range: full, partial, or none, so a window at a
truncated capture boundary is not misread as missing frames), and the peak
_waits.csv emu_cpu_ms over the matching system row ordinals (1-based). The
optional waits file is found by replacing the _timeline.csv suffix with
_waits.csv. If it is missing, emu_cpu peaks are reported as n/a and waits_file
states the degradation; if present, it must have the exact waits header, one row
per system event, and each interval_ms must agree with the timeline system
interval within 1.001 us + duration_us * 2e-7 (both endpoints truncate to whole
microseconds plus single-precision rounding). Mismatch or truncation is an error.
Blank emu_cpu_ms is unavailable (never zero); the peak uses available covered
rows and is n/a when none exist.
System long frames are system events with end_us - start_us > 33330 us (strictly
> 33.33 ms); their count and interval/swap/count totals, means and maxima are
reported. Malformed, truncated, unsorted, or non-chaining timeline input is an
error. Timeline values are host steady times and entry counts, not Android
presentation timestamps, GPU execution times, or per-call durations.

Optional JIT CSV (_jit.csv; exact header start_us,end_us,jit_blocks,jit_total_ns,
jit_max_ns): found by replacing the _timeline.csv suffix with _jit.csv. One row
per system event (timeline system rows only, in order), each with the exact same
start_us and end_us integers as the timeline system event, and all five fields
nonnegative integers. jit_max_ns must not exceed jit_total_ns, and zero blocks
require zero jit_total_ns and jit_max_ns. If the capture predates JIT recording
or the file is missing, JIT fields are reported as n/a and jit_file is
unavailable (never zero and never synthesized). jit_total_ns/jit_max_ns are
host wall-clock block compilation durations on cache misses, not emulation-thread
CPU time; they are reported alongside interval_ms/emu_cpu_ms and are never
subtracted from them to attribute time. The report gives total blocks, total
wall time, longest single block, compile frames and time among the >33.33 ms
system long frames, the longest few system frames with t/interval/cpu/compile/
blocks, and per GSP >100 ms gap window the JIT totals over the same covered
system events used for the gap rule. A jit row count or timestamp mismatch, bad
integer, max>total, or zero-block nonzero time is an error.
"""
import argparse
import csv
import os
import sys
from bisect import bisect_right
from math import isfinite

GSP_COL, FPS_COL, POWER_COL = "game_interval_ms", "FPS", "Power(mW)"
WAITS_COLS = ("interval_ms", "emu_cpu_ms", "worker_ms", "tick_ms",
              "free_frame_ms", "present_fence_ms", "acquire_ms", "present_ms")
CPU_COL = "emu_cpu_ms"
TIMELINE_COLS = ("event", "start_us", "end_us", "swap_us", "svc_calls",
                 "ipc_calls", "gpu_commands")
GSP_EVENT, SYSTEM_EVENT = "gsp", "system"
GSP_GAP_US = 100000
SYSTEM_LONG_US = 33330
TIMELINE_SUFFIX = "_timeline.csv"
JIT_COLS = ("start_us", "end_us", "jit_blocks", "jit_total_ns", "jit_max_ns")
LONGEST_FRAMES = 5
JIT_TIME_RULE = ("jit_time_rule: jit_*_ms are host steady wall-clock block "
                 "compilation durations (cache misses), not emulation-thread CPU "
                 "time, and are never subtracted from interval_ms or emu_cpu_ms")


def die(msg):
    sys.exit(f"error: {msg}")


def number(text, where, col, positive=False):
    raw = text.strip()
    if not raw:
        die(f"{where}: empty value in column {col!r}")
    try:
        value = float(raw)
    except ValueError:
        die(f"{where}: invalid value {text!r} in column {col!r}")
    if not isfinite(value):
        die(f"{where}: non-finite value {text!r} in column {col!r}")
    if value < 0 or (positive and value == 0):
        die(f"{where}: out of range value {text!r} in column {col!r}")
    return value


def uint(text, where, col):
    raw = text.strip()
    if not raw:
        die(f"{where}: empty value in column {col!r}")
    if not (raw.isascii() and raw.isdigit()):
        die(f"{where}: invalid nonnegative integer {text!r} in column {col!r}")
    return int(raw)


def read_table(path):
    try:
        with open(path, encoding="utf-8-sig", newline="") as handle:
            rows = [(n, r) for n, r in enumerate(csv.reader(handle), 1)
                    if any(c.strip() for c in r)]
    except (OSError, UnicodeError, csv.Error) as exc:
        die(f"{path}: cannot read file ({exc})")
    if not rows:
        die(f"{path}: empty file (no header row)")
    return [c.strip() for c in rows[0][1]], rows[1:]


def nearest_rank(ordered, pct):
    return ordered[(pct * len(ordered) - 1) // 100]


def analyze_capture(path, header, body):
    fps_at, power_at = header.index(FPS_COL), header.index(POWER_COL)
    need = max(fps_at, power_at) + 1
    fps, power, zeros = [], [], 0
    for line, row in body:
        where = f"{path}:{line}"
        if len(row) < need:
            die(f"{where}: truncated row, expected {need} fields")
        sample = number(row[fps_at], where, FPS_COL)
        power.append(number(row[power_at], where, POWER_COL))
        fps.append(sample)
        zeros += sample == 0.0
    if not fps:
        die(f"{path}: header only, no samples")
    print(f"== {path} ==\nformat: capture (FPS + Power(mW))\n"
          f"samples: {len(fps)}\nmean_fps: {sum(fps) / len(fps):.2f}\n"
          f"zero_fps_samples: {zeros}\nmean_power_mw: {sum(power) / len(power):.2f}")


def analyze_gsp(path, body, target_fps):
    budget = 1000.0 / target_fps
    intervals = []
    for line, row in body:
        where = f"{path}:{line}"
        if len(row) != 1:
            die(f"{where}: expected 1 field, got {len(row)}")
        intervals.append(number(row[0], where, GSP_COL, positive=True))
    if not intervals:
        die(f"{path}: header only, no samples")
    intervals.sort()
    print(f"== {path} ==\nformat: gsp time series ({GSP_COL})\n"
          f"target_fps: {target_fps}\nframe_budget_ms: {budget:.3f}\n"
          f"samples: {len(intervals)}\n"
          f"p95_ms: {nearest_rank(intervals, 95):.3f}\n"
          f"p99_ms: {nearest_rank(intervals, 99):.3f}\n"
          f"over_1.5x_budget: {sum(1 for v in intervals if v > 1.5 * budget)}\n"
          f"over_2x_budget: {sum(1 for v in intervals if v > 2.0 * budget)}\n"
          f"over_100ms: {sum(1 for v in intervals if v > 100.0)}")


def parse_waits(path, body):
    width = len(WAITS_COLS)
    rows = []
    for line, row in body:
        where = f"{path}:{line}"
        if len(row) != width:
            die(f"{where}: expected {width} fields, got {len(row)}")
        vals = []
        for idx, col in enumerate(WAITS_COLS):
            raw = row[idx]
            if col == CPU_COL and not raw.strip():
                vals.append(None)
            else:
                vals.append(number(raw, where, col))
        rows.append(vals)
    return rows


def analyze_waits(path, body):
    rows = parse_waits(path, body)
    if not rows:
        die(f"{path}: header only, no samples")
    values = {col: [] for col in WAITS_COLS}
    cpu_at = WAITS_COLS.index(CPU_COL)
    cpu_unavailable = 0
    for row in rows:
        for idx, col in enumerate(WAITS_COLS):
            if idx == cpu_at and row[idx] is None:
                cpu_unavailable += 1
                continue
            values[col].append(row[idx])
    samples = len(rows)
    print(f"== {path} ==\n"
          "format: waits (system-frame wait breakdown, ms)\n"
          "note: async calls count in their completion interval; waits "
          "can overlap; call durations include polls and are not GPU times\n"
          f"samples: {samples}")
    for col in WAITS_COLS:
        vals = values[col]
        if col == CPU_COL:
            print(f"{col}_available: {len(vals)}\n"
                  f"{col}_unavailable: {cpu_unavailable}")
        if not vals:
            for stat in ("mean", "p95", "p99", "max", "nonzero_intervals"):
                print(f"{col}_{stat}: n/a")
            continue
        ordered = sorted(vals)
        print(f"{col}_mean: {sum(ordered) / len(ordered):.3f}\n"
              f"{col}_p95: {nearest_rank(ordered, 95):.3f}\n"
              f"{col}_p99: {nearest_rank(ordered, 99):.3f}\n"
              f"{col}_max: {ordered[-1]:.3f}\n"
              f"{col}_nonzero_intervals: {sum(1 for v in ordered if v > 0.0)}")


def parse_timeline(path, body):
    events = []
    last_end = None
    last_kind_end = {}
    width = len(TIMELINE_COLS)
    for line, row in body:
        where = f"{path}:{line}"
        if len(row) != width:
            die(f"{where}: expected {width} fields, got {len(row)}")
        event = row[0].strip()
        if event not in (SYSTEM_EVENT, GSP_EVENT):
            die(f"{where}: unknown event {row[0]!r}; expected 'system' or 'gsp'")
        start = uint(row[1], where, "start_us")
        end = uint(row[2], where, "end_us")
        if end < start:
            die(f"{where}: end_us {end} is before start_us {start}")
        if event in last_kind_end and start != last_kind_end[event]:
            die(f"{where}: {event} start_us {start} does not continue previous "
                f"{event} end_us {last_kind_end[event]}")
        if last_end is not None and end < last_end:
            die(f"{where}: end_us {end} is before previous event end_us {last_end}; "
                "timeline is not ordered")
        last_kind_end[event] = end
        last_end = end
        if event == GSP_EVENT:
            for idx in range(3, width):
                if row[idx].strip():
                    die(f"{where}: gsp event must leave column "
                        f"{TIMELINE_COLS[idx]!r} blank")
            tail = None
        else:
            tail = tuple(uint(row[idx], where, TIMELINE_COLS[idx])
                         for idx in range(3, width))
            if tail[0] > end - start:
                die(f"{where}: swap_us {tail[0]} exceeds system interval {end - start} us")
        events.append((event, start, end, tail))
    if not events:
        die(f"{path}: header only, no events")
    return events


def find_sibling_path(path, suffix):
    if not path.endswith(TIMELINE_SUFFIX):
        return None
    return path[:-len(TIMELINE_SUFFIX)] + suffix


def find_waits_path(path):
    return find_sibling_path(path, "_waits.csv")


def load_timeline_waits(path, system):
    waits_path = find_waits_path(path)
    if waits_path is None:
        return None, False, "unavailable (filename does not end with _timeline.csv)"
    if not os.path.isfile(waits_path):
        return None, False, f"unavailable ({waits_path} not found)"
    header, body = read_table(waits_path)
    if header != list(WAITS_COLS):
        die(f"{waits_path}: unrecognized header; expected waits columns "
            f"{','.join(WAITS_COLS)}")
    rows = parse_waits(waits_path, body)
    if not rows:
        die(f"{waits_path}: header only, no samples")
    if len(rows) != len(system):
        die(f"{waits_path}: {len(rows)} waits rows do not match "
            f"{len(system)} system events in {path}")
    for idx, ((start, end, _), row) in enumerate(zip(system, rows), 1):
        duration = end - start
        tolerance = 1.001 + duration * 2e-7
        if abs(row[0] * 1000.0 - duration) > tolerance:
            die(f"{waits_path}: waits row {idx} interval_ms {row[0]:.6f} does not "
                f"match timeline system interval {duration / 1000.0:.6f} ms "
                f"within {tolerance:.3f} us")
    return rows, True, f"matched {waits_path}"


def load_timeline_jit(path, system):
    jit_path = find_sibling_path(path, "_jit.csv")
    if jit_path is None:
        return None, False, "unavailable (filename does not end with _timeline.csv)"
    if not os.path.isfile(jit_path):
        return None, False, f"unavailable ({jit_path} not found)"
    header, body = read_table(jit_path)
    if header != list(JIT_COLS):
        die(f"{jit_path}: unrecognized header; expected jit columns "
            f"{','.join(JIT_COLS)}")
    width = len(JIT_COLS)
    rows = []
    for line, row in body:
        where = f"{jit_path}:{line}"
        if len(row) != width:
            die(f"{where}: expected {width} fields, got {len(row)}")
        values = tuple(uint(row[idx], where, JIT_COLS[idx]) for idx in range(width))
        start, end, blocks, total, peak = values
        if end < start:
            die(f"{where}: end_us {end} is before start_us {start}")
        if peak > total:
            die(f"{where}: jit_max_ns {peak} exceeds jit_total_ns {total}")
        if blocks == 0 and (total != 0 or peak != 0):
            die(f"{where}: jit_blocks is 0 but jit_total_ns {total} or jit_max_ns "
                f"{peak} is nonzero")
        rows.append(values)
    if len(rows) != len(system):
        die(f"{jit_path}: {len(rows)} jit rows do not match {len(system)} system "
            f"events in {path}")
    for idx, ((start, end, _), row) in enumerate(zip(system, rows), 1):
        if (row[0], row[1]) != (start, end):
            die(f"{jit_path}: jit row {idx} start_us,end_us {row[0]},{row[1]} do "
                f"not match timeline system event {start},{end}")
    return rows, True, f"matched {jit_path}"


def jit_totals(jit_rows, indices=None):
    selected = jit_rows if indices is None else [jit_rows[i] for i in indices]
    blocks = sum(row[2] for row in selected)
    total = sum(row[3] for row in selected)
    peak = max((row[4] for row in selected), default=0)
    frames = sum(1 for row in selected if row[2] > 0)
    return blocks, total, peak, frames


def analyze_timeline(path, events):
    system = [(start, end, tail) for event, start, end, tail in events
              if event == SYSTEM_EVENT]
    gsp = [(start, end) for event, start, end, _ in events if event == GSP_EVENT]
    waits_rows, waits_ok, waits_note = load_timeline_waits(path, system)
    jit_rows, jit_ok, jit_note = load_timeline_jit(path, system)
    print(f"== {path} ==\n"
          "format: timeline (merged system/gsp events, steady microseconds)\n"
          f"events: {len(events)}\n"
          f"system_frames: {len(system)}\n"
          f"gsp_frames: {len(gsp)}\n"
          f"waits_file: {waits_note}\n"
          f"jit_file: {jit_note}\n"
          f"{JIT_TIME_RULE}")
    if jit_ok:
        blocks, total, peak, frames = jit_totals(jit_rows)
        print(f"jit_blocks_total: {blocks}\n"
              f"jit_total_ms: {total / 1e6:.3f}\n"
              f"jit_max_block_ms: {peak / 1e6:.3f}\n"
              f"jit_frames_with_blocks: {frames}")
    else:
        print("jit_blocks_total: n/a\n"
              "jit_total_ms: n/a\n"
              "jit_max_block_ms: n/a\n"
              "jit_frames_with_blocks: n/a")
    system_ends = [end for _, end, _ in system]
    gaps = [(start, end) for start, end in gsp if end - start > GSP_GAP_US]
    print(f"gsp_gaps_over_100ms: {len(gaps)}\n"
          "gap_window_rule: system events whose end_us (completion) lies in "
          "(gap start_us, gap end_us]")
    sys_start = system[0][0] if system else None
    sys_end = system[-1][1] if system else None
    cpu_at = WAITS_COLS.index(CPU_COL)
    for gap_idx, (start, end) in enumerate(gaps, 1):
        lo = bisect_right(system_ends, start)
        hi = bisect_right(system_ends, end)
        print(f"gsp_gap_{gap_idx}:\n"
              f"  start_ms: {start / 1000:.3f}\n"
              f"  end_ms: {end / 1000:.3f}\n"
              f"  gsp_interval_ms: {(end - start) / 1000:.3f}\n"
              f"  system_frames: {hi - lo}")
        if hi > lo:
            longest = max(system[i][1] - system[i][0] for i in range(lo, hi))
            print(f"  system_max_interval_ms: {longest / 1000:.3f}")
        else:
            print("  system_max_interval_ms: n/a")
        if not waits_ok:
            print("  waits_emu_cpu_peak_ms: n/a")
        else:
            available = [waits_rows[i][cpu_at] for i in range(lo, hi)
                         if waits_rows[i][cpu_at] is not None]
            unavailable = sum(1 for i in range(lo, hi)
                              if waits_rows[i][cpu_at] is None)
            if available:
                print(f"  waits_emu_cpu_peak_ms: {max(available):.3f}")
            else:
                print("  waits_emu_cpu_peak_ms: n/a")
            if unavailable:
                print(f"  waits_emu_cpu_unavailable_in_window: {unavailable}")
        if sys_start is None or end <= sys_start or start >= sys_end:
            covered = "none"
        elif start >= sys_start and end <= sys_end:
            covered = "full"
        else:
            covered = "partial"
        print(f"  system_time_covered: {covered}")
        if not jit_ok or hi <= lo:
            print("  jit_blocks: n/a\n"
                  "  jit_total_ms: n/a\n"
                  "  jit_max_block_ms: n/a\n"
                  "  jit_frames_with_blocks: n/a")
        else:
            blocks, total, peak, frames = jit_totals(jit_rows, range(lo, hi))
            print(f"  jit_blocks: {blocks}\n"
                  f"  jit_total_ms: {total / 1e6:.3f}\n"
                  f"  jit_max_block_ms: {peak / 1e6:.3f}\n"
                  f"  jit_frames_with_blocks: {frames}")

    long_frames = [(idx, start, end, tail) for idx, (start, end, tail)
                   in enumerate(system) if end - start > SYSTEM_LONG_US]
    print(f"system_long_frames_gt_33.33ms: {len(long_frames)}")
    if not long_frames:
        for label in ("interval_ms", "swap_ms", "svc_calls", "ipc_calls",
                      "gpu_commands"):
            print(f"system_long_{label}: n/a")
        print("system_long_jit_frames: n/a\n"
              "system_long_jit_total_ms: n/a\n"
              "system_long_jit_max_ms: n/a")
    else:
        def ms_stats(label, values_us):
            total = sum(values_us)
            print(f"system_long_{label}: total={total / 1000:.3f} "
                  f"mean={total / len(values_us) / 1000:.3f} "
                  f"max={max(values_us) / 1000:.3f}")

        def count_stats(label, values):
            total = sum(values)
            print(f"system_long_{label}: total={total} "
                  f"mean={total / len(values):.2f} max={max(values)}")

        ms_stats("interval_ms", [end - start for _, start, end, _ in long_frames])
        ms_stats("swap_ms", [tail[0] for _, _, _, tail in long_frames])
        count_stats("svc_calls", [tail[1] for _, _, _, tail in long_frames])
        count_stats("ipc_calls", [tail[2] for _, _, _, tail in long_frames])
        count_stats("gpu_commands", [tail[3] for _, _, _, tail in long_frames])
        if not jit_ok:
            print("system_long_jit_frames: n/a\n"
                  "system_long_jit_total_ms: n/a\n"
                  "system_long_jit_max_ms: n/a")
        else:
            indices = [idx for idx, _, _, _ in long_frames]
            blocks, total, peak, frames = jit_totals(jit_rows, indices)
            print(f"system_long_jit_frames: {frames}\n"
                  f"system_long_jit_total_ms: {total / 1e6:.3f}\n"
                  f"system_long_jit_max_ms: {peak / 1e6:.3f}")

    if not system:
        print("system_longest_frames: n/a")
        return
    order = sorted(range(len(system)),
                   key=lambda i: (-(system[i][1] - system[i][0]),
                                  system[i][0], i))
    print(f"system_longest_frames: top {min(LONGEST_FRAMES, len(system))} by "
          "interval_ms (ties: earlier start_us)")
    for rank, idx in enumerate(order[:LONGEST_FRAMES], 1):
        start, end, _ = system[idx]
        if waits_ok and waits_rows[idx][cpu_at] is not None:
            cpu = f"{waits_rows[idx][cpu_at]:.3f}"
        else:
            cpu = "n/a"
        if jit_ok:
            compile_ms = f"{jit_rows[idx][3] / 1e6:.3f}"
            blocks = str(jit_rows[idx][2])
        else:
            compile_ms = blocks = "n/a"
        print(f"system_longest_frame_{rank}: t_ms={start / 1000:.3f} "
              f"interval_ms={(end - start) / 1000:.3f} cpu_ms={cpu} "
              f"compile_ms={compile_ms} blocks={blocks}")


def main(argv=None):
    parser = argparse.ArgumentParser(
        description="Summarize Azahar perf captures, GSP intervals, system waits, "
                    "and merged timeline diagnostics.")
    parser.add_argument("csv_paths", nargs="+", metavar="CSV",
                        help="capture CSV, single-column game_interval_ms CSV, "
                             "system wait breakdown CSV (_waits.csv), or merged "
                             "timeline CSV (_timeline.csv)")
    parser.add_argument("--target-fps", type=int, choices=(30, 60), default=60,
                        help="GSP frame budget reference, 30 or 60 "
                             "(default: 60; ignored for waits and timeline)")
    args = parser.parse_args(argv)
    for path in args.csv_paths:
        header, body = read_table(path)
        if header == list(TIMELINE_COLS):
            analyze_timeline(path, parse_timeline(path, body))
        elif header == [GSP_COL]:
            analyze_gsp(path, body, args.target_fps)
        elif header == list(WAITS_COLS):
            analyze_waits(path, body)
        elif FPS_COL in header and POWER_COL in header:
            analyze_capture(path, header, body)
        else:
            die(f"{path}: unrecognized header; expected capture columns FPS and "
                f"{POWER_COL!r}, a single {GSP_COL!r} column, waits columns "
                f"{','.join(WAITS_COLS)}, or timeline columns "
                f"{','.join(TIMELINE_COLS)} (headerless legacy CSV is not supported)")


if __name__ == "__main__":
    main()
