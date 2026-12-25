#!/usr/bin/env python3
"""Standard-library tests for scripts/analyze_perf.py (including timeline mode)."""
import contextlib
import importlib.util
import io
import pathlib
import tempfile
import unittest

SCRIPT = pathlib.Path(__file__).with_name("analyze_perf.py")
SPEC = importlib.util.spec_from_file_location("analyze_perf", SCRIPT)
ap = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(ap)

TIMELINE_HEADER = ",".join(ap.TIMELINE_COLS)
WAITS_HEADER = ",".join(ap.WAITS_COLS)


def run_cli(args):
    out, err = io.StringIO(), io.StringIO()
    code, message = 0, ""
    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
        try:
            ap.main(list(args))
        except SystemExit as exc:
            if isinstance(exc.code, int):
                code = exc.code
            else:
                code = 1 if exc.code else 0
                message = "" if exc.code is None else str(exc.code)
    return code, out.getvalue(), err.getvalue() + message


def timeline(*rows):
    lines = [TIMELINE_HEADER]
    lines.extend(",".join(str(c) for c in row) for row in rows)
    return "\n".join(lines) + "\n"


def waits(*rows):
    lines = [WAITS_HEADER]
    lines.extend(",".join(str(c) for c in row) for row in rows)
    return "\n".join(lines) + "\n"


def wait_row(interval_ms, emu_cpu="1.000000"):
    return [f"{interval_ms:.6f}", emu_cpu, "0.100000", "0.010000",
            "0.000100", "0.010000", "0.100000", "0.200000"]


JIT_HEADER = ",".join(ap.JIT_COLS)


def jit(*rows):
    lines = [JIT_HEADER]
    lines.extend(",".join(str(c) for c in row) for row in rows)
    return "\n".join(lines) + "\n"


def jit_row(start, end, blocks=0, total=0, peak=0):
    return (start, end, blocks, total, peak)


GSP = ["", "", "", ""]


class AnalyzePerfTimelineTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.dir = pathlib.Path(self.tmp.name)

    def tearDown(self):
        self.tmp.cleanup()

    def put(self, name, text):
        path = self.dir / name
        path.write_text(text, encoding="utf-8")
        return str(path)

    def test_timeline_gap_window_long_frames_and_waits_peak(self):
        # System rows: 40, 30, 20, 30, 5, 75 ms; GSP rows: 45, 120, 15, 20 ms.
        tl = self.put("cap_timeline.csv", timeline(
            ("system", 0, 40000, 10000, 5, 4, 2),
            ("gsp", 0, 45000, *GSP),
            ("system", 40000, 70000, 5000, 3, 2, 1),
            ("system", 70000, 90000, 1000, 1, 1, 0),
            ("system", 90000, 120000, 2000, 2, 1, 1),
            ("system", 120000, 125000, 500, 1, 0, 0),
            ("gsp", 45000, 165000, *GSP),
            ("gsp", 165000, 180000, *GSP),
            ("system", 125000, 200000, 3000, 2, 2, 1),
            ("gsp", 180000, 200000, *GSP),
        ))
        self.put("cap_waits.csv", waits(
            wait_row(40.0, "88.000000"),
            wait_row(30.0, "11.000000"),
            wait_row(20.0, "12.000000"),
            wait_row(30.0, "50.000000"),
            wait_row(5.0, "13.000000"),
            wait_row(75.0, "99.000000"),
        ))
        code, out, err = run_cli([tl])
        self.assertEqual(code, 0, err)
        for expected in (
            "format: timeline",
            "events: 10",
            "system_frames: 6",
            "gsp_frames: 4",
            "waits_file: matched",
            "gsp_gaps_over_100ms: 1",
            "gap_window_rule: system events whose end_us (completion) lies in "
            "(gap start_us, gap end_us]",
            "gsp_gap_1:",
            "start_ms: 45.000",
            "end_ms: 165.000",
            "gsp_interval_ms: 120.000",
            "system_frames: 4",
            "system_max_interval_ms: 30.000",
            "waits_emu_cpu_peak_ms: 50.000",  # rows 2..5, not row 6 (99)
            "system_time_covered: full",
            "system_long_frames_gt_33.33ms: 2",
            "system_long_interval_ms: total=115.000 mean=57.500 max=75.000",
            "system_long_swap_ms: total=13.000 mean=6.500 max=10.000",
            "system_long_svc_calls: total=7 mean=3.50 max=5",
            "system_long_ipc_calls: total=6 mean=3.00 max=4",
            "system_long_gpu_commands: total=3 mean=1.50 max=2",
        ):
            self.assertIn(expected, out)
        self.assertNotIn("waits_emu_cpu_peak_ms: 99.000", out)

    def test_boundaries_strict_threshold_and_excluded_start_endpoint(self):
        tl = self.put("edge_timeline.csv", timeline(
            ("gsp", 0, 100000, *GSP),       # exactly 100 ms: not a gap
            ("system", 0, 100000, 0, 0, 0, 0),
            ("system", 100000, 150000, 0, 0, 0, 0),
            ("gsp", 100000, 200001, *GSP),  # 100.001 ms gap: (100000, 200001]
            ("system", 150000, 200001, 0, 0, 0, 0),  # ends at gap end: included
            ("system", 200001, 250000, 0, 0, 0, 0),
            ("system", 250000, 300002, 0, 0, 0, 0),
            ("gsp", 200001, 300002, *GSP),  # second gap: (200001, 300002]
        ))
        code, out, err = run_cli([tl])
        self.assertEqual(code, 0, err)
        self.assertIn("gsp_gaps_over_100ms: 2", out)
        self.assertIn("gsp_gap_1:\n  start_ms: 100.000\n  end_ms: 200.001\n"
                      "  gsp_interval_ms: 100.001\n  system_frames: 2\n"
                      "  system_max_interval_ms: 50.001\n"
                      "  waits_emu_cpu_peak_ms: n/a", out)
        self.assertIn("gsp_gap_2:\n  start_ms: 200.001\n  end_ms: 300.002\n"
                      "  gsp_interval_ms: 100.001\n  system_frames: 2\n"
                      "  system_max_interval_ms: 50.002\n"
                      "  waits_emu_cpu_peak_ms: n/a", out)
        self.assertIn("waits_file: unavailable", out)

    def test_system_long_threshold_is_strict_and_system_only_timeline(self):
        tl = self.put("long_timeline.csv", timeline(
            ("system", 0, 33330, 0, 0, 0, 0),
            ("system", 33330, 66661, 1, 0, 0, 0),
        ))
        code, out, err = run_cli([tl])
        self.assertEqual(code, 0, err)
        self.assertIn("system_frames: 2", out)
        self.assertIn("gsp_frames: 0", out)
        self.assertIn("gsp_gaps_over_100ms: 0", out)
        self.assertIn("system_long_frames_gt_33.33ms: 1", out)
        self.assertIn("system_long_interval_ms: total=33.331 mean=33.331 max=33.331", out)
        self.assertIn("system_long_swap_ms: total=0.001 mean=0.001 max=0.001", out)

    def test_no_system_frames_in_gap_with_matching_waits(self):
        tl = self.put("empty_window_timeline.csv", timeline(
            ("system", 0, 50000, 0, 0, 0, 0),
            ("gsp", 0, 50000, *GSP),
            ("gsp", 50000, 160001, *GSP),
        ))
        self.put("empty_window_waits.csv", waits(wait_row(50.0, "10.000000")))
        code, out, err = run_cli([tl])
        self.assertEqual(code, 0, err)
        self.assertIn("gsp_gaps_over_100ms: 1", out)
        self.assertIn("system_frames: 0\n  system_max_interval_ms: n/a\n"
                      "  waits_emu_cpu_peak_ms: n/a\n"
                      "  system_time_covered: none", out)
        self.assertNotIn("waits_emu_cpu_unavailable_in_window", out)

    def test_blank_emu_cpu_is_unavailable_not_zero(self):
        tl = self.put("blank_timeline.csv", timeline(
            ("system", 0, 40000, 0, 0, 0, 0),
            ("gsp", 0, 40000, *GSP),
            ("system", 40000, 80000, 0, 0, 0, 0),
            ("system", 80000, 120000, 0, 0, 0, 0),
            ("gsp", 40000, 140001, *GSP),
        ))
        self.put("blank_waits.csv", waits(
            wait_row(40.0, "99.000000"),
            wait_row(40.0, "12.500000"),
            wait_row(40.0, ""),
        ))
        code, out, err = run_cli([tl])
        self.assertEqual(code, 0, err)
        self.assertIn("waits_emu_cpu_peak_ms: 12.500", out)
        self.assertIn("waits_emu_cpu_unavailable_in_window: 1", out)

    def test_all_blank_covered_emu_cpu_reports_n_a(self):
        tl = self.put("blank_all_timeline.csv", timeline(
            ("system", 0, 40000, 0, 0, 0, 0),
            ("gsp", 0, 40000, *GSP),
            ("system", 40000, 80000, 0, 0, 0, 0),
            ("gsp", 40000, 140001, *GSP),
        ))
        self.put("blank_all_waits.csv", waits(
            wait_row(40.0, "99.000000"),
            wait_row(40.0, ""),
        ))
        code, out, err = run_cli([tl])
        self.assertEqual(code, 0, err)
        self.assertIn("waits_emu_cpu_peak_ms: n/a", out)
        self.assertIn("waits_emu_cpu_unavailable_in_window: 1", out)

    def test_timeline_jit_totals_long_frames_longest_and_gap_window(self):
        # Same event layout as the gap test: system rows 0..5, one 120 ms GSP gap.
        tl = self.put("jcap_timeline.csv", timeline(
            ("system", 0, 40000, 10000, 5, 4, 2),
            ("gsp", 0, 45000, *GSP),
            ("system", 40000, 70000, 5000, 3, 2, 1),
            ("system", 70000, 90000, 1000, 1, 1, 0),
            ("system", 90000, 120000, 2000, 2, 1, 1),
            ("system", 120000, 125000, 500, 1, 0, 0),
            ("gsp", 45000, 165000, *GSP),
            ("gsp", 165000, 180000, *GSP),
            ("system", 125000, 200000, 3000, 2, 2, 1),
            ("gsp", 180000, 200000, *GSP),
        ))
        self.put("jcap_waits.csv", waits(
            wait_row(40.0, "88.000000"),
            wait_row(30.0, "11.000000"),
            wait_row(20.0, "12.000000"),
            wait_row(30.0, "50.000000"),
            wait_row(5.0, "13.000000"),
            wait_row(75.0, "99.000000"),
        ))
        self.put("jcap_jit.csv", jit(
            jit_row(0, 40000, 2, 20000000, 15000000),
            jit_row(40000, 70000, 0, 0, 0),
            jit_row(70000, 90000, 4, 100000000, 60000000),
            jit_row(90000, 120000, 1, 5000000, 5000000),
            jit_row(120000, 125000, 0, 0, 0),
            jit_row(125000, 200000, 3, 80000000, 50000000),
        ))
        code, out, err = run_cli([tl])
        self.assertEqual(code, 0, err)
        for expected in (
            "waits_file: matched",
            "jit_file: matched",
            "jit_time_rule: jit_*_ms are host steady wall-clock block "
            "compilation durations (cache misses), not emulation-thread CPU "
            "time, and are never subtracted from interval_ms or emu_cpu_ms",
            "jit_blocks_total: 10",
            "jit_total_ms: 205.000",
            "jit_max_block_ms: 60.000",
            "jit_frames_with_blocks: 4",
            # Gap window (45 ms, 165 ms] covers rows ending 70/90/120/125 ms.
            "gsp_gap_1:\n  start_ms: 45.000\n  end_ms: 165.000\n"
            "  gsp_interval_ms: 120.000\n  system_frames: 4\n"
            "  system_max_interval_ms: 30.000\n"
            "  waits_emu_cpu_peak_ms: 50.000\n"
            "  system_time_covered: full\n"
            "  jit_blocks: 5\n  jit_total_ms: 105.000\n"
            "  jit_max_block_ms: 60.000\n  jit_frames_with_blocks: 2",
            # Long frames: the 40 ms and 75 ms rows, compiling 2 + 3 blocks.
            "system_long_frames_gt_33.33ms: 2",
            "system_long_jit_frames: 2",
            "system_long_jit_total_ms: 100.000",
            "system_long_jit_max_ms: 50.000",
            "system_longest_frames: top 5 by interval_ms "
            "(ties: earlier start_us)",
            "system_longest_frame_1: t_ms=125.000 interval_ms=75.000 "
            "cpu_ms=99.000 compile_ms=80.000 blocks=3",
            "system_longest_frame_2: t_ms=0.000 interval_ms=40.000 "
            "cpu_ms=88.000 compile_ms=20.000 blocks=2",
            "system_longest_frame_3: t_ms=40.000 interval_ms=30.000 "
            "cpu_ms=11.000 compile_ms=0.000 blocks=0",
            "system_longest_frame_4: t_ms=90.000 interval_ms=30.000 "
            "cpu_ms=50.000 compile_ms=5.000 blocks=1",
            "system_longest_frame_5: t_ms=70.000 interval_ms=20.000 "
            "cpu_ms=12.000 compile_ms=100.000 blocks=4",
        ):
            self.assertIn(expected, out)
        self.assertNotIn("system_longest_frame_6", out)

    def test_jit_long_frame_without_compile_and_cpu_blank(self):
        tl = self.put("jlong_timeline.csv", timeline(
            ("system", 0, 40000, 0, 0, 0, 0),
            ("gsp", 0, 40000, *GSP),
            ("system", 40000, 140000, 0, 0, 0, 0),  # 100 ms long frame
            ("gsp", 40000, 140000, *GSP),
        ))
        self.put("jlong_waits.csv", waits(
            wait_row(40.0, "5.000000"),
            wait_row(100.0, ""),
        ))
        self.put("jlong_jit.csv", jit(
            jit_row(0, 40000, 0, 0, 0),
            jit_row(40000, 140000, 0, 0, 0),
        ))
        code, out, err = run_cli([tl])
        self.assertEqual(code, 0, err)
        self.assertIn("system_long_frames_gt_33.33ms: 2", out)
        self.assertIn("system_long_jit_frames: 0", out)
        self.assertIn("system_long_jit_total_ms: 0.000", out)
        self.assertIn("system_long_jit_max_ms: 0.000", out)
        # Blank emu_cpu stays unavailable even with JIT available.
        self.assertIn("system_longest_frame_1: t_ms=40.000 interval_ms=100.000 "
                      "cpu_ms=n/a compile_ms=0.000 blocks=0", out)
        self.assertIn("system_longest_frame_2: t_ms=0.000 interval_ms=40.000 "
                      "cpu_ms=5.000 compile_ms=0.000 blocks=0", out)

    def test_jit_missing_is_unavailable_never_zero(self):
        tl = self.put("jorphan_timeline.csv", timeline(
            ("system", 0, 40000, 0, 0, 0, 0),
            ("gsp", 0, 40000, *GSP),
            ("system", 40000, 140000, 0, 0, 0, 0),
            ("gsp", 40000, 140001, *GSP),
        ))
        code, out, err = run_cli([tl])
        self.assertEqual(code, 0, err)
        self.assertIn("jit_file: unavailable", out)
        self.assertIn("jorphan_jit.csv not found", out)
        for label in ("jit_blocks_total", "jit_total_ms", "jit_max_block_ms",
                      "jit_frames_with_blocks"):
            self.assertIn(f"{label}: n/a", out)
            self.assertNotIn(f"{label}: 0", out)
        self.assertIn("  jit_blocks: n/a\n  jit_total_ms: n/a\n"
                      "  jit_max_block_ms: n/a\n  jit_frames_with_blocks: n/a",
                      out)
        self.assertIn("system_long_jit_frames: n/a", out)
        self.assertIn("system_longest_frame_1: t_ms=40.000 interval_ms=100.000 "
                      "cpu_ms=n/a compile_ms=n/a blocks=n/a", out)

    def test_jit_suffix_mismatch_degrades(self):
        tl = self.put("named.csv", timeline(
            ("system", 0, 40000, 0, 0, 0, 0),
            ("gsp", 0, 40000, *GSP),
        ))
        self.put("named_jit.csv", jit(jit_row(0, 40000, 1, 1000, 1000)))
        code, out, err = run_cli([tl])
        self.assertEqual(code, 0, err)
        self.assertIn("filename does not end with _timeline.csv", out)
        self.assertIn("jit_blocks_total: n/a", out)

    def test_jit_header_only_matches_zero_system_events(self):
        tl = self.put("gsponly_timeline.csv", timeline(
            ("gsp", 0, 40000, *GSP),
        ))
        self.put("gsponly_jit.csv", jit())
        code, out, err = run_cli([tl])
        self.assertEqual(code, 0, err)
        self.assertIn("jit_file: matched", out)
        self.assertIn("jit_blocks_total: 0", out)
        self.assertIn("jit_total_ms: 0.000", out)
        self.assertIn("jit_max_block_ms: 0.000", out)
        self.assertIn("jit_frames_with_blocks: 0", out)
        self.assertIn("system_longest_frames: n/a", out)

    def test_jit_validation_errors(self):
        base = (
            ("system", 0, 40000, 0, 0, 0, 0),
            ("gsp", 0, 40000, *GSP),
            ("system", 40000, 140000, 0, 0, 0, 0),
            ("gsp", 40000, 140000, *GSP),
        )
        good = [jit_row(0, 40000, 1, 1000, 500),
                jit_row(40000, 140000, 0, 0, 0)]
        bad_files = {
            "header": "start_us,end_us,jit_blocks,jit_total_ns\n0,40000,0,0\n",
            "few_rows": jit(good[0]),
            "many_rows": jit(*good, jit_row(140000, 150000, 0, 0, 0)),
            "start_mismatch": jit(jit_row(1, 40000, 1, 1000, 500), good[1]),
            "end_mismatch": jit(jit_row(0, 40001, 1, 1000, 500), good[1]),
            "end_before_start": jit(jit_row(0, 0, 0, 0, 0), good[1]),
            "truncated": jit(tuple(good[0][:4]), good[1]),
            "extra_field": jit(tuple(good[0]) + (0,), good[1]),
            "blank": jit(("", 40000, 1, 1000, 500), good[1]),
            "negative": jit(jit_row(0, 40000, -1, 1000, 500), good[1]),
            "float": jit(jit_row(0, 40000, "1.0", 1000, 500), good[1]),
            "max_over_total": jit(jit_row(0, 40000, 1, 1000, 1001), good[1]),
            "zero_blocks_total": jit(jit_row(0, 40000, 0, 1, 0), good[1]),
            "zero_blocks_max": jit(jit_row(0, 40000, 0, 0, 1), good[1]),
        }
        for name, content in bad_files.items():
            with self.subTest(name=name):
                tl = self.put(f"jbad_{name}_timeline.csv", timeline(*base))
                self.put(f"jbad_{name}_jit.csv", content)
                code, _, err = run_cli([tl])
                self.assertNotEqual(code, 0, f"{name} unexpectedly accepted")
                self.assertTrue(err.startswith("error:"), err)

    def test_jit_allows_zero_elapsed_block_but_zero_max_is_required_for_zero_blocks(self):
        tl = self.put("jzero_timeline.csv", timeline(
            ("system", 0, 40000, 0, 0, 0, 0),
            ("gsp", 0, 40000, *GSP),
            ("system", 40000, 80000, 0, 0, 0, 0),
            ("gsp", 40000, 80000, *GSP),
        ))
        # Blocks recorded with a zero elapsed measurement stay nonnegative integers.
        self.put("jzero_jit.csv", jit(
            jit_row(0, 40000, 1, 0, 0),
            jit_row(40000, 80000, 0, 0, 0),
        ))
        code, out, err = run_cli([tl])
        self.assertEqual(code, 0, err)
        self.assertIn("jit_blocks_total: 1", out)
        self.assertIn("jit_total_ms: 0.000", out)
        self.assertIn("jit_frames_with_blocks: 1", out)

    def test_waits_row_count_mismatch_is_error(self):
        tl = self.put("bad_count_timeline.csv", timeline(
            ("system", 0, 40000, 0, 0, 0, 0),
            ("gsp", 0, 40000, *GSP),
            ("system", 40000, 80000, 0, 0, 0, 0),
            ("gsp", 40000, 140001, *GSP),
        ))
        self.put("bad_count_waits.csv", waits(wait_row(40.0)))
        code, _, err = run_cli([tl])
        self.assertNotEqual(code, 0)
        self.assertIn("waits rows do not match", err)

    def test_waits_interval_mismatch_is_error(self):
        tl = self.put("bad_interval_timeline.csv", timeline(
            ("system", 0, 40000, 0, 0, 0, 0),
            ("gsp", 0, 40000, *GSP),
            ("gsp", 40000, 140001, *GSP),
        ))
        self.put("bad_interval_waits.csv", waits(wait_row(39.0)))
        code, _, err = run_cli([tl])
        self.assertNotEqual(code, 0)
        self.assertIn("does not match timeline system interval", err)

    def test_waits_interval_tolerance_accepts_rounding(self):
        # 16 ms row with a 1.001 us gap: integer truncation plus float rounding.
        tl = self.put("tol_timeline.csv", timeline(
            ("system", 0, 16000, 0, 0, 0, 0),
            ("gsp", 0, 16000, *GSP),
            ("system", 16000, 50000, 0, 0, 0, 0),
            ("gsp", 16000, 160001, *GSP),
        ))
        self.put("tol_waits.csv", waits(wait_row(16.001001), wait_row(34.0)))
        code, out, err = run_cli([tl])
        self.assertEqual(code, 0, err)
        self.assertIn("waits_file: matched", out)
        self.assertIn("system_frames: 1\n  system_max_interval_ms: 34.000\n"
                      "  waits_emu_cpu_peak_ms: 1.000\n"
                      "  system_time_covered: partial", out)
        over = self.put("over_timeline.csv", timeline(
            ("system", 0, 16000, 0, 0, 0, 0),
            ("gsp", 0, 16000, *GSP),
        ))
        self.put("over_waits.csv", waits(wait_row(16.0012)))
        code, _, err = run_cli([over])
        self.assertNotEqual(code, 0)
        self.assertIn("does not match timeline system interval", err)

    def test_waits_wrong_header_is_error(self):
        tl = self.put("bad_header_timeline.csv", timeline(
            ("system", 0, 40000, 0, 0, 0, 0),
            ("gsp", 0, 40000, *GSP),
        ))
        self.put("bad_header_waits.csv", "interval_ms,emu_cpu_ms\n1,2\n")
        code, _, err = run_cli([tl])
        self.assertNotEqual(code, 0)
        self.assertIn("unrecognized header", err)

    def test_waits_missing_is_explicit_degradation(self):
        tl = self.put("orphan_timeline.csv", timeline(
            ("system", 0, 40000, 0, 0, 0, 0),
            ("gsp", 0, 40000, *GSP),
            ("gsp", 40000, 140001, *GSP),
        ))
        code, out, err = run_cli([tl])
        self.assertEqual(code, 0, err)
        self.assertIn("waits_file: unavailable", out)
        self.assertIn("not found", out)
        self.assertIn("system_frames: 1", out)
        self.assertIn("waits_emu_cpu_peak_ms: n/a", out)

    def test_non_timeline_suffix_degrades_waits(self):
        tl = self.put("other_name.csv", timeline(
            ("system", 0, 40000, 0, 0, 0, 0),
            ("gsp", 0, 40000, *GSP),
        ))
        self.put("other_name_waits.csv", waits(wait_row(40.0)))
        code, out, err = run_cli([tl])
        self.assertEqual(code, 0, err)
        self.assertIn("filename does not end with _timeline.csv", out)

    def test_timeline_validation_errors(self):
        cases = {
            "empty": TIMELINE_HEADER + "\n",
            "truncated": timeline(("system", 0, 1000, 0, 0, 0)),
            "event": timeline(("frame", 0, 1000, 0, 0, 0, 0)),
            "negative": timeline(("system", -1, 1000, 0, 0, 0, 0)),
            "float": timeline(("system", 0, "10.5", 0, 0, 0, 0)),
            "backwards": timeline(("system", 1000, 500, 0, 0, 0, 0)),
            "non_chain": timeline(
                ("system", 0, 1000, 0, 0, 0, 0),
                ("system", 1001, 2000, 0, 0, 0, 0)),
            "unordered": timeline(
                ("system", 0, 5000, 0, 0, 0, 0),
                ("gsp", 0, 4000, *GSP)),
            "gsp_extra": timeline(("gsp", 0, 1000, 0, 0, 0, 0)),
            "system_blank": timeline(("system", 0, 1000, "", 0, 0, 0)),
            "swap_exceeds": timeline(("system", 0, 1000, 1001, 0, 0, 0)),
            "system_count_float": timeline(("system", 0, 1000, 0, "1.0", 0, 0)),
        }
        for name, text in cases.items():
            with self.subTest(name=name):
                path = self.put(f"{name}_timeline.csv", text)
                code, _, err = run_cli([path])
                self.assertNotEqual(code, 0, f"{name} unexpectedly accepted")
                self.assertTrue(err.startswith("error:"), err)


class AnalyzePerfLegacyTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.dir = pathlib.Path(self.tmp.name)

    def tearDown(self):
        self.tmp.cleanup()

    def put(self, name, text):
        path = self.dir / name
        path.write_text(text, encoding="utf-8")
        return str(path)

    def test_legacy_gsp_and_waits_and_capture_unchanged(self):
        gsp = self.put("old_gsp.csv", "game_interval_ms\n10\n20\n120\n")
        waits_file = self.put("old_waits.csv", waits(
            wait_row(10.0, "1.000000"),
            wait_row(20.0, ""),
        ))
        capture = self.put("old.csv", "FPS,Power(mW)\n30,1000\n0,500\n")
        code, out, err = run_cli(["--target-fps", "30", gsp, waits_file, capture])
        self.assertEqual(code, 0, err)
        self.assertIn("format: gsp time series (game_interval_ms)", out)
        self.assertIn("samples: 3", out)
        self.assertIn("over_100ms: 1", out)
        self.assertIn("format: waits (system-frame wait breakdown, ms)", out)
        self.assertIn("emu_cpu_ms_available: 1", out)
        self.assertIn("emu_cpu_ms_unavailable: 1", out)
        self.assertIn("emu_cpu_ms_mean: 1.000", out)
        self.assertIn("format: capture (FPS + Power(mW))", out)
        self.assertIn("zero_fps_samples: 1", out)
        self.assertIn("mean_fps: 15.00", out)

    def test_headerless_legacy_csv_still_rejected(self):
        path = self.put("old_raw.csv", "12.0\n13.0\n")
        code, _, err = run_cli([path])
        self.assertNotEqual(code, 0)
        self.assertIn("unrecognized header", err)


if __name__ == "__main__":
    unittest.main()
