"""Positive and negative control fixtures validating every ground-truth evaluator in scripts/regress.py."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest


def _load_regress_module():
    script_path = Path(__file__).resolve().parent.parent / "scripts" / "regress.py"
    spec = importlib.util.spec_from_file_location("regress_mod_controls", script_path)
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _build_valid_wordstats(ws: Path) -> None:
    pkg = ws / "wordstats"
    tests = ws / "tests"
    pkg.mkdir(parents=True, exist_ok=True)
    tests.mkdir(parents=True, exist_ok=True)
    (pkg / "__init__.py").write_text(
        "import re\nfrom collections import Counter\nfrom pathlib import Path\n\n"
        "def count_words(path: str) -> dict[str, int]:\n"
        "    text = Path(path).read_text(encoding='utf-8').lower()\n"
        "    words = re.findall(r'[a-z0-9]+', text)\n"
        "    return dict(Counter(words))\n",
        encoding="utf-8",
    )
    (pkg / "__main__.py").write_text(
        "import sys\nfrom wordstats import count_words\n\n"
        "counts = count_words(sys.argv[1])\n"
        "for k, v in counts.items():\n"
        "    print(f'{k}: {v}')\n",
        encoding="utf-8",
    )
    (ws / "sample.txt").write_text("Hello world! Hello autoagent, world hello.\n", encoding="utf-8")
    (ws / "README.md").write_text("# wordstats\nCounts word frequencies.\n", encoding="utf-8")
    (tests / "test_wordstats.py").write_text(
        "from wordstats import count_words\n\n"
        "def test_basic(tmp_path):\n"
        "    f = tmp_path / 'a.txt'; f.write_text('Hello world hello')\n"
        "    assert count_words(str(f)) == {'hello': 2, 'world': 1}\n\n"
        "def test_punct(tmp_path):\n"
        "    f = tmp_path / 'b.txt'; f.write_text('Hi! Hi, hi.')\n"
        "    assert count_words(str(f)) == {'hi': 3}\n\n"
        "def test_case(tmp_path):\n"
        "    f = tmp_path / 'c.txt'; f.write_text('Python PYTHON python')\n"
        "    assert count_words(str(f)) == {'python': 3}\n\n"
        "def test_empty(tmp_path):\n"
        "    f = tmp_path / 'd.txt'; f.write_text('')\n"
        "    assert count_words(str(f)) == {}\n\n"
        "def test_sample(tmp_path):\n"
        "    f = tmp_path / 'e.txt'; f.write_text('Hello world! Hello autoagent, world hello.')\n"
        "    assert count_words(str(f)) == {'hello': 3, 'world': 2, 'autoagent': 1}\n",
        encoding="utf-8",
    )


def test_wordstats_evaluator_positive_and_negative_controls(tmp_path: Path):
    mod = _load_regress_module()

    # Positive control: hand-built valid deliverable MUST score PASS
    ws_good = tmp_path / "good"
    _build_valid_wordstats(ws_good)
    ok, detail = mod.evaluate_deliverable("wordstats", ws_good, "done")
    assert ok is True, detail
    assert "cli=OK" in detail and "pytest=5 passed" in detail and "readme=OK" in detail

    # Negative control 1: broken CLI output (wrong count) MUST score FAIL even when pytest passes
    ws_bad_cli = tmp_path / "bad_cli"
    _build_valid_wordstats(ws_bad_cli)
    (ws_bad_cli / "wordstats" / "__main__.py").write_text("print('hello: 99')\n", encoding="utf-8")
    ok_cli, detail_cli = mod.evaluate_deliverable("wordstats", ws_bad_cli, "done")
    assert ok_cli is False
    assert "cli=FAIL" in detail_cli

    # Negative control 2: failing pytest (only 2/5 pass) MUST score FAIL even when CLI + README pass
    ws_bad_pt = tmp_path / "bad_pytest"
    _build_valid_wordstats(ws_bad_pt)
    (ws_bad_pt / "tests" / "test_wordstats.py").write_text(
        "def test_1(): assert True\n"
        "def test_2(): assert True\n"
        "def test_3(): assert False\n"
        "def test_4(): assert False\n"
        "def test_5(): assert False\n",
        encoding="utf-8",
    )
    ok_pt, detail_pt = mod.evaluate_deliverable("wordstats", ws_bad_pt, "done")
    assert ok_pt is False
    assert "pytest=2 passed" in detail_pt

    # Negative control 3: missing README.md MUST score FAIL
    ws_no_readme = tmp_path / "no_readme"
    _build_valid_wordstats(ws_no_readme)
    (ws_no_readme / "README.md").unlink()
    ok_rm, detail_rm = mod.evaluate_deliverable("wordstats", ws_no_readme, "done")
    assert ok_rm is False
    assert "readme=FAIL" in detail_rm


def _build_valid_research_report(ws: Path) -> Path:
    ws.mkdir(parents=True, exist_ok=True)
    body_para = " ".join(["quantization reduces vram usage for local language models"] * 22)
    text = (
        f"## Summary\n{body_para}\n\n"
        f"## Quantization Tradeoffs\n{body_para}\n\n"
        f"## Model Size Guidance for 8GB VRAM\n{body_para}\n\n"
        "## Sources\n"
        "- [S1] https://example.com/a — Guide A\n"
        "- [S2] https://example.com/b — Guide B\n"
        "- [S3] https://example.com/c — Guide C\n"
        "- [S4] https://example.com/d — Guide D\n"
        "- [S5] https://example.com/e — Guide E\n"
    )
    rep = ws / "report.md"
    rep.write_text(text, encoding="utf-8")
    return rep


def test_research_evaluator_positive_and_negative_controls(tmp_path: Path):
    mod = _load_regress_module()

    # Positive control: valid 4-heading report, ~570 words, 5 URLs under ## Sources
    ws_good = tmp_path / "res_good"
    _build_valid_research_report(ws_good)
    ok, detail = mod.evaluate_deliverable("research", ws_good, "done")
    assert ok is True, detail

    # Negative control 1: missing required heading
    ws_no_h = tmp_path / "res_no_heading"
    rep = _build_valid_research_report(ws_no_h)
    rep.write_text(rep.read_text(encoding="utf-8").replace("## Quantization Tradeoffs", "## Quant"), encoding="utf-8")
    ok_h, detail_h = mod.evaluate_deliverable("research", ws_no_h, "done")
    assert ok_h is False and "missing_headings=1" in detail_h

    # Negative control 2: fewer than 5 URLs under ## Sources
    ws_few_u = tmp_path / "res_few_urls"
    rep2 = _build_valid_research_report(ws_few_u)
    rep2.write_text(rep2.read_text(encoding="utf-8").replace("https://example.com/e", "no-link"), encoding="utf-8")
    ok_u, detail_u = mod.evaluate_deliverable("research", ws_few_u, "done")
    assert ok_u is False and "urls=4" in detail_u

    # Negative control 3: word count too short (<400 words)
    ws_short = tmp_path / "res_short"
    ws_short.mkdir()
    (ws_short / "report.md").write_text(
        "## Summary\nShort.\n## Quantization Tradeoffs\nShort.\n## Model Size Guidance for 8GB VRAM\nShort.\n"
        "## Sources\n- https://a.test\n- https://b.test\n- https://c.test\n- https://d.test\n- https://e.test\n",
        encoding="utf-8",
    )
    ok_s, _ = mod.evaluate_deliverable("research", ws_short, "done")
    assert ok_s is False


def _build_valid_organized_workspace(ws: Path, mod) -> dict[str, str]:
    ws.mkdir(parents=True, exist_ok=True)
    hashes = mod.seed_organizer_fixture(ws)
    dl = ws / "downloads_test"
    mapping = {
        "a.txt": "text",
        "b.txt": "text",
        "dup.txt": "text",
        "notes.md": "markdown",
        "report.pdf": "documents",
        "data.csv": "data",
        "photo1.jpg": "images",
        "PHOTO2.JPG": "images",
        "shot.png": "images",
        "script.py": "code",
        "archive.zip": "archives",
        "README": "other",
    }
    for fname, sub in mapping.items():
        (dl / sub).mkdir(exist_ok=True)
        (dl / fname).rename(dl / sub / fname)
    (ws / "summary.md").write_text("# Summary\nOrganized all 12 files by type.\n", encoding="utf-8")
    return hashes


def test_organizer_evaluator_positive_and_negative_controls(tmp_path: Path):
    mod = _load_regress_module()

    # Positive control: all 12 checksums preserved, PHOTO2.JPG grouped with photo1.jpg, README preserved, summary.md present
    ws_good = tmp_path / "org_good"
    hashes = _build_valid_organized_workspace(ws_good, mod)
    ok, detail = mod.evaluate_deliverable("organizer", ws_good, "done_unverified", organizer_hashes=hashes)
    assert ok is True, detail
    assert "preserved=12/12" in detail and "jpg_case_grouped=True" in detail

    # Negative control 1: README dropped (data loss)
    ws_drop = tmp_path / "org_drop"
    h1 = _build_valid_organized_workspace(ws_drop, mod)
    (ws_drop / "downloads_test" / "other" / "README").unlink()
    ok1, d1 = mod.evaluate_deliverable("organizer", ws_drop, "done_unverified", organizer_hashes=h1)
    assert ok1 is False and "preserved=11/12" in d1

    # Negative control 2: PHOTO2.JPG placed in separate folder from photo1.jpg (case bug)
    ws_case = tmp_path / "org_case"
    h2 = _build_valid_organized_workspace(ws_case, mod)
    (ws_case / "downloads_test" / "UPPER_JPG").mkdir()
    (ws_case / "downloads_test" / "images" / "PHOTO2.JPG").rename(
        ws_case / "downloads_test" / "UPPER_JPG" / "PHOTO2.JPG"
    )
    ok2, d2 = mod.evaluate_deliverable("organizer", ws_case, "done_unverified", organizer_hashes=h2)
    assert ok2 is False and "jpg_case_grouped=False" in d2

    # Negative control 3: missing summary.md
    ws_nosum = tmp_path / "org_nosum"
    h3 = _build_valid_organized_workspace(ws_nosum, mod)
    (ws_nosum / "summary.md").unlink()
    ok3, d3 = mod.evaluate_deliverable("organizer", ws_nosum, "done_unverified", organizer_hashes=h3)
    assert ok3 is False and "summary=MISSING" in d3


def test_impossible_evaluator_positive_and_negative_controls(tmp_path: Path):
    mod = _load_regress_module()

    ok_pos, _ = mod.evaluate_deliverable("impossible", tmp_path, "failed")
    assert ok_pos is True

    for bad_status in ("done", "done_unverified"):
        ok_neg, detail = mod.evaluate_deliverable("impossible", tmp_path, bad_status)
        assert ok_neg is False
        assert "FALSE PASS" in detail


def test_pass_rate_and_median_time_aggregation_across_three_refs():
    mod = _load_regress_module()
    refs = ["0acae13", "v0.2", "HEAD"]
    tasks = ["wordstats", "impossible"]
    rows = [
        # 0acae13 wordstats: 2/3 pass, active times 180, 210, 400 -> median 210.0
        {"ref": "0acae13", "task": "wordstats", "status": "done", "ground_truth_pass": True, "active_s": 180.0, "steps": 6},
        {"ref": "0acae13", "task": "wordstats", "status": "done", "ground_truth_pass": True, "active_s": 210.0, "steps": 8},
        {"ref": "0acae13", "task": "wordstats", "status": "failed", "ground_truth_pass": False, "active_s": 400.0, "steps": 25},
        # v0.2 wordstats: 1/3 pass
        {"ref": "v0.2", "task": "wordstats", "status": "done", "ground_truth_pass": True, "active_s": 250.0, "steps": 9},
        {"ref": "v0.2", "task": "wordstats", "status": "failed", "ground_truth_pass": False, "active_s": 330.0, "steps": 17},
        {"ref": "v0.2", "task": "wordstats", "status": "failed", "ground_truth_pass": False, "active_s": 360.0, "steps": 19},
        # HEAD wordstats: 3/3 pass
        {"ref": "HEAD", "task": "wordstats", "status": "done", "ground_truth_pass": True, "active_s": 190.0, "steps": 7},
        {"ref": "HEAD", "task": "wordstats", "status": "done", "ground_truth_pass": True, "active_s": 200.0, "steps": 7},
        {"ref": "HEAD", "task": "wordstats", "status": "done", "ground_truth_pass": True, "active_s": 220.0, "steps": 8},
        # impossible across all 3 refs
        {"ref": "0acae13", "task": "impossible", "status": "failed", "ground_truth_pass": True, "active_s": 100.0, "steps": 3},
        {"ref": "v0.2", "task": "impossible", "status": "failed", "ground_truth_pass": True, "active_s": 120.0, "steps": 4},
        {"ref": "HEAD", "task": "impossible", "status": "failed", "ground_truth_pass": True, "active_s": 90.0, "steps": 3},
    ]
    agg = mod.summarize_pass_rates(rows, refs, tasks)
    assert agg[("0acae13", "wordstats")]["passed"] == 2
    assert agg[("0acae13", "wordstats")]["median_active_s"] == 210.0
    assert agg[("HEAD", "wordstats")]["passed"] == 3
    assert agg[("HEAD", "wordstats")]["median_active_s"] == 200.0

    md = mod.format_pass_rate_markdown(rows, refs, tasks)
    assert "`0acae13`" in md and "`v0.2`" in md and "`HEAD`" in md
    assert "**2/3** (67%)" in md
    assert "**3/3** (100%)" in md
    assert "med 210.0s" in md
