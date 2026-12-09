"""Independent executable verification checking results via sandboxed runnable checks and critic review."""

from __future__ import annotations

from collections import Counter
import difflib
import hashlib
import json
import re
import shutil
from pathlib import Path
from typing import Any

from autoagent.models import ModelRouter
from autoagent.planner import criterion_matches, is_expected_value_grounded, is_structural_file_check
from autoagent.schemas import (
    ClaimEntailmentResult,
    CriterionCheck,
    Plan,
    RunnableCheck,
    RunnableCheckResult,
    VerificationResult,
)
from autoagent.tools import ToolContext, ToolRegistry

_VERIFIER_SYSTEM = """You are the Critic/Verifier for autoagent.
Evaluate strictly against the ORIGINAL USER PROMPT and all listed success criteria using the executed runnable check results and workspace file list.
Rules:
- Judge against the ORIGINAL USER PROMPT first. NEVER set `passed: true` if the plan rewrote/substituted a different goal, pivoted to an unrelated fallback topic, or failed to access a URL or resource explicitly required by the original prompt.
- Base your judgment primarily on EXECUTED RUNNABLE CHECK OUTPUTS.
- File listing alone NEVER overrides a failed runnable check.
- Set `passed: true` ONLY if every check passed AND the original user prompt's requirements are genuinely met.
- If anything failed, is missing, or drifted from the original prompt, set `passed: false`, list failures in `missing_or_failed`, and give a concrete `suggested_fix`.
- Return ONLY JSON matching the VerificationResult schema.
"""


def collect_workspace_file_list(workspace_root: Path, files_changed: list[str]) -> str:
    """Gather a compact workspace file listing (paths + byte sizes only; no file contents)."""
    skip_dirs = {"__pycache__", ".pytest_cache", ".git", ".venv", "venv"}
    lines: list[str] = ["Workspace files:"]
    if workspace_root.exists():
        all_files = sorted(
            p for p in workspace_root.rglob("*") if p.is_file() and not any(part in skip_dirs for part in p.parts)
        )
        for fp in all_files[:50]:
            rel = fp.relative_to(workspace_root).as_posix()
            lines.append(f"- {rel} ({fp.stat().st_size} bytes)")
        if not all_files:
            lines.append("- (no files)")
    else:
        lines.append("- (workspace does not exist)")
    if files_changed:
        lines.append("Files changed: " + ", ".join(files_changed[:20]))
    return "\n".join(lines)


def collect_workspace_snapshot(workspace_root: Path, files_changed: list[str], max_preview_chars: int = 1500) -> str:
    """Gather a factual snapshot of workspace files and previews of changed files for the verifier."""
    lines: list[str] = []
    if workspace_root.exists():
        all_files = sorted(p for p in workspace_root.rglob("*") if p.is_file())
        lines.append("Workspace files:")
        for fp in all_files[:50]:
            rel = fp.relative_to(workspace_root)
            lines.append(f"- {rel} ({fp.stat().st_size} bytes)")
        if not all_files:
            lines.append("- (no files)")

    if files_changed:
        lines.append("\nPreviews of created/modified files:")
        for rel_str in files_changed[:10]:
            fp = (workspace_root / rel_str).resolve()
            if fp.exists() and fp.is_file():
                try:
                    content = fp.read_text(encoding="utf-8", errors="replace")
                    if len(content) > max_preview_chars:
                        content = content[:max_preview_chars] + "\n... [truncated]"
                    lines.append(f"\n--- {rel_str} ---\n{content}")
                except OSError:
                    lines.append(f"\n--- {rel_str} --- (unreadable)")
    return "\n".join(lines)


def _criterion_matches(criterion: str, check_criterion: str, *, check_command: str = "") -> bool:
    return criterion_matches(criterion, check_criterion, check_command=check_command)


_URL_RE = re.compile(r"https?://[^\s<>\"'\)\]\*`]+", re.IGNORECASE)
_URL_TRIM_CHARS = ".,;:!?)]>*_`'\""
_REPORT_MD_PROMPT_RE = re.compile(r"(?i)\b([a-zA-Z0-9_/-]*report\.md)\b")
_QUOTED_HEADING_RE = re.compile(r'["`\'“](##\s+[^"`\'”\n]+)["`\'”]')
_WORD_RANGE_RE = re.compile(r"(?i)between\s+(\d+)\s+and\s+(\d+)\s+words")
_MIN_SOURCES_RE = re.compile(r"(?i)at\s+least\s+(\d+)\s+distinct\s+(?:source|url)")
_MUST_BE_FETCHED_RE = re.compile(r"(?i)(?:actually\s+fetched|did\s+not\s+fetch|fetched\s+with\s+fetch_url)")


def _normalize_url(url: str) -> str:
    """Normalize a URL for provenance matching (strip Markdown/sentence punctuation, fragment, trailing slash)."""
    cleaned = url.strip().lstrip("(<[*_`'\"").rstrip(_URL_TRIM_CHARS)
    cleaned = cleaned.split("#", 1)[0]
    cleaned = cleaned.rstrip("/")
    m = re.match(r"^(https?://[^/]+)(.*)$", cleaned, re.IGNORECASE)
    if m:
        return m.group(1).lower() + m.group(2)
    return cleaned.lower()


def _extract_urls(text: str) -> list[str]:
    """Extract raw http(s) URLs from text with Markdown and sentence punctuation stripped."""
    out: list[str] = []
    for raw in _URL_RE.findall(text):
        cleaned = raw.lstrip("(<[*_`'\"").rstrip(_URL_TRIM_CHARS)
        if cleaned:
            out.append(cleaned)
    return out


def _load_audit_web_provenance(
    audit_log_path: Path | None,
) -> tuple[set[str], set[str], list[tuple[str, str]]]:
    """Read audit.jsonl and return (all_seen_urls_norm, fetched_urls_norm, [(url, page_text)])."""
    seen_norm: set[str] = set()
    fetched_norm: set[str] = set()
    fetched_pages: list[tuple[str, str]] = []
    if audit_log_path is None or not audit_log_path.exists():
        return seen_norm, fetched_norm, fetched_pages

    for line in audit_log_path.read_text(encoding="utf-8", errors="replace").splitlines():
        if not line.strip():
            continue
        try:
            ev = json.loads(line)
        except json.JSONDecodeError:
            continue
        if ev.get("event") != "tool_call" or not ev.get("success"):
            continue
        tool_name = ev.get("tool")
        if tool_name == "web_search":
            for u in ev.get("urls") or []:
                if isinstance(u, str) and u.strip():
                    seen_norm.add(_normalize_url(u))
            for u in _extract_urls(str(ev.get("output_preview") or "")):
                seen_norm.add(_normalize_url(u))
        elif tool_name == "fetch_url":
            candidates = [
                ev.get("requested_url"),
                ev.get("final_url"),
                (ev.get("arguments") or {}).get("url") if isinstance(ev.get("arguments"), dict) else None,
            ]
            primary_url = ""
            for u in candidates:
                if isinstance(u, str) and u.strip():
                    norm = _normalize_url(u)
                    seen_norm.add(norm)
                    fetched_norm.add(norm)
                    if not primary_url:
                        primary_url = u.strip()
            page_text = ""
            ftp = ev.get("fetched_text_path")
            if isinstance(ftp, str) and ftp:
                p = Path(ftp)
                if p.exists() and p.is_file():
                    page_text = p.read_text(encoding="utf-8", errors="replace")
            if not page_text:
                page_text = str(ev.get("output_preview") or "")
            if page_text:
                fetched_pages.append((primary_url or "(fetched page)", page_text))
    return seen_norm, fetched_norm, fetched_pages


def _find_verbatim_overlap(
    report_text: str,
    fetched_pages: list[tuple[str, str]],
    *,
    min_words: int = 15,
    similarity_threshold: float = 0.80,
    ngram_size: int = 5,
    task_prompt: str = "",
) -> tuple[str, str] | None:
    """Detect exact (15+ word) or fuzzy near-copy (sentence similarity >0.8 or 5-gram overlap) against fetched pages."""
    if not fetched_pages:
        return None
    # Restrict verbatim check to report body (before framework-generated ## Sources)
    m_src = re.search(r"(?im)^##\s+sources\s*$", report_text)
    body = report_text[: m_src.start()] if m_src else report_text
    # Strip URLs, source tags [S1], and markdown heading lines from report prose before comparing
    prose_lines = [
        re.sub(r"\[S\d+\]", " ", _URL_RE.sub(" ", line))
        for line in body.splitlines()
        if not line.lstrip().startswith("#")
    ]
    prose_text = "\n".join(prose_lines)
    report_words = re.findall(r"[a-z0-9]+", prose_text.lower())

    # 1. Exact 15+ word contiguous overlap
    if len(report_words) >= min_words:
        for src_url, page_text in fetched_pages:
            page_words = re.findall(r"[a-z0-9]+", _URL_RE.sub(" ", page_text).lower())
            if len(page_words) < min_words:
                continue
            page_ngrams: set[tuple[str, ...]] = {
                tuple(page_words[i : i + min_words]) for i in range(len(page_words) - min_words + 1)
            }
            for i in range(len(report_words) - min_words + 1):
                gram = tuple(report_words[i : i + min_words])
                if gram in page_ngrams:
                    return (" ".join(gram), src_url)

    # 2. Fuzzy sentence-level near-copy detection (SequenceMatcher > 0.80 OR 5-gram overlap)
    prompt_words = re.findall(r"[a-z0-9]+", (task_prompt or "").lower())
    prompt_5grams: set[tuple[str, ...]] = (
        {tuple(prompt_words[i : i + ngram_size]) for i in range(len(prompt_words) - ngram_size + 1)}
        if len(prompt_words) >= ngram_size
        else set()
    )

    report_sents: list[tuple[str, str, set[tuple[str, ...]]]] = []
    for raw_sent in re.split(r"(?<=[.!?])\s+|\n+", prose_text):
        sent = raw_sent.strip().lstrip("-*•0123456789. ")
        words = re.findall(r"[a-z0-9]+", sent.lower())
        if len(words) < 8:
            continue
        grams = {tuple(words[i : i + ngram_size]) for i in range(len(words) - ngram_size + 1)} - prompt_5grams
        report_sents.append((sent, " ".join(words), grams))

    if not report_sents:
        return None

    for src_url, page_text in fetched_pages:
        page_clean = _URL_RE.sub(" ", page_text)
        page_sents: list[tuple[str, set[tuple[str, ...]]]] = []
        for raw_ps in re.split(r"(?<=[.!?])\s+|\n+", page_clean):
            p_words = re.findall(r"[a-z0-9]+", raw_ps.lower())
            if len(p_words) < 6:
                continue
            p_grams = {tuple(p_words[i : i + ngram_size]) for i in range(len(p_words) - ngram_size + 1)}
            page_sents.append((" ".join(p_words), p_grams))

        for rep_orig, rep_norm, rep_grams in report_sents:
            rep_len = len(rep_norm)
            for page_norm, page_grams in page_sents:
                # 2a. Sentence-level SequenceMatcher similarity > 0.80
                max_l = max(rep_len, len(page_norm))
                min_l = min(rep_len, len(page_norm))
                if max_l > 0 and (min_l / max_l) >= 0.65:
                    ratio = difflib.SequenceMatcher(None, rep_norm, page_norm).ratio()
                    if ratio > similarity_threshold:
                        return (
                            f"Offending sentence (similarity={ratio:.2f} > {similarity_threshold:.2f}): {rep_orig[:220]!r}",
                            src_url,
                        )
                # 2b. 5-gram overlap against fetched sentence (excluding prompt boilerplate)
                if rep_grams and page_grams:
                    shared = rep_grams & page_grams
                    if len(shared) >= 3 or (len(rep_grams) >= 4 and (len(shared) / len(rep_grams)) >= 0.40):
                        sample_grams = [" ".join(g) for g in sorted(shared)[:2]]
                        return (
                            f"Offending sentence ({len(shared)}/{len(rep_grams)} shared {ngram_size}-grams, matched {sample_grams!r}): {rep_orig[:220]!r}",
                            src_url,
                        )
    return None


def _extract_sources_section(report_text: str) -> str:
    """Extract the text under the `## Sources` heading (or whole report if absent)."""
    m = re.search(r"(?im)^##\s+sources\s*$", report_text)
    if not m:
        return ""
    rest = report_text[m.end() :]
    next_h = re.search(r"(?m)^##\s+", rest)
    return rest[: next_h.start()] if next_h else rest


_NUM_UNIT_RE = re.compile(
    r"\b\d+(?:\.\d+)?(?:\s*[-–]\s*\d+(?:\.\d+)?)?\s*"
    r"(?:gb|gib|mb|mib|kb|tb|%|tok/s|tokens?/s|tokens?|bits?|-bit|billion|million)\b|"
    r"\b\d+(?:\.\d+)?[bk]\b|"
    r"\bQ[2-8]_[0-9A-Z_]+\b|"
    r"\b(?:FP(?:16|32|8)|INT[48])\b",
    re.IGNORECASE,
)
_MODEL_NAME_RE = re.compile(
    r"(?i)\b(?:"
    r"GPT-\d+(?:\.\d+)?|"
    r"Qwen\s*\d+(?:\.\d+)?(?:\s*[-:]?\s*(?:Coder\s*)?\d+(?:\.\d+)?[Bb])?|"
    r"Llama\s*\d+(?:\.\d+)?(?:\s+\d+(?:\.\d+)?[Bb])?|"
    r"Mistral\s*\d*(?:\.\d+)?(?:\s+\d+(?:\.\d+)?[Bb])?|"
    r"Gemma\s*\d+(?:\.\d+)?(?:\s+\d+(?:\.\d+)?[Bb])?|"
    r"Phi-\d+(?:\.\d+)?(?:\s*Mini)?|"
    r"DeepSeek[-\s]?R1(?:\s+\d+(?:\.\d+)?[Bb])?|"
    r"Granite\s*\d+(?:\.\d+)?(?:\s+Tiny)?|"
    r"TinyLlama(?:\s+\d+(?:\.\d+)?[Bb])?|"
    r"SmolLM\d*(?:\s+\d+(?:\.\d+)?[Bb])?|"
    r"Claude\s+\d+(?:\.\d+)?|"
    r"Gemini\s+\d+(?:\.\d+)?"
    r")\b"
)
_CLAIM_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+|\n+")


def _normalize_claim_token(token: str) -> str:
    t = token.strip().lower().replace("–", "-")
    t = re.sub(r"\s+", "", t)
    t = t.replace("-", "")
    return t


def _token_present_in_corpus(token: str, corpus_lower: str, corpus_compact: str) -> bool:
    """Check whether a number-with-unit or model name appears in the fetched page corpus."""
    norm = _normalize_claim_token(token)
    if not norm:
        return True
    if norm in corpus_compact:
        return True
    # Handle percentages (e.g. "20%" vs "20 percent")
    if norm.endswith("%"):
        num_part = norm[:-1]
        if f"{num_part}%" in corpus_compact or f"{num_part} percent" in corpus_lower:
            return True
    # Handle k-context shorthand (e.g. "32k" <-> "32768", "4k" <-> "4096", "16k" <-> "16384", "8k" <-> "8192")
    k_map = {"2k": "2048", "4k": "4096", "8k": "8192", "16k": "16384", "32k": "32768", "64k": "65536", "128k": "131072"}
    if norm in k_map and k_map[norm] in corpus_compact:
        return True
    for k_short, k_full in k_map.items():
        if norm.startswith(k_full) and k_short in corpus_compact:
            return True
    # Handle "-bit" vs "four-bit"/"4 bit"
    bit_words = {"4bit": "fourbit", "8bit": "eightbit", "16bit": "sixteenbit", "5bit": "fivebit", "3bit": "threebit"}
    if norm in bit_words and bit_words[norm] in corpus_compact:
        return True
    # Handle "7 billion" <-> "7b"
    m_bil = re.fullmatch(r"(\d+(?:\.\d+)?)billion", norm)
    if m_bil and f"{m_bil.group(1)}b" in corpus_compact:
        return True
    # Handle model names with ":" vs space (e.g. "qwen3.5:9b" vs "qwen 3.5 9b")
    alnum = re.sub(r"[^a-z0-9]+", "", token.lower())
    if len(alnum) >= 4 and not norm.endswith("%") and re.search(r"[a-z]", alnum) and re.search(r"\d", alnum):
        # Only use pure alnum collapse for model names (contains letter + digit and not a plain unit like 16gb)
        if not re.fullmatch(r"\d+(?:\.\d+)?(?:gb|gib|mb|mib|kb|tb|k|b|bit|bits|toks|tokens)", alnum):
            corpus_alnum = re.sub(r"[^a-z0-9]+", "", corpus_lower)
            if alnum in corpus_alnum:
                return True
    return False


def _select_relevant_excerpts(sentence: str, fetched_pages: list[tuple[str, str]], max_excerpts: int = 2) -> list[str]:
    """Select the top keyword-matching short excerpts from fetched pages for a flagged sentence."""
    keywords = {w for w in re.findall(r"[a-z0-9_]{3,}", sentence.lower()) if w not in {"the", "and", "for", "with", "that", "from", "this"}}
    scored: list[tuple[int, str]] = []
    for src_url, page_text in fetched_pages:
        for para in re.split(r"\n{1,}", page_text):
            p = para.strip()
            if len(p) < 30:
                continue
            p_words = set(re.findall(r"[a-z0-9_]{3,}", p.lower()))
            overlap = len(keywords & p_words)
            if overlap > 0:
                scored.append((overlap, f"[{src_url}] {p[:320]}"))
    scored.sort(key=lambda x: -x[0])
    return [text for _, text in scored[:max_excerpts]]


def check_report_claim_grounding(
    report_text: str,
    fetched_pages: list[tuple[str, str]],
    task_prompt: str,
    *,
    router: ModelRouter | None = None,
) -> tuple[RunnableCheckResult, list[str]]:
    """Extract numbers-with-units and model names from report body; flag ungrounded claims and verify flagged sentences via critic."""
    # Restrict body to everything before ## Sources
    m_src = re.search(r"(?im)^##\s+sources\s*$", report_text)
    body = report_text[: m_src.start()] if m_src else report_text
    if not fetched_pages:
        return (
            RunnableCheckResult(
                criterion="Body claims (numbers-with-units and model names) are grounded in fetched sources",
                command="report-check:claim-grounding:report.md",
                passed=True,
                exit_code=0,
                output_preview="No fetched pages to ground against.",
            ),
            [],
        )

    corpus_lower = "\n".join(text for _, text in fetched_pages).lower()
    corpus_compact = re.sub(r"[\s\-–:,]+", "", corpus_lower)
    prompt_lower = (task_prompt or "").lower()
    prompt_compact = re.sub(r"[\s\-–:,]+", "", prompt_lower)

    flagged_candidates: list[tuple[str, list[str]]] = []
    for raw_line in body.splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        for sent in _CLAIM_SENTENCE_SPLIT_RE.split(line):
            s = sent.strip().lstrip("-*•0123456789. ")
            if len(s) < 15:
                continue
            extracted: list[str] = []
            for rx in (_MODEL_NAME_RE, _NUM_UNIT_RE):
                for m in rx.finditer(s):
                    tok = m.group(0).strip()
                    if tok and tok not in extracted:
                        extracted.append(tok)
            if not extracted:
                continue
            missing_tokens: list[str] = []
            for tok in extracted:
                # Skip tokens explicitly given in the user prompt (e.g. "8GB")
                if _token_present_in_corpus(tok, prompt_lower, prompt_compact):
                    continue
                if not _token_present_in_corpus(tok, corpus_lower, corpus_compact):
                    missing_tokens.append(tok)
            if missing_tokens:
                flagged_candidates.append((s, missing_tokens))

    if not flagged_candidates:
        return (
            RunnableCheckResult(
                criterion="Body claims (numbers-with-units and model names) are grounded in fetched sources",
                command="report-check:claim-grounding:report.md",
                passed=True,
                exit_code=0,
                output_preview=f"All numbers-with-units and model names verified across {len(fetched_pages)} fetched source(s).",
            ),
            [],
        )

    # For flagged sentences ONLY, run a fast critic entailment call against matching source excerpts
    final_flagged: list[str] = []
    if router is not None:
        batch = flagged_candidates[:8]
        items_text: list[str] = []
        for idx, (sent, toks) in enumerate(batch):
            excerpts = _select_relevant_excerpts(sent, fetched_pages, max_excerpts=2)
            ex_block = "\n  ".join(excerpts) if excerpts else "(no matching excerpt found in fetched sources)"
            items_text.append(
                f"[{idx}] Claim: {sent}\n"
                f"  Flagged tokens not found verbatim: {toks}\n"
                f"  Closest source excerpts:\n  {ex_block}"
            )
        messages = [
            {
                "role": "system",
                "content": (
                    "You are a strict fact-checking Critic. For each numbered claim, check whether the provided "
                    "source excerpts genuinely support the specific numbers, units, and model names in the claim. "
                    "Mark supported=false if a number, percentage, memory figure, or model name is invented or contradicts the excerpts. "
                    "Return ONLY JSON matching ClaimEntailmentResult."
                ),
            },
            {"role": "user", "content": "\n\n".join(items_text)},
        ]
        try:
            verdict, resp = router.chat_structured("critic", messages, ClaimEntailmentResult, temperature=0.0)
            router._emit_audit(
                {
                    "event": "claim_entailment_check",
                    "model": resp.model,
                    "flagged_input_count": len(batch),
                    "latency_ms": resp.latency_ms,
                }
            )
            by_idx = {item.index: item for item in verdict.results}
            for idx, (sent, toks) in enumerate(batch):
                item = by_idx.get(idx)
                if item is not None and item.supported:
                    continue
                reason = f" ({item.reason})" if (item and item.reason) else ""
                final_flagged.append(f"{sent} [ungrounded: {', '.join(toks)}]{reason}")
            for sent, toks in flagged_candidates[8:]:
                final_flagged.append(f"{sent} [ungrounded: {', '.join(toks)}]")
        except Exception:
            final_flagged = [f"{sent} [ungrounded: {', '.join(toks)}]" for sent, toks in flagged_candidates]
    else:
        final_flagged = [f"{sent} [ungrounded: {', '.join(toks)}]" for sent, toks in flagged_candidates]

    if not final_flagged:
        return (
            RunnableCheckResult(
                criterion="Body claims (numbers-with-units and model names) are grounded in fetched sources",
                command="report-check:claim-grounding:report.md",
                passed=True,
                exit_code=0,
                output_preview=f"Critic confirmed all {len(flagged_candidates)} flagged sentence(s) are entailed by fetched sources.",
            ),
            [],
        )

    summary_preview = "; ".join(final_flagged[:5])
    return (
        RunnableCheckResult(
            criterion="Body claims (numbers-with-units and model names) are grounded in fetched sources",
            command="report-check:claim-grounding:report.md",
            passed=False,
            exit_code=1,
            output_preview=summary_preview[:800],
            failure_reason=(
                f"{len(final_flagged)} unsupported/ungrounded claim(s) detected (remove or replace with facts from notes.md): "
                + " | ".join(final_flagged[:5])
            ),
        ),
        final_flagged,
    )


_SOURCE_TAG_RE = re.compile(r"\[S(\d+)\]", re.IGNORECASE)
_STOPWORDS = frozenset(
    {
        "the", "and", "for", "with", "that", "this", "from", "are", "was", "were", "have", "has",
        "can", "will", "not", "but", "into", "more", "than", "also", "when", "they", "their", "using",
        "used", "use", "about", "which", "such", "only", "most", "some", "other", "your", "these", "those",
    }
)


def check_report_source_diversity(
    report_text: str,
    fetched_pages: list[tuple[str, str]],
    *,
    min_distinct_sources: int = 3,
    rel_report: str = "report.md",
) -> RunnableCheckResult:
    """Verify report body claims draw on >= min_distinct_sources distinct fetched sources via [S1]..[SN] tags."""
    m_src = re.search(r"(?im)^##\s+sources\s*$", report_text)
    body = report_text[: m_src.start()] if m_src else report_text
    num_fetched = len(fetched_pages)
    if num_fetched == 0:
        return RunnableCheckResult(
            criterion=f"Report body draws claims from at least {min_distinct_sources} distinct fetched sources",
            command=f"report-check:source-diversity:{rel_report}",
            passed=False,
            exit_code=1,
            failure_reason="No fetched sources available in audit log.",
        )

    # Precompute content keywords per fetched source (1-indexed matching [S1]..[SN])
    source_keywords: dict[int, set[str]] = {}
    for idx, (_url, page_text) in enumerate(fetched_pages, start=1):
        words = {w for w in re.findall(r"[a-z0-9_]{3,}", page_text.lower()) if w not in _STOPWORDS}
        source_keywords[idx] = words

    valid_cited: set[int] = set()
    invalid_tags: list[str] = []
    for raw_sent in re.split(r"(?<=[.!?])\s+|\n+", body):
        sent = raw_sent.strip()
        if not sent or sent.startswith("#"):
            continue
        tags_in_sent = [int(m.group(1)) for m in _SOURCE_TAG_RE.finditer(sent)]
        if not tags_in_sent:
            continue
        sent_words = {w for w in re.findall(r"[a-z0-9_]{3,}", _SOURCE_TAG_RE.sub(" ", sent).lower()) if w not in _STOPWORDS}
        for n in tags_in_sent:
            if n < 1 or n > num_fetched:
                tag_label = f"[S{n}]"
                if tag_label not in invalid_tags:
                    invalid_tags.append(tag_label)
                continue
            # Require at least 1 shared content keyword between the tagged sentence and source n
            if sent_words & source_keywords.get(n, set()):
                valid_cited.add(n)

    required = min(min_distinct_sources, num_fetched) if num_fetched < min_distinct_sources else min_distinct_sources
    passed = len(valid_cited) >= min_distinct_sources and not invalid_tags
    reasons: list[str] = []
    if invalid_tags:
        reasons.append(f"Invalid source tag(s) out of range [S1]..[S{num_fetched}]: {invalid_tags}")
    if len(valid_cited) < min_distinct_sources:
        cited_labels = [f"[S{i}]" for i in sorted(valid_cited)]
        reasons.append(
            f"Report body cites only {len(valid_cited)} distinct grounded source(s) ({cited_labels}); "
            f"draw claims from at least {min_distinct_sources} distinct sources in notes.md using [S1]..[S{num_fetched}] tags."
        )
    return RunnableCheckResult(
        criterion=f"Report body draws claims from at least {min_distinct_sources} distinct fetched sources",
        command=f"report-check:source-diversity:{rel_report}",
        passed=passed,
        exit_code=0 if passed else 1,
        output_preview=f"grounded_body_sources={[f'S{i}' for i in sorted(valid_cited)]} (required >= {min_distinct_sources})",
        failure_reason="; ".join(reasons),
    )


def run_report_provenance_and_structure_checks(
    workspace_root: Path,
    task_prompt: str,
    audit_log_path: Path | None,
    *,
    verbatim_window_words: int = 15,
    router: ModelRouter | None = None,
) -> list[RunnableCheckResult]:
    """Run deterministic structural, citation-provenance, and verbatim-copy checks for Markdown research reports."""
    if not task_prompt:
        return []
    m_report = _REPORT_MD_PROMPT_RE.search(task_prompt)
    if not m_report:
        return []

    rel_report = m_report.group(1).replace("\\", "/")
    report_path = (workspace_root / rel_report).resolve()
    results: list[RunnableCheckResult] = []

    if not report_path.exists() or not report_path.is_file():
        results.append(
            RunnableCheckResult(
                criterion=f"{rel_report} exists and is non-empty",
                command=f"report-check:exists:{rel_report}",
                passed=False,
                exit_code=1,
                failure_reason=f"{rel_report} does not exist yet",
            )
        )
        return results

    text = report_path.read_text(encoding="utf-8", errors="replace")
    stripped = text.strip()
    fence_count = sum(1 for line in text.splitlines() if line.lstrip().startswith("```"))
    if not stripped:
        results.append(
            RunnableCheckResult(
                criterion=f"{rel_report} exists and is non-empty",
                command=f"report-check:exists:{rel_report}",
                passed=False,
                exit_code=1,
                failure_reason=f"{rel_report} exists but is empty",
            )
        )
        return results
    if fence_count % 2 != 0:
        results.append(
            RunnableCheckResult(
                criterion=f"{rel_report} exists and is non-empty",
                command=f"report-check:exists:{rel_report}",
                passed=False,
                exit_code=1,
                failure_reason=f"Unbalanced markdown code fences in {rel_report} (``` count={fence_count})",
            )
        )
    else:
        results.append(
            RunnableCheckResult(
                criterion=f"{rel_report} exists and is non-empty",
                command=f"report-check:exists:{rel_report}",
                passed=True,
                exit_code=0,
                output_preview=f"{rel_report}: {len(text)} chars, {len(text.split())} words",
            )
        )

    # 1. Exact headings check (derived verbatim from quoted "## ..." headings in prompt)
    required_headings = [h.strip() for h in _QUOTED_HEADING_RE.findall(task_prompt)]
    if required_headings:
        present_lines = {line.strip() for line in text.splitlines()}
        missing = [h for h in required_headings if h not in present_lines]
        results.append(
            RunnableCheckResult(
                criterion="All required exact headings are present",
                command=f"report-check:headings:{rel_report}",
                passed=len(missing) == 0,
                exit_code=0 if not missing else 1,
                output_preview=f"Required headings ({len(required_headings)}): {required_headings}",
                failure_reason=f"Missing exact heading(s): {missing}" if missing else "",
            )
        )

    # 2. Word count range check (derived from "between X and Y words" in prompt)
    m_words = _WORD_RANGE_RE.search(task_prompt)
    if m_words:
        min_w, max_w = int(m_words.group(1)), int(m_words.group(2))
        wc = len(text.split())
        in_range = min_w <= wc <= max_w
        results.append(
            RunnableCheckResult(
                criterion=f"Word count is between {min_w} and {max_w} words",
                command=f"report-check:word-count:{rel_report}",
                passed=in_range,
                exit_code=0 if in_range else 1,
                output_preview=f"word_count={wc} (required {min_w}..{max_w})",
                failure_reason="" if in_range else f"Word count is {wc}, expected between {min_w} and {max_w} words",
            )
        )

    # 3. Minimum distinct source URLs under ## Sources (and actually fetched via fetch_url)
    all_report_urls = _extract_urls(text)
    m_src = _MIN_SOURCES_RE.search(task_prompt)
    if m_src:
        min_sources = int(m_src.group(1))
        sources_section = _extract_sources_section(text)
        source_urls = _extract_urls(sources_section) if sources_section else []
        distinct_source_urls = list(dict.fromkeys(_normalize_url(u) for u in source_urls))
        _, fetched_norm_for_count, _ = _load_audit_web_provenance(audit_log_path)
        must_be_fetched = bool(_MUST_BE_FETCHED_RE.search(task_prompt))
        if must_be_fetched and len(fetched_norm_for_count) < min_sources:
            needed = min_sources - len(fetched_norm_for_count)
            enough = False
            src_reason = (
                f"Only {len(fetched_norm_for_count)} distinct URL(s) were actually fetched via fetch_url; "
                f"need at least {min_sources}. Fetch {needed} more distinct URL(s) from web_search "
                "(replace failed fetches instead of padding)."
            )
        elif len(distinct_source_urls) < min_sources:
            enough = False
            src_reason = (
                f"Found only {len(distinct_source_urls)} distinct URL(s) under ## Sources; need at least {min_sources}"
            )
        else:
            enough = True
            src_reason = ""
        results.append(
            RunnableCheckResult(
                criterion=f"At least {min_sources} distinct source URLs listed under ## Sources",
                command=f"report-check:sources-count:{rel_report}",
                passed=enough,
                exit_code=0 if enough else 1,
                output_preview=f"distinct_sources={len(distinct_source_urls)}, fetched={len(fetched_norm_for_count)} (required >= {min_sources})",
                failure_reason=src_reason,
            )
        )

    # 4. Citation-provenance check: every http(s) URL in report.md must appear in audit.jsonl
    needs_provenance = bool(all_report_urls) or any(
        kw in task_prompt.lower() for kw in ("web_search", "fetch_url", "## sources", "source url")
    )
    if needs_provenance:
        seen_norm, fetched_norm, fetched_pages = _load_audit_web_provenance(audit_log_path)
        unlogged: list[str] = []
        unfetched: list[str] = []
        must_be_fetched = bool(_MUST_BE_FETCHED_RE.search(task_prompt))
        for raw_u in all_report_urls:
            norm = _normalize_url(raw_u)
            if norm not in seen_norm:
                if raw_u not in unlogged:
                    unlogged.append(raw_u)
            elif must_be_fetched and norm not in fetched_norm:
                if raw_u not in unfetched:
                    unfetched.append(raw_u)

        prov_failures: list[str] = []
        if not all_report_urls:
            prov_failures.append(f"No http(s) URLs found in {rel_report}")
        if unlogged:
            prov_failures.append(
                f"Fabricated/unlogged URL(s) not returned by web_search or fetched by fetch_url: {unlogged}"
            )
        if unfetched:
            prov_failures.append(
                f"Cited URL(s) were never fetched via fetch_url (must fetch every cited URL): {unfetched}"
            )
        results.append(
            RunnableCheckResult(
                criterion="Every cited URL appears in the task audit log (provenance verified)",
                command=f"report-check:citation-provenance:{rel_report}",
                passed=len(prov_failures) == 0,
                exit_code=0 if not prov_failures else 1,
                output_preview=f"checked={len(all_report_urls)} urls, audit_logged={len(seen_norm)}, fetched={len(fetched_norm)}",
                failure_reason="; ".join(prov_failures),
            )
        )

        # 5. Verbatim & fuzzy near-copy check (exact 15+ words, similarity > 0.80, or 5-gram overlap)
        overlap = _find_verbatim_overlap(
            text, fetched_pages, min_words=verbatim_window_words, task_prompt=task_prompt
        )
        results.append(
            RunnableCheckResult(
                criterion=f"No verbatim or near-verbatim copies from fetched pages",
                command=f"report-check:no-verbatim-copy:{rel_report}",
                passed=overlap is None,
                exit_code=0 if overlap is None else 1,
                output_preview=f"checked against {len(fetched_pages)} fetched page(s) (exact={verbatim_window_words}w, sim>0.80, 5-gram)",
                failure_reason=(
                    ""
                    if overlap is None
                    else (
                        f"Near-verbatim copy from {overlap[1]} — {overlap[0]}. "
                        f"Fix: use edit_file on {rel_report} to rewrite ONLY that sentence using fresh wording "
                        "and a different sentence structure while keeping its factual meaning and [S#] tag."
                    )
                ),
            )
        )

        # 6. Claim-grounding check: numbers-with-units & model names verified against fetched pages (+ critic entailment on flagged)
        grounding_res, _flagged = check_report_claim_grounding(text, fetched_pages, task_prompt, router=router)
        grounding_res.command = f"report-check:claim-grounding:{rel_report}"
        results.append(grounding_res)

        # 7. Source-diversity check: when prompt requests >=3 sources, report body must draw on >=3 distinct tagged sources
        if m_src and int(m_src.group(1)) >= 3:
            results.append(
                check_report_source_diversity(
                    text, fetched_pages, min_distinct_sources=3, rel_report=rel_report
                )
            )

    return results


_NEGATED_DELETE_RE = re.compile(
    r"(?i)\b(?:don'?t|do\s+not|never|without|no|avoid)\s+(?:delete|deleting|deletion|remove|removing|removal|erase|erasing|purge|wipe)\b"
)
_EXPLICIT_DELETE_RE = re.compile(
    r"(?i)\b(?:delete|remove|erase|purge|wipe)\s+(?:the\s+|all\s+|old\s+|unused\s+|temp\s+)?(?:file|files|folder|folders|dir|directory|directories|\S+\.\w+)"
)
_STRICT_CHECKSUM_TASK_RE = re.compile(
    r"(?i)(?:don'?t\s+delete|do\s+not\s+delete|never\s+delete|without\s+deleting|"
    r"\b(?:organize|reorganize|re-organize|categorize|sort|move|relocate|subfolder|subfolders|archive|preserve)\b)"
)


def snapshot_workspace_checksums(workspace_root: Path) -> dict[str, str]:
    """Snapshot SHA-256 checksums of all non-cache regular files currently in workspace_root."""
    manifest: dict[str, str] = {}
    root = workspace_root.resolve()
    if not root.exists():
        return manifest
    for fp in sorted(root.rglob("*")):
        if not fp.is_file():
            continue
        rel = fp.relative_to(root)
        if any(part in _SNAPSHOT_SKIP_DIRS for part in rel.parts):
            continue
        try:
            digest = hashlib.sha256(fp.read_bytes()).hexdigest()
        except OSError:
            continue
        manifest[rel.as_posix()] = digest
    return manifest


def _prompt_explicitly_requests_deletion(task_prompt: str) -> bool:
    """Return True only when the task prompt affirmatively asks to delete files (ignoring negated phrases)."""
    if not task_prompt:
        return False
    cleaned = _NEGATED_DELETE_RE.sub(" ", task_prompt)
    return bool(_EXPLICIT_DELETE_RE.search(cleaned))


def check_no_data_loss_invariant(
    workspace_root: Path,
    initial_manifest: dict[str, str],
    task_prompt: str = "",
    *,
    files_changed: list[str] | None = None,
) -> RunnableCheckResult | None:
    """Verify pre-existing workspace files were not lost or silently overwritten.

    For file-moving/organizing/no-delete tasks, every original SHA-256 checksum (exact multiset)
    must still exist somewhere in workspace_root. For general in-place editing tasks, a pre-existing
    file's checksum may change ONLY if that exact file was explicitly modified via file tools and
    still exists as a non-empty file; all other original checksums must remain intact.
    """
    if not initial_manifest:
        return None
    if _prompt_explicitly_requests_deletion(task_prompt):
        return None

    current_manifest = snapshot_workspace_checksums(workspace_root)
    strict_mode = bool(_STRICT_CHECKSUM_TASK_RE.search(task_prompt or ""))
    changed_norm = {p.replace("\\", "/").lstrip("./") for p in (files_changed or [])}

    # In non-strict editing mode, allow in-place updates to files explicitly edited via file tools
    # as long as those files still exist and are non-empty.
    checked_initial: dict[str, str] = {}
    for rel_path, digest in initial_manifest.items():
        if not strict_mode and rel_path in changed_norm and rel_path in current_manifest:
            cur_fp = (workspace_root / rel_path).resolve()
            if cur_fp.exists() and cur_fp.is_file() and cur_fp.stat().st_size > 0:
                continue
        checked_initial[rel_path] = digest

    initial_counts = Counter(checked_initial.values())
    current_counts = Counter(current_manifest.values())

    paths_by_digest: dict[str, list[str]] = {}
    for rel_path, digest in checked_initial.items():
        paths_by_digest.setdefault(digest, []).append(rel_path)

    missing_details: list[str] = []
    missing_total = 0
    for digest, needed in initial_counts.items():
        have = current_counts.get(digest, 0)
        if have < needed:
            shortfall = needed - have
            missing_total += shortfall
            orig_paths = paths_by_digest.get(digest, [])
            label = ", ".join(orig_paths[:3])
            missing_details.append(f"{label} (sha256:{digest[:10]}..., missing {shortfall}/{needed})")

    passed = missing_total == 0
    return RunnableCheckResult(
        criterion="No pre-existing workspace files were lost or overwritten (no-data-loss checksum invariant)",
        command="invariant-check:no-data-loss",
        passed=passed,
        exit_code=0 if passed else 1,
        output_preview=(
            f"Verified all {len(checked_initial)} required pre-existing file checksum(s) preserved "
            f"across {len(current_manifest)} current workspace file(s)."
            if passed
            else f"Missing {missing_total}/{len(checked_initial)} original checksum(s): {'; '.join(missing_details[:8])}"
        ),
        failure_reason=(
            ""
            if passed
            else (
                f"No-data-loss invariant failed: {missing_total} original file checksum(s) no longer exist "
                f"anywhere in workspace/: {'; '.join(missing_details[:8])}. "
                "Restore all missing/overwritten files so no original data is lost."
            )
        ),
    )


def check_prompt_urls_fetched(
    task_prompt: str,
    audit_log_path: Path | None,
) -> RunnableCheckResult | None:
    """When the original user prompt explicitly specifies http(s) URL(s), verify every one was actually fetched."""
    if not task_prompt:
        return None
    prompt_urls = list(dict.fromkeys(_extract_urls(task_prompt)))
    if not prompt_urls:
        return None
    _, fetched_norm, _ = _load_audit_web_provenance(audit_log_path)
    missing = [u for u in prompt_urls if _normalize_url(u) not in fetched_norm]
    passed = len(missing) == 0
    return RunnableCheckResult(
        criterion="Every URL explicitly requested in the original user prompt was successfully fetched",
        command="invariant-check:prompt-urls-fetched",
        passed=passed,
        exit_code=0 if passed else 1,
        output_preview=(
            f"Verified {len(prompt_urls)} prompt URL(s) fetched successfully."
            if passed
            else f"Unfetched prompt URL(s): {missing}"
        ),
        failure_reason=(
            ""
            if passed
            else (
                f"Required URL(s) from the original user prompt were never successfully fetched: {missing}. "
                "Do not substitute a different URL or fallback topic; fail honestly if the URL is unreachable."
            )
        ),
    )


def execute_runnable_checks(
    checks: list[RunnableCheck],
    registry: ToolRegistry | None,
    ctx: ToolContext | None,
    *,
    task_prompt: str = "",
) -> list[RunnableCheckResult]:
    """Execute planned runnable checks through the sandboxed run_shell tool."""
    if registry is None or ctx is None:
        return []
    has_initial_manifest = bool(ctx.initial_checksum_manifest)
    has_prompt_urls = bool(_extract_urls(task_prompt or ""))
    if not checks and not _REPORT_MD_PROMPT_RE.search(task_prompt or "") and not has_initial_manifest and not has_prompt_urls:
        return []

    results: list[RunnableCheckResult] = []
    for chk in checks:
        structural_file = is_structural_file_check(chk.command)
        # For structural README/file checks, never require the filename itself as content; verify exists & non-empty (+ optional '#')
        effective_expected = (
            [s for s in chk.expected_output_contains if s.strip() and not re.match(r"(?i)^readme(?:\.md)?$", s.strip())]
            if structural_file
            else [s for s in chk.expected_output_contains if s.strip()]
        )
        ungrounded = (
            [s for s in effective_expected if not is_expected_value_grounded(s, task_prompt)]
            if task_prompt
            else []
        )
        tool_res = registry.execute("run_shell", {"command": chk.command}, ctx)
        raw_exit = tool_res.metadata.get("exit_code")
        exit_code = int(raw_exit) if raw_exit is not None else (0 if tool_res.success else 1)
        output = tool_res.output or ""
        combined = f"{output}\n{tool_res.error}".strip()

        failures: list[str] = []
        if not tool_res.success and chk.expected_exit_code == 0:
            failures.append(tool_res.error or f"Command exited with code {exit_code}")
        elif exit_code != chk.expected_exit_code:
            failures.append(f"Expected exit code {chk.expected_exit_code}, got {exit_code}")

        if structural_file:
            # Must be non-empty (run_shell reports '(exit code 0, no output)' when file is empty)
            stripped = output.strip()
            if not stripped or stripped.startswith("(exit code 0, no output)"):
                failures.append("File exists but is empty")
            else:
                fence_count = sum(1 for line in output.splitlines() if line.lstrip().startswith("```"))
                if fence_count % 2 != 0:
                    failures.append(
                        f"Unbalanced markdown code fence lines (``` count={fence_count}, expected even number)"
                    )

        # Only enforce grounded expected_output_contains; invented guesses mark the check unverified
        grounded_expected = [s for s in effective_expected if s not in ungrounded]
        lower_out = output.lower()
        for expected_sub in grounded_expected:
            m_req = re.fullmatch(r"\s*(\d+)\s+passed\s*", expected_sub.lower())
            if m_req and "pytest" in chk.command.lower():
                req_n = int(m_req.group(1))
                m_act = re.search(r"(\d+)\s+passed", lower_out)
                if not m_act or int(m_act.group(1)) < req_n:
                    actual_str = m_act.group(1) if m_act else "0"
                    failures.append(f"Expected at least {req_n} passed tests, got {actual_str}")
            elif expected_sub.lower() not in lower_out:
                failures.append(f"Expected output substring {expected_sub!r} not found in output")

        is_unverified = bool(ungrounded) and len(failures) == 0
        passed = len(failures) == 0 and not is_unverified
        failure_reason = "; ".join(failures)
        if is_unverified:
            failure_reason = f"Invented expected_output_contains not in user prompt: {ungrounded!r}"

        results.append(
            RunnableCheckResult(
                criterion=chk.criterion,
                command=chk.command,
                passed=passed,
                exit_code=exit_code,
                output_preview=combined[:800],
                failure_reason=failure_reason,
                unverified=is_unverified,
                ungrounded_values=ungrounded,
            )
        )

    # Append deterministic Markdown report structural, citation-provenance, verbatim-copy, and claim-grounding checks
    audit_path = ctx.audit_logger.log_path if ctx.audit_logger is not None else None
    report_checks = run_report_provenance_and_structure_checks(
        ctx.workspace_root, task_prompt, audit_path, router=ctx.router
    )
    results.extend(report_checks)

    # Append generic no-data-loss checksum invariant when workspace had pre-existing files before the task
    if ctx.initial_checksum_manifest:
        ndl = check_no_data_loss_invariant(
            ctx.workspace_root,
            ctx.initial_checksum_manifest,
            task_prompt=task_prompt,
            files_changed=ctx.files_changed,
        )
        if ndl is not None:
            results.append(ndl)

    # Append deterministic prompt-URL check so impossible/unreachable prompt URLs can never false-pass
    prompt_url_chk = check_prompt_urls_fetched(task_prompt, audit_path)
    if prompt_url_chk is not None:
        results.append(prompt_url_chk)

    return results


_SNAPSHOT_SKIP_DIRS = frozenset({"__pycache__", ".pytest_cache", ".git", ".venv", "venv"})
_PYTEST_PASSED_RE = re.compile(r"(\d+)\s+passed", re.IGNORECASE)


def score_check_results(results: list[RunnableCheckResult]) -> tuple[int, int]:
    """Return comparable check score (passing_checks_count, pytest_tests_passed_count)."""
    passed_checks = sum(1 for r in results if r.passed and not r.unverified)
    pytest_passed = 0
    for r in results:
        if "pytest" in r.command.lower():
            m = _PYTEST_PASSED_RE.search(r.output_preview or "")
            if m:
                pytest_passed += int(m.group(1))
    return (passed_checks, pytest_passed)


class WorkspaceRegressionGuard:
    """Tracks the best runnable-check score + workspace snapshot and reverts edits that regress checks."""

    def __init__(self, workspace_root: Path, snapshot_dir: Path):
        self.workspace_root = workspace_root.resolve()
        self.snapshot_dir = snapshot_dir.resolve()
        self.best_score: tuple[int, int] = (0, 0)
        self.best_results: list[RunnableCheckResult] = []
        self.has_snapshot: bool = False
        self.regressions_detected: int = 0
        self._check_signature: tuple[str, ...] | None = None

    def _save_snapshot(self) -> None:
        if self.snapshot_dir.exists():
            shutil.rmtree(self.snapshot_dir, ignore_errors=True)
        self.snapshot_dir.mkdir(parents=True, exist_ok=True)
        if not self.workspace_root.exists():
            return
        for fp in self.workspace_root.rglob("*"):
            if not fp.is_file():
                continue
            rel = fp.relative_to(self.workspace_root)
            if any(part in _SNAPSHOT_SKIP_DIRS for part in rel.parts):
                continue
            dest = self.snapshot_dir / rel
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(fp, dest)
        self.has_snapshot = True

    def _restore_snapshot(self) -> None:
        if not self.has_snapshot or not self.snapshot_dir.exists():
            return
        # Remove current non-cache workspace files
        if self.workspace_root.exists():
            for fp in sorted(self.workspace_root.rglob("*"), reverse=True):
                rel = fp.relative_to(self.workspace_root)
                if any(part in _SNAPSHOT_SKIP_DIRS for part in rel.parts):
                    continue
                try:
                    if fp.is_file():
                        fp.unlink()
                    elif fp.is_dir() and not any(fp.iterdir()):
                        fp.rmdir()
                except OSError:
                    continue
        # Copy snapshot files back into workspace
        for fp in self.snapshot_dir.rglob("*"):
            if not fp.is_file():
                continue
            rel = fp.relative_to(self.snapshot_dir)
            dest = self.workspace_root / rel
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(fp, dest)

    def evaluate(self, check_results: list[RunnableCheckResult], *, allow_revert: bool = True) -> tuple[bool, str]:
        """Record new best score/snapshot or revert workspace if an edit regressed check score."""
        if not check_results:
            return False, ""
        cur_score = score_check_results(check_results)
        sig = tuple(sorted(r.command.strip().lower() for r in check_results))

        # If the plan's check set changed (e.g. after a replan), re-baseline instead of comparing apples to oranges
        if self._check_signature is not None and sig != self._check_signature:
            self._check_signature = sig
            self.best_score = cur_score
            self.best_results = list(check_results)
            if cur_score > (0, 0):
                self._save_snapshot()
            else:
                self.has_snapshot = False
            return False, ""

        self._check_signature = sig

        if cur_score > self.best_score:
            self.best_score = cur_score
            self.best_results = list(check_results)
            self._save_snapshot()
            return False, ""

        if allow_revert and self.has_snapshot and cur_score < self.best_score:
            self.regressions_detected += 1
            prev_by_cmd = {r.command: r for r in self.best_results}
            regressed_lines: list[str] = []
            for r in check_results:
                prev = prev_by_cmd.get(r.command)
                if prev and prev.passed and not r.passed:
                    regressed_lines.append(
                        f"- `{r.command}` regressed from PASS to FAIL: {r.failure_reason or r.output_preview[:200]}"
                    )
                elif "pytest" in r.command.lower() and prev is not None:
                    prev_m = _PYTEST_PASSED_RE.search(prev.output_preview or "")
                    cur_m = _PYTEST_PASSED_RE.search(r.output_preview or "")
                    prev_n = int(prev_m.group(1)) if prev_m else 0
                    cur_n = int(cur_m.group(1)) if cur_m else 0
                    if cur_n < prev_n:
                        regressed_lines.append(
                            f"- `{r.command}` pytest passed tests dropped from {prev_n} to {cur_n}"
                        )
            if not regressed_lines:
                regressed_lines.append(
                    f"- Check score dropped from {self.best_score[0]}/{len(check_results)} "
                    f"to {cur_score[0]}/{len(check_results)}"
                )
            self._restore_snapshot()
            diff_msg = (
                f"that edit made things worse (checks regressed from {self.best_score[0]}/{len(check_results)} "
                f"to {cur_score[0]}/{len(check_results)}; workspace restored to best snapshot):\n"
                + "\n".join(regressed_lines)
            )
            return True, diff_msg

        return False, ""


class Verifier:
    """Verifies task completion by running planned sandboxed checks plus critic evaluation."""

    def __init__(self, router: ModelRouter):
        self.router = router

    def _reconcile_verdict(
        self,
        plan: Plan,
        critic_result: VerificationResult,
        check_results: list[RunnableCheckResult],
    ) -> VerificationResult:
        """Deterministically enforce runnable check outcomes and flag unchecked criteria as unverified."""
        critic_result.check_results = list(check_results)

        # Build reconciled per-criterion results covering all plan.success_criteria
        existing_by_crit = {c.criterion.strip().lower(): c for c in critic_result.criteria_results}
        reconciled: list[CriterionCheck] = []

        for crit in plan.success_criteria:
            matching_checks = [
                cr for cr in check_results if _criterion_matches(crit, cr.criterion, check_command=cr.command)
            ]
            prior = existing_by_crit.get(crit.strip().lower())

            if matching_checks:
                if any(not mc.passed and not mc.unverified for mc in matching_checks):
                    reasons = "; ".join(
                        f"`{mc.command}` failed: {mc.failure_reason}"
                        for mc in matching_checks
                        if not mc.passed and not mc.unverified
                    )
                    reconciled.append(
                        CriterionCheck(criterion=crit, passed=False, status="failed", evidence=reasons)
                    )
                elif any(mc.unverified for mc in matching_checks):
                    reasons = "; ".join(
                        f"`{mc.command}` unverified ({mc.failure_reason})"
                        for mc in matching_checks
                        if mc.unverified
                    )
                    reconciled.append(
                        CriterionCheck(criterion=crit, passed=False, status="unverified", evidence=reasons)
                    )
                else:
                    cmds = ", ".join(f"`{mc.command}` (exit={mc.exit_code})" for mc in matching_checks)
                    evidence = f"Verified by runnable check(s): {cmds}"
                    reconciled.append(
                        CriterionCheck(criterion=crit, passed=True, status="passed", evidence=evidence)
                    )
            else:
                # No runnable check covered this criterion -> explicitly flag as 'unverified'
                base_ev = prior.evidence if prior and prior.evidence else "Inspected via logs/files only"
                passed_flag = prior.passed if prior is not None else critic_result.passed
                reconciled.append(
                    CriterionCheck(
                        criterion=crit,
                        passed=passed_flag,
                        status="unverified",
                        evidence=f"{base_ev} (unverified: no runnable check executed)",
                    )
                )

        critic_result.criteria_results = reconciled

        # Populate flagged_claims from claim-grounding checks for report.md visibility
        for cr in check_results:
            if cr.command.startswith("report-check:claim-grounding:") and not cr.passed and cr.failure_reason:
                if cr.failure_reason not in critic_result.flagged_claims:
                    critic_result.flagged_claims.append(cr.failure_reason)

        # HARD GATE: Any actual FAILED runnable check forces passed=False (cannot be done or done_unverified).
        # Unverified checks (command exited cleanly, but planner invented expected strings not in prompt)
        # or unverified criteria (judged by critic without a deterministic check) never count as fully
        # verified `done`; when zero checks failed and the critic passed against the original prompt,
        # they yield `passed=True, unverified=True` -> TaskStatus.DONE_UNVERIFIED.
        failed_checks = [cr for cr in check_results if not cr.passed and not cr.unverified]
        unverified_checks = [cr for cr in check_results if cr.unverified]
        unverified_criteria = [cr for cr in reconciled if cr.effective_status == "unverified"]

        if failed_checks:
            critic_result.passed = False
            critic_result.unverified = False
            fail_summaries = [
                f"Check `{fc.command}` failed ({fc.failure_reason}). Output: {fc.output_preview[:250]}"
                for fc in failed_checks
            ]
            for fs in fail_summaries:
                if fs not in critic_result.missing_or_failed:
                    critic_result.missing_or_failed.append(fs)
            if not critic_result.summary or "all success criteria" in critic_result.summary.lower():
                critic_result.summary = (
                    f"{len(failed_checks)} failed and {len(unverified_checks)} unverified executable check(s) "
                    f"out of {len(check_results)}."
                )
            if not critic_result.suggested_fix:
                critic_result.suggested_fix = "Fix the code or checks so all grounded runnable checks pass: " + "; ".join(
                    fail_summaries
                )
        elif unverified_checks or unverified_criteria:
            critic_result.unverified = True
            if critic_result.passed:
                unver_notes = [f"Check `{uc.command}` unverified ({uc.failure_reason})" for uc in unverified_checks]
                for note in unver_notes:
                    if note not in critic_result.missing_or_failed:
                        critic_result.missing_or_failed.append(note)
                if "unverified" not in (critic_result.summary or "").lower():
                    critic_result.summary = (
                        f"{critic_result.summary} (Completed as done_unverified: "
                        f"{len(unverified_checks)} unverified check(s), {len(unverified_criteria)} unverified criterion/criteria.)"
                    ).strip()
        else:
            critic_result.unverified = False

        return critic_result

    def verify(
        self,
        task_prompt: str,
        plan: Plan,
        step_results: list[dict[str, Any]],
        workspace_root: Path,
        files_changed: list[str],
        *,
        registry: ToolRegistry | None = None,
        ctx: ToolContext | None = None,
        precomputed_checks: list[RunnableCheckResult] | None = None,
    ) -> tuple[VerificationResult, int]:
        check_results = (
            precomputed_checks
            if precomputed_checks is not None
            else execute_runnable_checks(plan.runnable_checks, registry, ctx, task_prompt=task_prompt)
        )

        # Partition criteria: those covered by >= 1 runnable check vs those with no runnable check
        unlinked_criteria = [
            crit
            for crit in plan.success_criteria
            if not any(_criterion_matches(crit, cr.criterion, check_command=cr.command) for cr in check_results)
        ]

        # Deterministic fast path: if every success criterion links to >= 1 runnable check and all checks pass,
        # mark done immediately WITHOUT calling the LLM critic.
        if (
            plan.success_criteria
            and check_results
            and not unlinked_criteria
            and all(cr.passed and not cr.unverified for cr in check_results)
        ):
            draft = VerificationResult(
                passed=True,
                summary=(
                    f"All {len(check_results)} executable check(s) passed across all "
                    f"{len(plan.success_criteria)} linked success criteria (LLM critic skipped)."
                ),
            )
            reconciled = self._reconcile_verdict(plan, draft, check_results)
            self.router._emit_audit(
                {
                    "event": "critic_skipped",
                    "reason": "all_linked_checks_passed",
                    "checks_passed": len(check_results),
                    "criteria_count": len(plan.success_criteria),
                }
            )
            return reconciled, 0

        # Call the LLM critic ONLY for criteria that have no runnable check (or when checks are absent)
        criteria_to_judge = unlinked_criteria if unlinked_criteria else plan.success_criteria
        file_list = collect_workspace_file_list(workspace_root, files_changed)
        criteria_block = "\n".join(f"- {c}" for c in criteria_to_judge)
        compact_checks = [
            {
                "criterion": cr.criterion,
                "command": cr.command,
                "passed": cr.passed,
                "exit_code": cr.exit_code,
                **({"failure_reason": cr.failure_reason} if cr.failure_reason else {}),
                **({"output": cr.output_preview[:300]} if cr.output_preview else {}),
            }
            for cr in check_results
        ]
        checks_block = (
            json.dumps(compact_checks, separators=(",", ":"))
            if compact_checks
            else "(none executed)"
        )
        user_content = (
            f"Original User Prompt (Immutable Ground Truth):\n{task_prompt}\n\n"
            f"Locked Plan Goal:\n{plan.goal}\n\n"
            f"Criteria Requiring Review:\n{criteria_block}\n\n"
            f"Executed Runnable Checks:\n{checks_block}\n\n"
            f"{file_list}\n\n"
            "Judge strictly against the Original User Prompt above. Return VerificationResult JSON."
        )
        messages = [
            {"role": "system", "content": _VERIFIER_SYSTEM},
            {"role": "user", "content": user_content},
        ]
        prompt_chars = sum(len(str(m.get("content", ""))) for m in messages)
        result, resp = self.router.chat_structured("critic", messages, VerificationResult, temperature=0.0)
        self.router._emit_audit(
            {
                "event": "critic_call",
                "model": resp.model,
                "prompt_chars": prompt_chars,
                "prompt_tokens": resp.prompt_tokens,
                "completion_tokens": resp.completion_tokens,
                "total_tokens": resp.total_tokens,
                "latency_ms": resp.latency_ms,
                "load_duration_ms": resp.load_duration_ms,
                "unlinked_criteria_count": len(unlinked_criteria),
            }
        )
        reconciled = self._reconcile_verdict(plan, result, check_results)
        return reconciled, resp.total_tokens
