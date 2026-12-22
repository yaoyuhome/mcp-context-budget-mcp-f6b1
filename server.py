#!/usr/bin/env python3
"""Zero-dependency CLI and JSON-RPC 2.0 stdio MCP server for AI context-budget auditing.

Audits repository token budgets, flags context-window hotspots, and generates
prioritized file slices for AI coding workflows using only the Python 3.11+
standard library.
"""

from __future__ import annotations

import argparse
import dataclasses
import fnmatch
import json
import math
import os
import re
import sys
from pathlib import Path
from typing import Any, Iterable

__version__ = "0.1.0"
SERVER_NAME = "mcp-context-budget-mcp-f6b1"
PROTOCOL_VERSION = "2024-11-05"

DEFAULT_IGNORE_DIRS: frozenset[str] = frozenset(
    {
        ".git",
        ".hg",
        ".svn",
        "node_modules",
        "__pycache__",
        ".venv",
        "venv",
        "env",
        "dist",
        "build",
        ".next",
        ".nuxt",
        ".cache",
        "target",
        ".mypy_cache",
        ".pytest_cache",
        ".ruff_cache",
        ".tox",
        "coverage",
        ".idea",
        ".vscode",
        ".gradle",
        "vendor",
    }
)

LOCKFILE_NAMES: frozenset[str] = frozenset(
    {
        "package-lock.json",
        "yarn.lock",
        "pnpm-lock.yaml",
        "poetry.lock",
        "pipfile.lock",
        "cargo.lock",
        "composer.lock",
        "gemfile.lock",
        "go.sum",
        "uv.lock",
        "bun.lock",
        "bun.lockb",
        "flake.lock",
        "podfile.lock",
    }
)

SOURCE_EXTENSIONS: frozenset[str] = frozenset(
    {
        ".py",
        ".pyi",
        ".ts",
        ".tsx",
        ".js",
        ".jsx",
        ".mjs",
        ".cjs",
        ".go",
        ".rs",
        ".java",
        ".kt",
        ".kts",
        ".swift",
        ".c",
        ".h",
        ".cc",
        ".cpp",
        ".hpp",
        ".cs",
        ".rb",
        ".php",
        ".scala",
        ".dart",
        ".lua",
        ".sh",
        ".bash",
        ".zsh",
        ".sql",
        ".graphql",
        ".gql",
        ".proto",
        ".vue",
        ".svelte",
        ".html",
        ".css",
        ".scss",
        ".less",
    }
)

CONFIG_EXTENSIONS: frozenset[str] = frozenset(
    {
        ".toml",
        ".yaml",
        ".yml",
        ".ini",
        ".cfg",
        ".conf",
        ".env",
        ".properties",
        ".xml",
    }
)

CONFIG_NAMES: frozenset[str] = frozenset(
    {
        "pyproject.toml",
        "package.json",
        "tsconfig.json",
        "cargo.toml",
        "go.mod",
        "makefile",
        "dockerfile",
        "docker-compose.yml",
        "docker-compose.yaml",
        ".gitignore",
        "requirements.txt",
        "setup.py",
        "setup.cfg",
    }
)

DOCS_EXTENSIONS: frozenset[str] = frozenset({".md", ".mdx", ".rst", ".txt", ".adoc"})
DATA_EXTENSIONS: frozenset[str] = frozenset(
    {".json", ".jsonl", ".ndjson", ".csv", ".tsv", ".svg", ".log", ".har"}
)

ENTRYPOINT_STEMS: frozenset[str] = frozenset(
    {"main", "index", "app", "server", "cli", "init", "__init__", "mod", "lib"}
)

_TOKEN_RE = re.compile(
    r"[\u4e00-\u9fff\u3040-\u30ff\uac00-\ud7af]"
    r"|[A-Za-z_][A-Za-z0-9_]*"
    r"|[0-9]+"
    r"|[^\s\w]+"
)
_CJK_RE = re.compile(r"[\u4e00-\u9fff\u3040-\u30ff\uac00-\ud7af]")


@dataclasses.dataclass
class FileAudit:
    rel_path: str
    category: str
    extension: str
    bytes: int
    lines: int
    non_empty_lines: int
    max_line_length: int
    tokens: int
    budget_pct: float
    hotspot_reasons: list[str]

    def to_dict(self) -> dict[str, Any]:
        return dataclasses.asdict(self)


def estimate_tokens(text: str) -> int:
    """Estimate LLM token count using a fast, deterministic BPE-like heuristic.

    Handles ASCII identifiers/prose, CJK characters, numeric literals, symbol runs,
    and minified/high-entropy strings without external tokenizers.
    """
    if not text:
        return 0

    total = 0.0
    for match in _TOKEN_RE.finditer(text):
        tok = match.group(0)
        if len(tok) == 1 and _CJK_RE.match(tok):
            # Most modern BPE tokenizers encode common CJK chars in 1-2 tokens (~1.5 avg).
            total += 1.5
        elif tok[0].isdigit():
            # Digits typically split every 2-3 chars.
            total += math.ceil(len(tok) / 3.0)
        elif tok[0].isalpha() or tok[0] == "_":
            # Common words <= 6 chars are ~1 token; camelCase/snake_case/long ids split.
            if len(tok) <= 6:
                total += 1.0
            else:
                parts = [p for p in re.split(r"_|(?=[A-Z])", tok) if p]
                sub_total = sum(max(1.0, math.ceil(len(p) / 4.5)) for p in parts)
                total += max(sub_total, math.ceil(len(tok) / 5.0))
        else:
            # Punctuation/operator clusters split roughly every 2 chars.
            total += math.ceil(len(tok) / 2.0)

    # Newlines contribute modestly to token counts in structured code.
    newlines = text.count("\n")
    total += newlines * 0.25
    return max(1, int(math.ceil(total)))


def is_binary_bytes(sample: bytes) -> bool:
    """Return True if a byte sample looks like a binary file."""
    if not sample:
        return False
    if b"\x00" in sample:
        return True
    try:
        sample.decode("utf-8")
        return False
    except UnicodeDecodeError:
        # Allow a tiny fraction of replacement bytes only if mostly printable ASCII.
        non_text = sum(1 for b in sample if b < 9 or (13 < b < 32) or b == 127)
        return (non_text / len(sample)) > 0.15


def classify_file(rel_path: str) -> str:
    """Classify a repository file into a semantic context category."""
    p = Path(rel_path)
    name_lower = p.name.lower()
    ext = p.suffix.lower()
    parts_lower = [part.lower() for part in p.parts]

    if name_lower in LOCKFILE_NAMES or name_lower.endswith(".lock"):
        return "lockfile"

    if (
        ".min." in name_lower
        or ".bundle." in name_lower
        or name_lower.endswith(".snap")
        or name_lower.endswith(".pb.go")
        or name_lower.endswith("_pb2.py")
        or "generated" in parts_lower
        or "__snapshots__" in parts_lower
    ):
        return "generated"

    if (
        name_lower.startswith("test_")
        or name_lower.endswith("_test.py")
        or name_lower.endswith("_test.go")
        or ".test." in name_lower
        or ".spec." in name_lower
        or any(part in {"test", "tests", "__tests__", "spec", "specs"} for part in parts_lower[:-1])
    ):
        return "test"

    if name_lower in CONFIG_NAMES or ext in CONFIG_EXTENSIONS:
        return "config"

    if ext in DOCS_EXTENSIONS or name_lower.startswith("readme") or name_lower.startswith("license"):
        return "docs"

    if ext in SOURCE_EXTENSIONS:
        return "source"

    if ext in DATA_EXTENSIONS:
        return "data"

    return "other"


def _load_gitignore_patterns(root: Path) -> list[str]:
    gitignore = root / ".gitignore"
    if not gitignore.is_file():
        return []
    patterns: list[str] = []
    try:
        for raw in gitignore.read_text(encoding="utf-8", errors="ignore").splitlines():
            line = raw.strip()
            if not line or line.startswith("#") or line.startswith("!"):
                continue
            patterns.append(line.rstrip("/"))
    except OSError:
        return []
    return patterns


def _matches_any(rel_posix: str, name: str, patterns: Iterable[str]) -> bool:
    for pat in patterns:
        clean = pat.lstrip("/")
        if not clean:
            continue
        if "/" in clean:
            if fnmatch.fnmatch(rel_posix, clean) or rel_posix.startswith(clean + "/"):
                return True
        else:
            if fnmatch.fnmatch(name, clean) or fnmatch.fnmatch(rel_posix, f"*/{clean}"):
                return True
            # Match directory segments
            if any(fnmatch.fnmatch(part, clean) for part in rel_posix.split("/")[:-1]):
                return True
    return False


def _resolve_root(path_str: str) -> Path:
    root = Path(path_str).expanduser().resolve()
    if not root.exists():
        raise FileNotFoundError(f"Path does not exist: {path_str}")
    if not root.is_dir():
        raise NotADirectoryError(f"Path is not a directory: {path_str}")
    return root


def scan_repository(
    root_path: str | Path,
    *,
    budget: int = 128_000,
    hotspot_threshold_pct: float = 5.0,
    include: list[str] | None = None,
    exclude: list[str] | None = None,
    respect_gitignore: bool = True,
    max_file_bytes: int = 5 * 1024 * 1024,
) -> tuple[list[FileAudit], dict[str, int]]:
    """Scan a repository directory and compute per-file token audits."""
    root = _resolve_root(str(root_path))
    if budget <= 0:
        raise ValueError("budget must be a positive integer")

    gitignore_patterns = _load_gitignore_patterns(root) if respect_gitignore else []
    exclude_patterns = list(exclude or [])
    include_patterns = list(include or [])

    audits: list[FileAudit] = []
    skipped = {"binary": 0, "too_large": 0, "unreadable": 0, "ignored": 0}

    for dirpath, dirnames, filenames in os.walk(root):
        rel_dir = Path(dirpath).relative_to(root)
        kept_dirs: list[str] = []
        for d in sorted(dirnames):
            if d in DEFAULT_IGNORE_DIRS:
                skipped["ignored"] += 1
                continue
            rel_d_posix = (rel_dir / d).as_posix() if rel_dir != Path(".") else d
            if _matches_any(rel_d_posix, d, gitignore_patterns) or _matches_any(
                rel_d_posix, d, exclude_patterns
            ):
                skipped["ignored"] += 1
                continue
            kept_dirs.append(d)
        dirnames[:] = kept_dirs

        for fname in sorted(filenames):
            full_path = Path(dirpath) / fname
            if full_path.is_symlink():
                skipped["ignored"] += 1
                continue
            rel_posix = full_path.relative_to(root).as_posix()

            if _matches_any(rel_posix, fname, gitignore_patterns) or _matches_any(
                rel_posix, fname, exclude_patterns
            ):
                skipped["ignored"] += 1
                continue

            if include_patterns and not _matches_any(rel_posix, fname, include_patterns):
                continue

            try:
                size = full_path.stat().st_size
            except OSError:
                skipped["unreadable"] += 1
                continue

            if size > max_file_bytes:
                skipped["too_large"] += 1
                continue

            try:
                raw = full_path.read_bytes()
            except OSError:
                skipped["unreadable"] += 1
                continue

            if is_binary_bytes(raw[:8192]):
                skipped["binary"] += 1
                continue

            text = raw.decode("utf-8", errors="replace")
            lines_list = text.splitlines()
            line_count = len(lines_list)
            non_empty = sum(1 for ln in lines_list if ln.strip())
            max_line_len = max((len(ln) for ln in lines_list), default=0)
            tokens = estimate_tokens(text)
            budget_pct = round((tokens / budget) * 100.0, 2)
            category = classify_file(rel_posix)

            reasons: list[str] = []
            if budget_pct >= hotspot_threshold_pct or tokens >= 8_000:
                reasons.append("oversized_file")
            if max_line_len >= 500 and tokens >= 300:
                reasons.append("minified_or_long_lines")
            if category in {"lockfile", "generated"} and tokens >= 250:
                reasons.append("lockfile_or_generated")
            if category == "data" and tokens >= 2_000:
                reasons.append("data_bloat")

            audits.append(
                FileAudit(
                    rel_path=rel_posix,
                    category=category,
                    extension=full_path.suffix.lower() or "(none)",
                    bytes=size,
                    lines=line_count,
                    non_empty_lines=non_empty,
                    max_line_length=max_line_len,
                    tokens=tokens,
                    budget_pct=budget_pct,
                    hotspot_reasons=reasons,
                )
            )

    return audits, skipped


def audit_budget(
    root_path: str | Path = ".",
    *,
    budget: int = 128_000,
    top_n: int = 15,
    hotspot_threshold_pct: float = 5.0,
    include: list[str] | None = None,
    exclude: list[str] | None = None,
    respect_gitignore: bool = True,
) -> dict[str, Any]:
    """Audit repository token budget, directory/category shares, and hotspots."""
    root = _resolve_root(str(root_path))
    audits, skipped = scan_repository(
        root,
        budget=budget,
        hotspot_threshold_pct=hotspot_threshold_pct,
        include=include,
        exclude=exclude,
        respect_gitignore=respect_gitignore,
    )

    total_tokens = sum(f.tokens for f in audits)
    total_bytes = sum(f.bytes for f in audits)
    total_lines = sum(f.lines for f in audits)
    utilization_pct = round((total_tokens / budget) * 100.0, 2) if budget > 0 else 0.0

    by_category: dict[str, dict[str, Any]] = {}
    by_directory: dict[str, dict[str, Any]] = {}

    for item in audits:
        cat_bucket = by_category.setdefault(item.category, {"files": 0, "tokens": 0})
        cat_bucket["files"] += 1
        cat_bucket["tokens"] += item.tokens

        top_dir = item.rel_path.split("/", 1)[0] if "/" in item.rel_path else "."
        dir_bucket = by_directory.setdefault(top_dir, {"files": 0, "tokens": 0})
        dir_bucket["files"] += 1
        dir_bucket["tokens"] += item.tokens

    for bucket in by_category.values():
        bucket["share_pct"] = round((bucket["tokens"] / total_tokens) * 100.0, 2) if total_tokens else 0.0
    for bucket in by_directory.values():
        bucket["share_pct"] = round((bucket["tokens"] / total_tokens) * 100.0, 2) if total_tokens else 0.0

    sorted_files = sorted(audits, key=lambda x: (-x.tokens, x.rel_path))
    hotspots = [f for f in sorted_files if f.hotspot_reasons]

    recommendations: list[str] = []
    lock_gen_tokens = sum(
        f.tokens for f in audits if f.category in {"lockfile", "generated"}
    )
    if lock_gen_tokens > 0:
        recommendations.append(
            f"Exclude lockfiles/generated artifacts to immediately save ~{lock_gen_tokens:,} tokens."
        )
    minified_files = [f for f in hotspots if "minified_or_long_lines" in f.hotspot_reasons]
    if minified_files:
        recommendations.append(
            f"Inspect {len(minified_files)} file(s) with long/minified lines (>=500 chars) such as {minified_files[0].rel_path}."
        )
    if total_tokens > budget:
        over_by = total_tokens - budget
        recommendations.append(
            f"Repository exceeds the {budget:,}-token budget by {over_by:,} tokens; use generate_context_slice to pack a focused subset."
        )
    elif not recommendations:
        recommendations.append(
            f"Repository fits comfortably within the {budget:,}-token budget ({utilization_pct:.1f}% utilized)."
        )

    return {
        "root": str(root),
        "budget": budget,
        "summary": {
            "files_audited": len(audits),
            "total_tokens": total_tokens,
            "total_bytes": total_bytes,
            "total_lines": total_lines,
            "utilization_pct": utilization_pct,
            "remaining_tokens": max(0, budget - total_tokens),
            "over_budget": total_tokens > budget,
            "hotspot_count": len(hotspots),
            "skipped": skipped,
        },
        "by_category": dict(
            sorted(by_category.items(), key=lambda kv: (-kv[1]["tokens"], kv[0]))
        ),
        "by_directory": dict(
            sorted(by_directory.items(), key=lambda kv: (-kv[1]["tokens"], kv[0]))[:15]
        ),
        "top_files": [f.to_dict() for f in sorted_files[: max(1, top_n)]],
        "hotspots": [f.to_dict() for f in hotspots[: max(1, top_n)]],
        "recommendations": recommendations,
    }


def _score_file_for_slice(
    item: FileAudit,
    full_path: Path,
    *,
    focus_terms: list[str],
    strategy: str,
) -> tuple[float, list[str]]:
    """Compute a deterministic relevance/priority score for context slicing."""
    reasons: list[str] = []
    category_weights = {
        "balanced": {
            "source": 70.0,
            "config": 65.0,
            "docs": 50.0,
            "test": 35.0,
            "data": 20.0,
            "other": 25.0,
            "generated": 5.0,
            "lockfile": 1.0,
        },
        "code_first": {
            "source": 90.0,
            "config": 60.0,
            "test": 45.0,
            "docs": 30.0,
            "data": 15.0,
            "other": 20.0,
            "generated": 5.0,
            "lockfile": 1.0,
        },
        "focus_first": {
            "source": 55.0,
            "config": 50.0,
            "docs": 45.0,
            "test": 40.0,
            "data": 25.0,
            "other": 25.0,
            "generated": 5.0,
            "lockfile": 1.0,
        },
        "smallest_first": {
            "source": 65.0,
            "config": 60.0,
            "docs": 50.0,
            "test": 40.0,
            "data": 20.0,
            "other": 25.0,
            "generated": 5.0,
            "lockfile": 1.0,
        },
    }
    weights = category_weights.get(strategy, category_weights["balanced"])
    score = weights.get(item.category, 25.0)
    reasons.append(f"category:{item.category}")

    p = Path(item.rel_path)
    if p.stem.lower() in ENTRYPOINT_STEMS or p.name.lower() in {"readme.md", "pyproject.toml", "package.json"}:
        score += 18.0
        reasons.append("entrypoint_or_manifest")

    # Shallow files are often architectural anchors.
    depth = len(p.parts) - 1
    score += max(0.0, 8.0 - depth * 2.0)

    if focus_terms:
        rel_lower = item.rel_path.lower()
        path_hits = sum(1 for term in focus_terms if term in rel_lower)
        if path_hits:
            boost = 65.0 * path_hits if strategy == "focus_first" else 45.0 * path_hits
            score += boost
            reasons.append(f"path_focus_hits:{path_hits}")

        try:
            content_lower = full_path.read_text(encoding="utf-8", errors="ignore").lower()
        except OSError:
            content_lower = ""
        content_hits = sum(1 for term in focus_terms if term in content_lower)
        if content_hits:
            boost = 35.0 * content_hits if strategy == "focus_first" else 22.0 * content_hits
            score += boost
            reasons.append(f"content_focus_hits:{content_hits}")

    if "minified_or_long_lines" in item.hotspot_reasons:
        score -= 35.0
        reasons.append("penalty:minified")
    if "lockfile_or_generated" in item.hotspot_reasons:
        score -= 40.0
        reasons.append("penalty:lockfile_or_generated")

    if strategy == "smallest_first":
        score -= math.log1p(item.tokens) * 8.0
    else:
        # Mild size penalty so one huge file doesn't crowd out smaller focused files.
        score -= math.log1p(item.tokens) * 2.0

    return round(score, 2), reasons


def generate_slice(
    root_path: str | Path = ".",
    *,
    budget: int = 32_000,
    focus_terms: list[str] | None = None,
    strategy: str = "balanced",
    include_tests: bool = False,
    include_lockfiles: bool = False,
    include: list[str] | None = None,
    exclude: list[str] | None = None,
    respect_gitignore: bool = True,
    emit_content: bool = False,
) -> dict[str, Any]:
    """Generate a prioritized file slice that fits within a target token budget."""
    valid_strategies = {"balanced", "code_first", "focus_first", "smallest_first"}
    if strategy not in valid_strategies:
        raise ValueError(f"strategy must be one of {sorted(valid_strategies)}")
    if budget <= 0:
        raise ValueError("budget must be a positive integer")

    root = _resolve_root(str(root_path))
    audits, skipped = scan_repository(
        root,
        budget=budget,
        include=include,
        exclude=exclude,
        respect_gitignore=respect_gitignore,
    )

    normalized_terms = [t.strip().lower() for t in (focus_terms or []) if t.strip()]
    candidates: list[tuple[float, list[str], FileAudit]] = []
    filtered_out: list[dict[str, Any]] = []

    for item in audits:
        if not include_lockfiles and item.category in {"lockfile", "generated"}:
            filtered_out.append(
                {"rel_path": item.rel_path, "tokens": item.tokens, "reason": f"excluded:{item.category}"}
            )
            continue
        if not include_tests and item.category == "test" and not any(
            t in item.rel_path.lower() for t in normalized_terms
        ):
            filtered_out.append(
                {"rel_path": item.rel_path, "tokens": item.tokens, "reason": "excluded:test"}
            )
            continue

        score, reasons = _score_file_for_slice(
            item,
            root / item.rel_path,
            focus_terms=normalized_terms,
            strategy=strategy,
        )
        candidates.append((score, reasons, item))

    candidates.sort(key=lambda entry: (-entry[0], entry[2].tokens, entry[2].rel_path))

    selected: list[dict[str, Any]] = []
    omitted: list[dict[str, Any]] = []
    used_tokens = 0

    for score, reasons, item in candidates:
        if used_tokens + item.tokens <= budget:
            entry: dict[str, Any] = {
                "rel_path": item.rel_path,
                "category": item.category,
                "tokens": item.tokens,
                "lines": item.lines,
                "score": score,
                "reasons": reasons,
            }
            if emit_content:
                try:
                    entry["content"] = (root / item.rel_path).read_text(
                        encoding="utf-8", errors="replace"
                    )
                except OSError:
                    entry["content"] = ""
            selected.append(entry)
            used_tokens += item.tokens
        else:
            omitted.append(
                {
                    "rel_path": item.rel_path,
                    "category": item.category,
                    "tokens": item.tokens,
                    "score": score,
                    "reason": "over_remaining_budget",
                }
            )

    return {
        "root": str(root),
        "budget": budget,
        "strategy": strategy,
        "focus_terms": normalized_terms,
        "summary": {
            "selected_files": len(selected),
            "omitted_files": len(omitted),
            "filtered_out_files": len(filtered_out),
            "used_tokens": used_tokens,
            "remaining_tokens": max(0, budget - used_tokens),
            "utilization_pct": round((used_tokens / budget) * 100.0, 2),
            "skipped": skipped,
        },
        "selected": selected,
        "omitted_top": omitted[:10],
        "filtered_out_count": len(filtered_out),
    }


def inspect_file(
    file_path: str | Path,
    *,
    chunk_lines: int = 100,
    budget: int = 128_000,
) -> dict[str, Any]:
    """Inspect token distribution, line statistics, and hotspots for a single file."""
    if chunk_lines <= 0:
        raise ValueError("chunk_lines must be a positive integer")
    if budget <= 0:
        raise ValueError("budget must be a positive integer")

    target = Path(file_path).expanduser().resolve()
    if not target.exists():
        raise FileNotFoundError(f"File does not exist: {file_path}")
    if not target.is_file():
        raise IsADirectoryError(f"Path is not a file: {file_path}")

    raw = target.read_bytes()
    if is_binary_bytes(raw[:8192]):
        raise ValueError(f"File appears to be binary: {file_path}")

    text = raw.decode("utf-8", errors="replace")
    lines = text.splitlines()
    total_tokens = estimate_tokens(text)

    chunks: list[dict[str, Any]] = []
    for start in range(0, len(lines), chunk_lines):
        end = min(len(lines), start + chunk_lines)
        chunk_text = "\n".join(lines[start:end])
        chunk_tokens = estimate_tokens(chunk_text) if chunk_text else 0
        max_len = max((len(ln) for ln in lines[start:end]), default=0)
        chunks.append(
            {
                "start_line": start + 1,
                "end_line": end,
                "tokens": chunk_tokens,
                "max_line_length": max_len,
            }
        )

    long_lines = [
        {"line": idx + 1, "length": len(ln)}
        for idx, ln in enumerate(lines)
        if len(ln) >= 200
    ]
    long_lines.sort(key=lambda item: (-item["length"], item["line"]))

    return {
        "file": str(target),
        "category": classify_file(target.name),
        "bytes": len(raw),
        "lines": len(lines),
        "tokens": total_tokens,
        "budget_pct": round((total_tokens / budget) * 100.0, 2),
        "avg_tokens_per_line": round(total_tokens / len(lines), 2) if lines else 0.0,
        "long_lines_top": long_lines[:10],
        "chunks": chunks,
    }


# ---------------------------------------------------------------------------
# MCP JSON-RPC 2.0 Server Implementation (stdio)
# ---------------------------------------------------------------------------

MCP_TOOLS: list[dict[str, Any]] = [
    {
        "name": "audit_context_budget",
        "description": (
            "Audit a repository's estimated LLM token budget, directory/category shares, "
            "and context-window hotspots (oversized files, minified lines, lockfile/data bloat)."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "path": {
                    "type": "string",
                    "description": "Repository directory path to audit (default: '.').",
                    "default": ".",
                },
                "budget": {
                    "type": "integer",
                    "description": "Target context-window token budget (default: 128000).",
                    "default": 128000,
                    "minimum": 1,
                },
                "top_n": {
                    "type": "integer",
                    "description": "Maximum number of top files/hotspots to return (default: 15).",
                    "default": 15,
                    "minimum": 1,
                },
                "hotspot_threshold_pct": {
                    "type": "number",
                    "description": "Flag files consuming at least this % of the budget (default: 5.0).",
                    "default": 5.0,
                },
                "include": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": "Optional glob patterns to include.",
                },
                "exclude": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": "Optional glob patterns to exclude.",
                },
                "respect_gitignore": {
                    "type": "boolean",
                    "description": "Whether to honor .gitignore rules (default: true).",
                    "default": True,
                },
            },
            "additionalProperties": False,
        },
    },
    {
        "name": "generate_context_slice",
        "description": (
            "Generate a prioritized file slice that fits within a target token budget "
            "for AI coding, optionally focusing on specific keywords, paths, or symbols."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "path": {
                    "type": "string",
                    "description": "Repository directory path (default: '.').",
                    "default": ".",
                },
                "budget": {
                    "type": "integer",
                    "description": "Maximum token budget for the slice (default: 32000).",
                    "default": 32000,
                    "minimum": 1,
                },
                "focus_terms": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": "Keywords, filenames, or symbols to prioritize.",
                },
                "strategy": {
                    "type": "string",
                    "enum": ["balanced", "code_first", "focus_first", "smallest_first"],
                    "description": "Prioritization strategy (default: 'balanced').",
                    "default": "balanced",
                },
                "include_tests": {
                    "type": "boolean",
                    "description": "Include test files even when not matched by focus_terms (default: false).",
                    "default": False,
                },
                "include_lockfiles": {
                    "type": "boolean",
                    "description": "Include lockfiles and generated files (default: false).",
                    "default": False,
                },
                "emit_content": {
                    "type": "boolean",
                    "description": "Include raw file contents in the response (default: false).",
                    "default": False,
                },
            },
            "additionalProperties": False,
        },
    },
    {
        "name": "inspect_file_tokens",
        "description": (
            "Inspect token count, line density, long-line hotspots, and per-chunk token "
            "distribution for a single file."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "path": {
                    "type": "string",
                    "description": "Path to the file to inspect.",
                },
                "chunk_lines": {
                    "type": "integer",
                    "description": "Number of lines per chunk breakdown (default: 100).",
                    "default": 100,
                    "minimum": 1,
                },
                "budget": {
                    "type": "integer",
                    "description": "Reference context-window budget for percentage calculation (default: 128000).",
                    "default": 128000,
                    "minimum": 1,
                },
            },
            "required": ["path"],
            "additionalProperties": False,
        },
    },
]


def _jsonrpc_result(req_id: Any, result: dict[str, Any]) -> dict[str, Any]:
    return {"jsonrpc": "2.0", "id": req_id, "result": result}


def _jsonrpc_error(req_id: Any, code: int, message: str, data: Any = None) -> dict[str, Any]:
    err: dict[str, Any] = {"code": code, "message": message}
    if data is not None:
        err["data"] = data
    return {"jsonrpc": "2.0", "id": req_id, "error": err}


def _call_mcp_tool(name: str, arguments: dict[str, Any]) -> dict[str, Any]:
    if not isinstance(arguments, dict):
        raise ValueError("Tool arguments must be a JSON object")

    if name == "audit_context_budget":
        data = audit_budget(
            root_path=arguments.get("path", "."),
            budget=int(arguments.get("budget", 128_000)),
            top_n=int(arguments.get("top_n", 15)),
            hotspot_threshold_pct=float(arguments.get("hotspot_threshold_pct", 5.0)),
            include=arguments.get("include"),
            exclude=arguments.get("exclude"),
            respect_gitignore=bool(arguments.get("respect_gitignore", True)),
        )
        return data

    if name == "generate_context_slice":
        data = generate_slice(
            root_path=arguments.get("path", "."),
            budget=int(arguments.get("budget", 32_000)),
            focus_terms=arguments.get("focus_terms"),
            strategy=str(arguments.get("strategy", "balanced")),
            include_tests=bool(arguments.get("include_tests", False)),
            include_lockfiles=bool(arguments.get("include_lockfiles", False)),
            emit_content=bool(arguments.get("emit_content", False)),
        )
        return data

    if name == "inspect_file_tokens":
        if "path" not in arguments or not arguments["path"]:
            raise ValueError("Missing required argument: path")
        data = inspect_file(
            file_path=str(arguments["path"]),
            chunk_lines=int(arguments.get("chunk_lines", 100)),
            budget=int(arguments.get("budget", 128_000)),
        )
        return data

    raise KeyError(f"Unknown tool: {name}")


def handle_jsonrpc_message(message: Any) -> dict[str, Any] | None:
    """Process a single JSON-RPC 2.0 request or notification."""
    if not isinstance(message, dict) or message.get("jsonrpc") != "2.0":
        return _jsonrpc_error(None, -32600, "Invalid Request: expected JSON-RPC 2.0 object")

    method = message.get("method")
    req_id = message.get("id")
    params = message.get("params") or {}

    if not isinstance(method, str):
        return _jsonrpc_error(req_id, -32600, "Invalid Request: missing string 'method'")

    # Notifications have no 'id' and expect no response.
    is_notification = "id" not in message

    if method == "notifications/initialized" or (is_notification and method.startswith("notifications/")):
        return None

    if method == "initialize":
        client_version = params.get("protocolVersion") if isinstance(params, dict) else None
        result = {
            "protocolVersion": client_version or PROTOCOL_VERSION,
            "capabilities": {"tools": {}},
            "serverInfo": {"name": SERVER_NAME, "version": __version__},
        }
        return None if is_notification else _jsonrpc_result(req_id, result)

    if method == "ping":
        return None if is_notification else _jsonrpc_result(req_id, {})

    if method == "tools/list":
        return None if is_notification else _jsonrpc_result(req_id, {"tools": MCP_TOOLS})

    if method == "tools/call":
        if not isinstance(params, dict) or not isinstance(params.get("name"), str):
            return _jsonrpc_error(req_id, -32602, "Invalid params: 'name' string is required")
        tool_name = params["name"]
        tool_args = params.get("arguments") or {}
        try:
            payload = _call_mcp_tool(tool_name, tool_args)
            result = {
                "content": [
                    {"type": "text", "text": json.dumps(payload, ensure_ascii=False, indent=2)}
                ],
                "isError": False,
            }
        except KeyError as exc:
            return _jsonrpc_error(req_id, -32602, str(exc))
        except Exception as exc:  # noqa: BLE001
            result = {
                "content": [
                    {"type": "text", "text": json.dumps({"error": str(exc)}, ensure_ascii=False)}
                ],
                "isError": True,
            }
        return None if is_notification else _jsonrpc_result(req_id, result)

    if is_notification:
        return None
    return _jsonrpc_error(req_id, -32601, f"Method not found: {method}")


def _read_stdio_message(stream: Any) -> tuple[dict[str, Any] | None, str]:
    """Read one JSON-RPC message from stdin (supports NDJSON and Content-Length framing)."""
    while True:
        raw_line = stream.readline()
        if not raw_line:
            return None, "ndjson"
        if isinstance(raw_line, bytes):
            line = raw_line.decode("utf-8", errors="replace")
        else:
            line = raw_line
        stripped = line.strip()
        if not stripped:
            continue

        if stripped.lower().startswith("content-length:"):
            length = int(stripped.split(":", 1)[1].strip())
            # Drain remaining header lines until blank line
            while True:
                hdr = stream.readline()
                if not hdr:
                    break
                hdr_str = hdr.decode("utf-8", errors="replace") if isinstance(hdr, bytes) else hdr
                if hdr_str.strip() == "":
                    break
            body = stream.read(length)
            body_str = body.decode("utf-8", errors="replace") if isinstance(body, bytes) else body
            return json.loads(body_str), "lsp"

        return json.loads(stripped), "ndjson"


def _write_stdio_message(stream: Any, payload: dict[str, Any], framing: str) -> None:
    encoded = json.dumps(payload, ensure_ascii=False, separators=(",", ":"))
    if framing == "lsp":
        body = encoded.encode("utf-8")
        header = f"Content-Length: {len(body)}\r\n\r\n".encode("ascii")
        stream.write(header + body)
    else:
        stream.write((encoded + "\n").encode("utf-8"))
    stream.flush()


def run_mcp_stdio() -> int:
    """Run the JSON-RPC 2.0 MCP server over stdin/stdout."""
    in_stream = sys.stdin.buffer
    out_stream = sys.stdout.buffer

    while True:
        try:
            message, framing = _read_stdio_message(in_stream)
        except json.JSONDecodeError as exc:
            _write_stdio_message(
                out_stream, _jsonrpc_error(None, -32700, f"Parse error: {exc}"), "ndjson"
            )
            continue
        except ValueError as exc:
            _write_stdio_message(
                out_stream, _jsonrpc_error(None, -32700, f"Invalid framing: {exc}"), "ndjson"
            )
            continue

        if message is None:
            return 0

        response = handle_jsonrpc_message(message)
        if response is not None:
            _write_stdio_message(out_stream, response, framing)


# ---------------------------------------------------------------------------
# CLI Formatting & Entrypoint
# ---------------------------------------------------------------------------


def _format_audit_report(report: dict[str, Any]) -> str:
    s = report["summary"]
    lines = [
        f"Context Budget Audit: {report['root']}",
        f"Budget: {report['budget']:,} tokens | Used: {s['total_tokens']:,} ({s['utilization_pct']:.1f}%) | "
        f"Files: {s['files_audited']} | Hotspots: {s['hotspot_count']}",
        "",
        "Top Files by Estimated Tokens:",
    ]
    for item in report["top_files"]:
        flags = f" [{', '.join(item['hotspot_reasons'])}]" if item["hotspot_reasons"] else ""
        lines.append(
            f"  {item['tokens']:>9,} tok ({item['budget_pct']:>5.1f}%)  {item['category']:<10}  {item['rel_path']}{flags}"
        )

    if report["recommendations"]:
        lines.append("")
        lines.append("Recommendations:")
        for rec in report["recommendations"]:
            lines.append(f"  - {rec}")
    return "\n".join(lines)


def _format_slice_report(report: dict[str, Any]) -> str:
    s = report["summary"]
    lines = [
        f"Prioritized Context Slice ({report['strategy']}): {report['root']}",
        f"Budget: {report['budget']:,} tokens | Packed: {s['used_tokens']:,} ({s['utilization_pct']:.1f}%) | "
        f"Selected: {s['selected_files']} | Omitted: {s['omitted_files']}",
        "",
        "Selected Files:",
    ]
    for item in report["selected"]:
        lines.append(
            f"  {item['tokens']:>9,} tok  score={item['score']:>6.1f}  {item['category']:<8}  {item['rel_path']}"
        )
    return "\n".join(lines)


def _format_inspect_report(report: dict[str, Any]) -> str:
    lines = [
        f"File Token Inspection: {report['file']}",
        f"Category: {report['category']} | Bytes: {report['bytes']:,} | Lines: {report['lines']:,} | "
        f"Tokens: {report['tokens']:,} ({report['budget_pct']:.2f}% of budget)",
        "",
        "Chunk Breakdown:",
    ]
    for chunk in report["chunks"]:
        lines.append(
            f"  L{chunk['start_line']:<5}-L{chunk['end_line']:<5}  {chunk['tokens']:>8,} tok  "
            f"max_line={chunk['max_line_length']}"
        )
    return "\n".join(lines)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="mcp-context-budget",
        description=(
            "Zero-dependency CLI and JSON-RPC 2.0 stdio MCP server that audits repository "
            "token budgets, flags context-window hotspots, and generates prioritized file slices."
        ),
    )
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")

    subparsers = parser.add_subparsers(dest="command")

    # audit
    p_audit = subparsers.add_parser("audit", help="Audit repository token budget and hotspots.")
    p_audit.add_argument("path", nargs="?", default=".", help="Repository directory (default: '.').")
    p_audit.add_argument("--budget", type=int, default=128_000, help="Target token budget (default: 128000).")
    p_audit.add_argument("--top", type=int, default=15, help="Number of top files to show (default: 15).")
    p_audit.add_argument(
        "--hotspot-pct",
        type=float,
        default=5.0,
        help="Budget percentage threshold for oversized file hotspot (default: 5.0).",
    )
    p_audit.add_argument("--include", action="append", help="Glob pattern to include (repeatable).")
    p_audit.add_argument("--exclude", action="append", help="Glob pattern to exclude (repeatable).")
    p_audit.add_argument("--no-gitignore", action="store_true", help="Do not apply .gitignore patterns.")
    p_audit.add_argument("--json", action="store_true", dest="as_json", help="Output JSON.")

    # slice
    p_slice = subparsers.add_parser("slice", help="Generate a prioritized file slice within a token budget.")
    p_slice.add_argument("path", nargs="?", default=".", help="Repository directory (default: '.').")
    p_slice.add_argument("--budget", type=int, default=32_000, help="Target slice token budget (default: 32000).")
    p_slice.add_argument("--focus", action="append", help="Focus keyword/path/symbol (repeatable).")
    p_slice.add_argument(
        "--strategy",
        choices=["balanced", "code_first", "focus_first", "smallest_first"],
        default="balanced",
        help="Prioritization strategy (default: balanced).",
    )
    p_slice.add_argument("--include-tests", action="store_true", help="Include test files by default.")
    p_slice.add_argument("--include-lockfiles", action="store_true", help="Include lockfiles/generated files.")
    p_slice.add_argument("--emit-content", action="store_true", help="Embed file contents in JSON output.")
    p_slice.add_argument("--json", action="store_true", dest="as_json", help="Output JSON.")

    # inspect
    p_inspect = subparsers.add_parser("inspect", help="Inspect token distribution for a single file.")
    p_inspect.add_argument("path", help="File path to inspect.")
    p_inspect.add_argument("--chunk-lines", type=int, default=100, help="Lines per chunk (default: 100).")
    p_inspect.add_argument("--budget", type=int, default=128_000, help="Reference token budget (default: 128000).")
    p_inspect.add_argument("--json", action="store_true", dest="as_json", help="Output JSON.")

    # mcp
    subparsers.add_parser("mcp", help="Start the JSON-RPC 2.0 MCP server over stdio.")

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.command == "mcp":
        return run_mcp_stdio()

    if args.command is None:
        parser.print_help()
        return 0

    try:
        if args.command == "audit":
            result = audit_budget(
                args.path,
                budget=args.budget,
                top_n=args.top,
                hotspot_threshold_pct=args.hotspot_pct,
                include=args.include,
                exclude=args.exclude,
                respect_gitignore=not args.no_gitignore,
            )
            print(json.dumps(result, ensure_ascii=False, indent=2) if args.as_json else _format_audit_report(result))
            return 0

        if args.command == "slice":
            result = generate_slice(
                args.path,
                budget=args.budget,
                focus_terms=args.focus,
                strategy=args.strategy,
                include_tests=args.include_tests,
                include_lockfiles=args.include_lockfiles,
                emit_content=args.emit_content,
            )
            print(json.dumps(result, ensure_ascii=False, indent=2) if args.as_json else _format_slice_report(result))
            return 0

        if args.command == "inspect":
            result = inspect_file(
                args.path,
                chunk_lines=args.chunk_lines,
                budget=args.budget,
            )
            print(json.dumps(result, ensure_ascii=False, indent=2) if args.as_json else _format_inspect_report(result))
            return 0
    except Exception as exc:  # noqa: BLE001
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
