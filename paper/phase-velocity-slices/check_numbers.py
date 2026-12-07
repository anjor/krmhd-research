"""Tie every number and every labelled equation of P1 to its source.

The lab's rule (lab/handbook.md, papers): every number in the paper ties to a
run ID, a config or a script, and every equation to the script that checks it.
This script holds no ties itself. They are the rows of ``check_numbers_rows.yaml``
next to it:

* A number row names the tex file, a context string that must occur in that
  file and contain the printed value, the value as printed, and its source:
  a JSON output file and key path, a YAML config and key, a script and a regex
  on its stdout, a text output file and a regex, or a row of docs/run_log.md.
  The source is read fresh, an optional ``expr`` turns it into the printed
  quantity (for example a ratio into per cent), and the result is compared
  with the printed value at the printed precision.
* An equation row names a labelled equation and the derivation script(s) that
  check it. Each script is run and must exit 0.
* The coverage pass extracts every number from the prose, tables and captions
  of the files that main.tex inputs, and FAILs each one that no row covers and
  no exemption in the rows file names.

On a FAIL the source is the evidence. Fix a row only when the row is wrong
(wrong key, wrong rounding); never change a source to match the paper.

Usage, from the repository root::

    uv run python paper/phase-velocity-slices/check_numbers.py            # everything
    uv run python paper/phase-velocity-slices/check_numbers.py --no-equations
    uv run python paper/phase-velocity-slices/check_numbers.py --json out.json

Exit status 1 if any row FAILs.
"""

from __future__ import annotations

import argparse
import json
import math
import re
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from decimal import Decimal
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import yaml

PAPER = Path(__file__).resolve().parent
REPO = PAPER.parents[1]
ROWS_FILE = PAPER / "check_numbers_rows.yaml"


# ---------------------------------------------------------------------------
# Printed numbers
# ---------------------------------------------------------------------------

# One number as printed in TeX: an optional sign, a decimal mantissa and an
# optional power of ten ("1.5\times10^{-5}"), or a bare power of ten
# ("10^{-3}"). A grid size "64^3" is a number 64 followed by "^3".
_SCI = r"(?:\\times\s*10\^\{?\s*[-−]?\d+\s*\}?)"
NUMBER_RE = re.compile(
    r"(?P<sign>[-+−])?"
    r"(?:10\^\{\s*(?P<pow>[-−]?\d+)\s*\}"
    r"|(?P<mant>\d+(?:\.\d+)?|\.\d+)(?P<sci>" + _SCI + r")?)"
)


@dataclass(frozen=True)
class Printed:
    """A number as printed: its value and half a unit of its last digit."""

    text: str
    value: float
    tol: float

    @property
    def decimal(self) -> Decimal:
        """The printed value as a Decimal, for exact matching of tokens."""
        return Decimal(repr(self.value))


def parse_printed(text: str) -> Printed:
    """Parse a printed number such as ``0.437``, ``-9``, ``1.5\\times10^{-5}``.

    The precision is that of the mantissa: ``0.40`` has tolerance 0.005 and
    ``1.5\\times10^{-5}`` has tolerance 0.05e-5. A bare power of ten
    (``10^{-3}``) is exact to its exponent and gets a tolerance of 0.5 of it.
    """
    s = str(text).strip().replace("$", "").replace("\\%", "").replace("%", "")
    s = s.replace("\\,", "").replace("{", "{").strip()
    s = s.replace("−", "-")
    m = NUMBER_RE.fullmatch(s)
    if not m:
        # Plain Python forms are allowed in rows: 1.5e-5.
        try:
            v = float(s)
        except ValueError as exc:
            raise ValueError(f"cannot parse printed number {text!r}") from exc
        mant, _, exp = s.lower().partition("e")
        dec = len(mant.split(".")[1]) if "." in mant else 0
        scale = 10.0 ** int(exp) if exp else 1.0
        return Printed(str(text), v, 0.5 * 10.0 ** (-dec) * scale)
    sign = -1.0 if m.group("sign") in ("-", "−") else 1.0
    if m.group("pow") is not None:
        e = int(m.group("pow").replace("−", "-"))
        return Printed(str(text), sign * 10.0**e, 0.5 * 10.0**e)
    mant = m.group("mant")
    dec = len(mant.split(".")[1]) if "." in mant else 0
    scale = 1.0
    if m.group("sci"):
        e = int(re.search(r"[-−]?\d+", m.group("sci").split("10^")[1]).group().replace("−", "-"))
        scale = 10.0**e
    return Printed(str(text), sign * float(mant) * scale, 0.5 * 10.0 ** (-dec) * scale)


def split_values(value: Any) -> list[str]:
    """Turn a row's ``value`` into a list of printed numbers.

    A list is taken as is. A string with ``--`` (a TeX range such as
    ``1.92--2.15``) is split into its two ends.
    """
    if isinstance(value, list):
        return [str(v) for v in value]
    s = str(value)
    if "--" in s:
        return [p for p in (x.strip() for x in s.split("--")) if p]
    return [s]


# ---------------------------------------------------------------------------
# Sources
# ---------------------------------------------------------------------------


class SourceError(Exception):
    """A source that cannot be read: missing file, key or regex match."""


_json_cache: dict[Path, Any] = {}
_yaml_cache: dict[Path, Any] = {}
_stdout_cache: dict[str, str] = {}


def resolve_path(p: str, aliases: dict[str, str], runs: dict[str, str] | None = None) -> Path:
    """Resolve a file alias or a path relative to the paper or the repo.

    ``{alias}`` in a path is replaced by the run ID of that alias, so that
    ``data/{b1m32}/h1_analysis.json`` names a run's own output.
    """
    p = aliases.get(p, p)
    if runs and "{" in p:
        p = p.format(**runs)
    for base in (PAPER, REPO):
        cand = (base / p).resolve()
        if cand.exists():
            return cand
    raise SourceError(f"source missing: {p}")


def get_key(obj: Any, key: str | list, runs: dict[str, str]) -> Any:
    """Follow a key path into nested JSON/YAML data.

    ``key`` is a list of parts, or a string split on ``.``. ``{alias}`` is
    replaced by the run ID of that alias. A part ``[3]`` indexes a list,
    ``[name=value]`` picks the first dict in a list whose ``name`` is ``value``.
    """
    if isinstance(key, str):
        key = key.format(**runs)
        parts: list[str] = []
        for tok in re.findall(r"\[[^\]]*\]|[^.\[\]]+", key):
            parts.append(tok)
    else:
        parts = [str(k).format(**runs) for k in key]
    cur = obj
    for part in parts:
        if part.startswith("[") and part.endswith("]"):
            inner = part[1:-1]
            if "=" in inner:
                k, v = inner.split("=", 1)
                hits = [x for x in cur if isinstance(x, dict) and str(x.get(k)) == v]
                if not hits:
                    raise SourceError(f"no item with {k}={v}")
                cur = hits[0]
            else:
                cur = cur[int(inner)]
        else:
            if isinstance(cur, dict) and part in cur:
                cur = cur[part]
            elif isinstance(cur, list) and re.fullmatch(r"-?\d+", part):
                cur = cur[int(part)]
            else:
                raise SourceError(f"key {part!r} not found")
    return cur


def run_stdout(cmd: str, timeout: float = 1800) -> str:
    """Run a command from the repo root once and cache its stdout."""
    if cmd not in _stdout_cache:
        proc = subprocess.run(
            cmd, shell=True, cwd=REPO, capture_output=True, text=True, timeout=timeout
        )
        if proc.returncode != 0:
            raise SourceError(f"command failed ({proc.returncode}): {cmd}: {proc.stderr[-300:]}")
        _stdout_cache[cmd] = proc.stdout
    return _stdout_cache[cmd]


def regex_values(text: str, pattern: str, where: str) -> Any:
    """Return the groups of the first match of ``pattern`` in ``text``."""
    m = re.search(pattern, text, flags=re.M)
    if not m:
        raise SourceError(f"pattern not found in {where}: {pattern}")
    groups = m.groups() or (m.group(0),)
    vals = [float(g) for g in groups]
    return vals[0] if len(vals) == 1 else vals


RUN_LOGS = ("docs/run_log.md", "studies/*/runs.md")
ACCEPTANCE = ("paper/phase-velocity-slices/configs/h1_acceptance.yaml", "studies/*/acceptance.yaml")


def runlog_row(run_id: str, column: str) -> str:
    """Return one cell of the row of ``run_id`` in docs/run_log.md or a study's runs.md."""
    for pattern in RUN_LOGS:
        for log in sorted(REPO.glob(pattern)):
            header: list[str] | None = None
            for line in log.read_text().splitlines():
                if not line.startswith("|"):
                    header = None
                    continue
                cells = [c.strip() for c in line.strip().strip("|").split("|")]
                if header is None:
                    header = [c.lower() for c in cells]
                    continue
                if set(line.replace("|", "").strip()) <= set("-: "):
                    continue
                if cells and cells[0] == run_id:
                    if column.lower() not in header:
                        raise SourceError(f"{log.relative_to(REPO)} has no column {column!r}")
                    return cells[header.index(column.lower())]
    raise SourceError(f"run {run_id} not in docs/run_log.md or studies/*/runs.md")


def has_acceptance(run_id: str) -> bool:
    """Whether the PI's gate decisions name this run."""
    return any(run_id in f.read_text() for pat in ACCEPTANCE for f in REPO.glob(pat))


def read_source(spec: dict, ctx: "Context") -> Any:
    """Read one source fresh and return its value(s)."""
    if "json" in spec:
        path = resolve_path(spec["json"], ctx.files, ctx.runs)
        if path not in _json_cache:
            _json_cache[path] = json.loads(path.read_text())
        return get_key(_json_cache[path], spec["key"], ctx.runs) if "key" in spec else _json_cache[path]
    if "yaml" in spec:
        path = resolve_path(spec["yaml"], ctx.files, ctx.runs)
        if path not in _yaml_cache:
            _yaml_cache[path] = yaml.safe_load(path.read_text())
        return get_key(_yaml_cache[path], spec["key"], ctx.runs) if "key" in spec else _yaml_cache[path]
    if "npz" in spec:
        path = resolve_path(spec["npz"], ctx.files, ctx.runs)
        with np.load(path, allow_pickle=False) as z:
            if spec["key"] not in z.files:
                raise SourceError(f"key {spec['key']!r} not in {path.name}")
            return np.asarray(z[spec["key"]]).tolist()
    if "script" in spec:
        cmd = spec["script"]
        if not cmd.startswith("uv ") and not cmd.startswith("bash "):
            script = resolve_path(cmd.split()[0], ctx.files)
            cmd = " ".join(["uv run python", str(script.relative_to(REPO))] + cmd.split()[1:])
        return regex_values(run_stdout(cmd), spec["regex"], cmd)
    if "text" in spec:
        path = resolve_path(spec["text"], ctx.files, ctx.runs)
        return regex_values(path.read_text(), spec["regex"], str(path.relative_to(REPO)))
    if "runlog" in spec:
        cell = runlog_row(spec["runlog"].format(**ctx.runs), spec["column"])
        if "regex" in spec:
            return regex_values(cell, spec["regex"], f"run_log {spec['runlog']}")
        return cell
    if "const" in spec:
        return spec["const"]
    raise SourceError(f"unknown source kind: {sorted(spec)}")


def evaluate(row: dict, ctx: "Context") -> Any:
    """Read a row's sources and apply its ``expr``."""
    x = read_source(row["from"], ctx)
    env: dict[str, Any] = {"x": x}
    for name, spec in (row.get("with") or {}).items():
        env[name] = read_source(spec, ctx)
    if "expr" in row:
        safe = {
            "np": np, "math": math, "min": min, "max": max, "abs": abs, "len": len,
            "sum": sum, "sorted": sorted, "round": round, "float": float, "int": int,
            "list": list, "range": range, "zip": zip, "any": any, "all": all, "set": set,
            "map": map, "enumerate": enumerate, "dict": dict, "tuple": tuple, "str": str,
        }
        # One namespace as globals, so that names are visible inside comprehensions.
        import builtins
        env = {"__builtins__": builtins, **safe, **env}
        return eval(row["expr"], env)  # noqa: S307 - rows are ours
    return x


def as_floats(v: Any) -> list[float]:
    """Flatten a source value into a list of floats."""
    if isinstance(v, (list, tuple, np.ndarray)):
        out: list[float] = []
        for e in v:
            out.extend(as_floats(e))
        return out
    if isinstance(v, str):
        return [float(v)]
    return [float(v)]


def compare(printed: Printed, src: float, cmp: str, tol: float | None, rtol: float | None) -> bool:
    """Compare a source value with a printed one at the printed precision.

    ``eq``: the source rounds to the printed value. ``le``/``lt``: the source,
    rounded to the printed precision, is at most / below the printed bound
    ("within 7%", "better than 10^-3"). ``ge``/``gt`` likewise. ``approx``:
    |source - printed| <= tol or rtol*|printed|, for numbers printed as "about".
    """
    t = printed.tol if tol is None else tol
    if rtol is not None:
        t = max(t if tol is not None else 0.0, rtol * abs(printed.value))
    eps = 1e-9 * max(1.0, abs(printed.value))
    if cmp in ("eq", "approx"):
        return abs(src - printed.value) <= t + eps
    if cmp == "le":
        return src <= printed.value + t + eps
    if cmp == "lt":
        return src < printed.value + eps
    if cmp == "ge":
        return src >= printed.value - t - eps
    if cmp == "gt":
        return src > printed.value - eps
    raise ValueError(f"unknown cmp {cmp}")


# ---------------------------------------------------------------------------
# TeX files and number tokens
# ---------------------------------------------------------------------------


@dataclass
class TexFile:
    """One input file of the paper, with comments blanked."""

    key: str
    path: Path
    raw: str
    text: str  # comments replaced by spaces, same length as raw
    math: list[tuple[int, int]] = field(default_factory=list)  # inline math spans

    def line_of(self, pos: int) -> int:
        """1-based line number of a character position."""
        return self.raw.count("\n", 0, pos) + 1

    def in_math(self, pos: int) -> bool:
        """Whether a position lies inside inline math."""
        return any(a <= pos < b for a, b in self.math)


def blank_comments(raw: str) -> str:
    """Replace TeX comments by spaces, keeping positions."""
    out = []
    for line in raw.split("\n"):
        m = re.search(r"(?<!\\)%", line)
        out.append(line if not m else line[: m.start()] + " " * (len(line) - m.start()))
    return "\n".join(out)


def math_spans(text: str) -> list[tuple[int, int]]:
    """Spans of inline math ``$...$`` (unescaped dollars)."""
    spans, start = [], None
    for m in re.finditer(r"(?<!\\)\$", text):
        if start is None:
            start = m.end()
        else:
            spans.append((start, m.start()))
            start = None
    return spans


TEX_REV: str | None = None  # read the tex from this git revision instead of the working tree


def read_tex(p: Path) -> str:
    """A tex file from the working tree, or from ``TEX_REV`` if set."""
    if TEX_REV is None:
        return p.read_text()
    rel = p.resolve().relative_to(REPO)
    return subprocess.run(["git", "show", f"{TEX_REV}:{rel}"], cwd=REPO, capture_output=True,
                          text=True, check=True).stdout


def load_tex() -> dict[str, TexFile]:
    """The body of main.tex and every file it inputs, in order."""
    main = read_tex(PAPER / "main.tex")
    files: dict[str, TexFile] = {}
    body_start = main.index("\\begin{document}")
    for m in re.finditer(r"\\input\{([^}]+)\}", main):
        if m.start() < body_start:
            continue
        name = m.group(1)
        p = PAPER / (name if name.endswith(".tex") else name + ".tex")
        raw = read_tex(p)
        text = blank_comments(raw)
        files[str(p.relative_to(PAPER))] = TexFile(str(p.relative_to(PAPER)), p, raw, text, math_spans(text))
    # The body of main.tex itself (acknowledgements, data availability).
    body = main[:body_start].replace(main[:body_start], " " * body_start) + main[body_start:]
    body = re.sub(r"\\input\{[^}]+\}", lambda mm: " " * len(mm.group(0)), body)
    files["main.tex"] = TexFile("main.tex", PAPER / "main.tex", main, blank_comments(body), math_spans(body))
    return files


@dataclass
class Token:
    """A number found in a tex file."""

    file: str
    start: int
    end: int
    text: str
    value: Decimal
    line: int
    in_math: bool
    covered_by: str | None = None
    exempt: str | None = None


def tokens_in(tf: TexFile, text: str | None = None) -> list[Token]:
    """All number tokens of a file (in ``text``, a masked copy, if given)."""
    src = tf.text if text is None else text
    out = []
    skip_until = -1
    for m in NUMBER_RE.finditer(src):
        s, e = m.start(), m.end()
        txt = m.group(0)
        inm = tf.in_math(s)
        # A sign belongs to the number only after an opening delimiter or a space.
        if m.group("sign"):
            before = src[s - 1] if s > 0 else " "
            if m.group("sign") == "+" or before not in "$({[ =,;\n\t":
                s += 1
                txt = txt[1:]
        prev = src[s - 1] if s > 0 else " "
        # A software version (0.7.0) is one token, compared as text.
        vm = re.match(r"(?:\.\d+)+", src[e:])
        if m.group("mant") and "." in m.group("mant") and vm:
            e += vm.end()
            out.append(Token(tf.key, s, e, src[s:e], Decimal("NaN"), tf.line_of(s), tf.in_math(s)))
            skip_until = e
            continue
        if s < skip_until:
            continue
        # Outside math, a number glued to a name (S09, RK4, h1_wm) is part of it.
        if not inm and (prev.isalpha() or prev in "_:"):
            continue
        # Ordinals (17th) are words, not numbers.
        if re.match(r"(st|nd|rd|th)\b", src[e:e + 3]):
            continue
        try:
            val = Decimal(repr(parse_printed(txt).value))
        except ValueError:
            continue
        out.append(Token(tf.key, s, e, txt, val, tf.line_of(s), tf.in_math(s)))
    return out


def context_regex(context: str) -> re.Pattern:
    """A regex for a context string that tolerates any run of whitespace."""
    parts = [re.escape(p) for p in context.split()]
    return re.compile(r"\s+".join(parts))


# ---------------------------------------------------------------------------
# Rows
# ---------------------------------------------------------------------------


@dataclass
class Context:
    """Aliases from the rows file."""

    files: dict[str, str]
    runs: dict[str, str]
    tex: dict[str, TexFile]


@dataclass
class Result:
    """The outcome of one check."""

    kind: str  # number | equation | coverage | label
    id: str
    status: str  # PASS | FAIL
    where: str
    printed: str
    source: str
    value: str
    note: str = ""


def tex_key(name: str, tex: dict[str, TexFile]) -> str:
    """Resolve a short file name (``07``) to a tex key."""
    if name in tex:
        return name
    hits = [k for k in tex if Path(k).name.startswith(name) or k.endswith(name)]
    if len(hits) != 1:
        raise KeyError(f"tex file {name!r} matches {hits}")
    return hits[0]


def describe(spec: dict) -> str:
    """Short text for a source spec."""
    if "json" in spec:
        return f"{spec['json']}:{spec.get('key', '')}"
    if "yaml" in spec:
        return f"{spec['yaml']}:{spec.get('key', '')}"
    if "script" in spec:
        return f"stdout of {spec['script']} /{spec['regex']}/"
    if "text" in spec:
        return f"{spec['text']} /{spec['regex']}/"
    if "npz" in spec:
        return f"{spec['npz']}:{spec['key']}"
    if "runlog" in spec:
        return f"docs/run_log.md row {spec['runlog']} [{spec['column']}]"
    if "const" in spec:
        return f"const {spec['const']}"
    return str(spec)


def fmt(v: float) -> str:
    """Format a source value for the report."""
    if v == 0 or 1e-3 <= abs(v) < 1e5:
        return f"{v:.6g}"
    return f"{v:.4e}"


_token_cache: dict[str, list[Token]] = {}


def file_tokens(tf: TexFile) -> list[Token]:
    """Number tokens of a file, cached."""
    if tf.key not in _token_cache:
        _token_cache[tf.key] = tokens_in(tf)
    return _token_cache[tf.key]


Span = tuple[str, int, int, list[Decimal], str]


def check_label_row(i: int, row: dict, ctx: Context) -> tuple[list[Result], list[Span]]:
    """A recurring label (grid size, beta_i, M, chi of a run) tied to a list.

    Every match of ``pattern`` in the named files is a printed label; each
    number in it (other than exponents and subscripts) must equal, at its
    printed precision, one of the values the source lists.
    """
    rid = row.get("id") or f"label{i}"
    files = row.get("tex", "all")
    keys = list(ctx.tex) if files == "all" else [tex_key(str(f), ctx.tex) for f in (files if isinstance(files, list) else [files])]
    src_desc = describe(row["from"]) + (f" -> {row['expr']}" if "expr" in row else "")
    try:
        allowed = as_floats(evaluate(row, ctx))
    except Exception as exc:  # noqa: BLE001
        return [Result("label", rid, "FAIL", ",".join(keys)[:34], "", src_desc, "", f"{type(exc).__name__}: {exc}")], []
    spans: list[Span] = []
    bad: list[str] = []
    n = 0
    printed_seen: set[str] = set()
    rx = re.compile(row["pattern"])
    for key in keys:
        tf = ctx.tex[key]
        excluded = [(e.start(), e.end()) for c in (row.get("exclude") or []) for e in context_regex(c).finditer(tf.text)]
        for mm in rx.finditer(tf.text):
            if any(a <= mm.start() < b for a, b in excluded):
                continue
            toks = [t for t in file_tokens(tf) if mm.start() <= t.start and t.end <= mm.end()
                    and enclosing_script(tf.text, t.start) is None]
            vals = []
            for t in toks:
                p = parse_printed(t.text)
                n += 1
                printed_seen.add(t.text)
                if not any(abs(v - p.value) <= p.tol + 1e-12 for v in allowed):
                    bad.append(f"{t.text} at {key}:{t.line}")
                vals.append(t.value)
            spans.append((key, mm.start(), mm.end(), vals, rid))
    status = "FAIL" if bad or n == 0 else "PASS"
    note = ("not in source: " + ", ".join(bad)) if bad else ("" if n else "pattern matches nothing")
    return [Result("label", rid, status, f"{len(spans)} places", " ".join(sorted(printed_seen, key=lambda t: float(parse_printed(t).value)))[:60],
                   src_desc, "{" + ", ".join(fmt(v) for v in sorted(set(allowed))) + "}", note)], spans


def check_string_row(i: int, row: dict, ctx: Context) -> tuple[list[Result], list[Span]]:
    """A number printed as text, such as a software version, compared as text."""
    rid = row.get("id") or f"row{i}"
    printed = [str(v) for v in (row["value"] if isinstance(row["value"], list) else [row["value"]])]
    key = tex_key(str(row["tex"]), ctx.tex)
    tf = ctx.tex[key]
    notes: list[str] = []
    matches = list(context_regex(row["at"]).finditer(tf.text))
    where = f"{key}:{tf.line_of(matches[0].start())}" if matches else key
    spans: list[Span] = [(key, mm.start(), mm.end(), list(printed), rid) for mm in matches]
    if not matches:
        notes.append("context not found in tex")
    for p in printed:
        if not any(p in mm.group(0) for mm in matches):
            notes.append(f"printed {p} not in context")
    src_desc = describe(row["from"]) + (f" -> {row['expr']}" if "expr" in row else "")
    try:
        got = evaluate(row, ctx)
    except Exception as exc:  # noqa: BLE001
        return [Result("number", rid, "FAIL", where, " ".join(printed), src_desc, "", f"{type(exc).__name__}: {exc}")], spans
    got_list = [str(g) for g in (got if isinstance(got, (list, tuple, set)) else [got])]
    if sorted(set(got_list)) != sorted(set(printed)):
        notes.append("text differs from source")
    return [Result("number", rid, "PASS" if not notes else "FAIL", where, " ".join(printed), src_desc,
                   ", ".join(sorted(set(got_list))), "; ".join(notes))], spans


def check_number_row(i: int, row: dict, ctx: Context) -> tuple[list[Result], list[Span]]:
    """Check one number row; return results and the spans it covers.

    The context must occur in the file and contain each printed value; the
    printed numbers in ``labels`` (the moment or run index the value is read
    at, such as the 16 of "at m=16") must also occur in the context, and each
    must appear in the row's key or expr, so that the index printed is the
    index read.
    """
    if "pattern" in row and "value" not in row:
        return check_label_row(i, row, ctx)
    rid = row.get("id") or f"row{i}"
    if row.get("cmp") == "str":
        return check_string_row(i, row, ctx)
    printed_list = split_values(row["value"])
    printed = [parse_printed(p) for p in printed_list]
    label_list = [str(v) for v in (row.get("labels") or [])]
    spans: list[Span] = []
    results: list[Result] = []
    try:
        key = tex_key(str(row["tex"]), ctx.tex)
    except KeyError as exc:
        return [Result("number", rid, "FAIL", str(row.get("tex")), " ".join(printed_list), "", "", str(exc))], spans
    tf = ctx.tex[key]
    where = key
    notes: list[str] = []
    # 1. The context occurs in the file and contains every printed value.
    rx = re.compile(row["pattern"]) if "pattern" in row else context_regex(row["at"])
    matches = list(rx.finditer(tf.text))
    if not matches:
        notes.append("context not found in tex")
    else:
        where = f"{key}:{tf.line_of(matches[0].start())}"
        for mm in matches:
            seg_tokens = [t for t in file_tokens(tf) if mm.start() <= t.start and t.end <= mm.end()]
            seg_vals = {t.value for t in seg_tokens} | {abs(t.value) for t in seg_tokens}
            for p in printed:
                if p.decimal not in seg_vals and abs(p.decimal) not in seg_vals:
                    notes.append(f"printed {p.text} not in context")
            lab_vals = []
            for lab in label_list:
                lp = parse_printed(lab)
                if lp.decimal not in seg_vals:
                    notes.append(f"label {lab} not in context")
                lab_vals.append(lp.decimal)
            spans.append((key, mm.start(), mm.end(), [p.decimal for p in printed] + lab_vals, rid))
    src_text = json.dumps(row.get("from")) + json.dumps(row.get("with") or {}) + str(row.get("expr", ""))
    for lab in label_list:
        if not re.search(r"(?<!\d)(?<!\d\.)" + re.escape(lab) + r"(?!\d)(?!\.\d)", src_text):
            notes.append(f"label {lab} not in key/expr")
    # 2. The source, read fresh.
    src_desc = describe(row["from"]) + (f" -> {row['expr']}" if "expr" in row else "")
    try:
        vals = as_floats(evaluate(row, ctx))
    except SourceError as exc:
        results.append(Result("number", rid, "FAIL", where, " ".join(printed_list), src_desc, "", str(exc)))
        return results, spans
    except Exception as exc:  # noqa: BLE001 - a broken row is a FAIL with its reason
        results.append(Result("number", rid, "FAIL", where, " ".join(printed_list), src_desc, "", f"{type(exc).__name__}: {exc}"))
        return results, spans
    cmp = row.get("cmp", "eq")
    if cmp == "in":
        ok_vals = [any(abs(v - p.value) <= p.tol + 1e-12 for v in vals) for p in printed]
        if not all(ok_vals):
            notes.append("printed value not in source list")
        status = "PASS" if not notes else "FAIL"
        results.append(Result("number", rid, status, where, " ".join(printed_list), src_desc, "{" + ", ".join(fmt(v) for v in vals) + "}", "; ".join(notes)))
        return results, spans
    if len(vals) != len(printed):
        results.append(Result("number", rid, "FAIL", where, " ".join(printed_list), src_desc, ", ".join(fmt(v) for v in vals), f"source gives {len(vals)} values for {len(printed)} printed"))
        return results, spans
    # One result per printed number.
    for k, (p, v) in enumerate(zip(printed, vals)):
        ok = compare(p, v, cmp, row.get("tol"), row.get("rtol"))
        n = list(notes)
        if not ok:
            n.append("value differs at printed precision" if cmp == "eq" else f"bound {cmp} not met")
        sid = rid if len(printed) == 1 else f"{rid}[{k}]"
        results.append(Result("number", sid, "PASS" if not n else "FAIL", where, p.text, src_desc, fmt(v), "; ".join(n)))
    return results, spans


def run_equation_scripts(rows: list[dict], workers: int) -> dict[str, tuple[int, float, str]]:
    """Run each distinct equation script once; return exit code, time, tail."""
    scripts: list[str] = []
    for r in rows:
        for s in r.get("scripts", []) or []:
            if s not in scripts:
                scripts.append(s)

    def run(s: str) -> tuple[str, tuple[int, float, str]]:
        path = PAPER / s
        if not path.exists():
            return s, (127, 0.0, "script missing")
        flag = ["-I"] if path.name == "s00_cmm_labels.py" else []
        t0 = time.time()
        proc = subprocess.run(
            ["uv", "run", "python", *flag, str(path.relative_to(REPO))],
            cwd=REPO, capture_output=True, text=True, timeout=3600,
        )
        fails = [ln for ln in proc.stdout.splitlines() if re.search(r"\bFAIL", ln)]
        tail = "; ".join(fails[:3]) if fails else (proc.stderr.strip().splitlines() or [""])[-1][:200]
        return s, (proc.returncode, time.time() - t0, tail)

    with ThreadPoolExecutor(max_workers=workers) as ex:
        return dict(ex.map(run, scripts))


# ---------------------------------------------------------------------------
# Coverage
# ---------------------------------------------------------------------------


def mask(text: str, rx: re.Pattern, group: int | str | None = None) -> tuple[str, list[tuple[int, int]]]:
    """Blank out the matches of ``rx`` (or one group of them), keeping length."""
    spans = []
    chars = list(text)
    for m in rx.finditer(text):
        a, b = (m.span(group) if group is not None else m.span())
        if a < 0:
            continue
        spans.append((a, b))
        for k in range(a, b):
            if chars[k] != "\n":
                chars[k] = " "
    return "".join(chars), spans


def enclosing_script(text: str, pos: int) -> str | None:
    """'^' or '_' if the position is in an exponent or a subscript."""
    j = pos - 1
    while j >= 0 and text[j] in "-−+ ":
        j -= 1
    if j >= 0 and text[j] in "^_":
        return text[j]
    depth = 0
    k = pos - 1
    while k >= 0:
        c = text[k]
        if c == "}":
            depth += 1
        elif c == "{":
            if depth == 0:
                return text[k - 1] if k > 0 and text[k - 1] in "^_" else None
            depth -= 1
        elif c == "$":
            return None
        k -= 1
    return None


VALUE_BEFORE = re.compile(r"(=|\\le|\\ge|<|>|\\approx|\\sim|\\simeq|\\pm|\\lesssim|\\gtrsim)\s*\{?\s*$")
VALUE_AFTER = re.compile(r"^\s*\}?\s*(\^3|\\le|\\ge|<|>|\\,?k_1|k_1|\\,?\\tau|\\%|\\,\\Delta|\\,\\ell|\\times\\,?\\?[a-zA-Z]|--|\\pm)")


def is_math_constant(tf: TexFile, text: str, tok: Token) -> bool:
    """An integer or simple fraction in inline math that is part of a formula.

    Exponents and subscripts that are integers or fractions (``m^{-1/2}``,
    ``g_0``), and integers that are not set off by a relation or a unit
    (the 2 in ``\\sqrt{2m}``, ``M/2``, ``2\\nu_m``), are equation constants.
    Decimals are never constants, and neither is a number after ``=``, ``\\le``
    and the like or before a unit such as ``k_1``, ``\\tau_A`` or ``\\%``.
    """
    if not tok.in_math:
        return False
    is_int = "." not in tok.text and "times" not in tok.text and "^" not in tok.text
    script = enclosing_script(text, tok.start)
    if script == "_":
        return True
    if script == "^":
        return is_int
    if not is_int:
        return False
    if tok.text.lstrip("-+") in ("0", "1"):
        return True  # 0 and 1 in a formula (t=0, m\\ge1, Lambda>1) are structural
    # Fractions like 1/2, 13/2: the number after a slash or before one.
    before = text[max(0, tok.start - 40): tok.start]
    after = text[tok.end: tok.end + 40]
    if VALUE_BEFORE.search(before) or VALUE_AFTER.search(after):
        return False
    return True


def coverage(ctx: Context, rows_spans: list[tuple[str, int, int, list[Decimal], str]],
             exemptions: dict, skip_regions: list[dict]) -> tuple[list[Token], dict[str, int]]:
    """Find every number token and mark it covered, exempt or uncovered."""
    all_tokens: list[Token] = []
    counts: dict[str, int] = {}
    for key, tf in ctx.tex.items():
        text = tf.text
        exempt_spans: list[tuple[int, int, str]] = []
        for ex in exemptions.get("patterns", []):
            files = ex.get("files", "all")
            if files != "all" and key not in [tex_key(f, ctx.tex) for f in files]:
                continue
            rx = re.compile(ex["regex"], re.S)
            new_text, spans = mask(text, rx, ex.get("group"))
            for a, b in spans:
                exempt_spans.append((a, b, ex["name"]))
        # Tokens are found in the unmasked text; a token in an exempt span is exempt.
        toks = file_tokens(tf)
        for t in toks:
            for a, b, name in exempt_spans:
                if a <= t.start and t.end <= b:
                    t.exempt = name
                    break
            if t.exempt is None and is_math_constant(tf, text, t):
                t.exempt = "math-constant"
            if t.exempt is None:
                for ex in exemptions.get("specific", []):
                    if tex_key(str(ex["tex"]), ctx.tex) != key:
                        continue
                    for mm in context_regex(ex["at"]).finditer(text):
                        if mm.start() <= t.start and t.end <= mm.end():
                            vals = {Decimal(repr(parse_printed(v).value)) for v in split_values(ex["value"])}
                            if t.value in vals or abs(t.value) in vals:
                                t.exempt = "specific: " + ex["reason"]
                                break
                    if t.exempt:
                        break
            if t.exempt is None:
                for (k, a, b, vals, rid) in rows_spans:
                    if k == key and a <= t.start and t.end <= b and (
                            t.text in vals or (not t.value.is_nan() and (t.value in vals or abs(t.value) in vals or -t.value in vals))):
                        t.covered_by = rid
                        break
            if t.exempt is None and t.covered_by is None:
                for reg in skip_regions:
                    if tex_key(str(reg["tex"]), ctx.tex) == key:
                        lo, hi = reg["lines"]
                        if lo <= t.line <= hi:
                            t.exempt = "deferred: " + reg["reason"]
            state = ("covered" if t.covered_by else "uncovered" if not t.exempt
                     else "deferred" if t.exempt.startswith("deferred") else "exempt")
            counts[state] = counts.get(state, 0) + 1
        all_tokens.extend(toks)
    return all_tokens, counts


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


def main(argv: Iterable[str] | None = None) -> int:
    """Run the number rows, the equation rows and the coverage pass."""
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--rows", default=str(ROWS_FILE), help="rows file (YAML)")
    ap.add_argument("--no-equations", action="store_true", help="skip running the equation scripts")
    ap.add_argument("--no-coverage", action="store_true", help="skip the coverage pass")
    ap.add_argument("--workers", type=int, default=4, help="parallel equation scripts")
    ap.add_argument("--json", help="write all results to this JSON file")
    ap.add_argument("--quiet", action="store_true", help="print FAIL rows and the summary only")
    ap.add_argument("--uncovered", action="store_true", help="list uncovered tokens with context")
    ap.add_argument("--rows-extra", action="append", default=[], help="extra rows file(s): rows with a known id replace it, others are added; `drop:` lists ids to delete")
    ap.add_argument("--filter", help="print only results in FILE[:A-B] (tex file and line range)")
    ap.add_argument("--tex-rev", help="read the tex from this git revision (e.g. ffda022) instead of the working tree")
    args = ap.parse_args(list(argv) if argv is not None else None)

    global TEX_REV
    TEX_REV = args.tex_rev
    spec = yaml.safe_load(Path(args.rows).read_text())
    for extra in args.rows_extra:
        more = yaml.safe_load(Path(extra).read_text()) or {}
        # A row in an extra file whose id is already a row replaces that row; other rows are added.
        nums = spec.setdefault("numbers", [])
        pos = {r.get("id"): i for i, r in enumerate(nums) if r.get("id")}
        for r in more.get("numbers", []) or []:
            if r.get("id") in pos:
                nums[pos[r["id"]]] = r
            else:
                nums.append(r)
        drop = set(more.get("drop", []) or [])          # ids of rows to delete
        if drop:
            nums[:] = [r for r in nums if r.get("id") not in drop]
        spec.setdefault("equations", []).extend(more.get("equations", []) or [])
        ex = spec.setdefault("exemptions", {})
        ex.setdefault("specific", []).extend((more.get("exemptions", {}) or {}).get("specific", []) or [])
    tex = load_tex()
    ctx = Context(spec.get("files", {}), spec.get("runs", {}), tex)
    results: list[Result] = []
    spans: list[tuple[str, int, int, list[Decimal], str]] = []

    # Run IDs: every run the rows read is logged in docs/run_log.md and has its data folder.
    for alias, run_id in ctx.runs.items():
        notes = []
        try:
            outcome = runlog_row(run_id, "Outcome")
        except SourceError as exc:
            outcome = ""
            notes.append(str(exc))
        if run_id.startswith("P1_") and not (PAPER / "data" / run_id).is_dir():
            notes.append(f"data/{run_id}/ missing")
        if outcome.lower().startswith("fail") and not has_acceptance(run_id):
            notes.append("logged as fail and no gate decision in an acceptance file")
        results.append(Result("run", alias, "FAIL" if notes else "PASS", "run log", run_id, "run log + acceptance",
                              outcome[:60], "; ".join(notes)))

    for i, row in enumerate(spec.get("numbers", []) or []):
        rs, sp = check_number_row(i, row, ctx)
        results.extend(rs)
        spans.extend(sp)

    # Equations: every labelled equation in the paper needs a row.
    eq_rows = spec.get("equations", []) or []
    labels_in_tex: dict[str, str] = {}
    unlabelled: list[tuple[str, str]] = []          # (where, body without whitespace) of equations with no label
    for key, tf in tex.items():
        for env in re.finditer(r"\\begin\{(equation|align|gather|multline)\}(.*?)\\end\{\1\}", tf.text, re.S):
            labs = re.findall(r"\\label\{([^}]+)\}", env.group(2))
            for lab in labs:
                labels_in_tex[lab] = f"{key}:{tf.line_of(env.start())}"
            if not labs:
                unlabelled.append((f"{key}:{tf.line_of(env.start())}", re.sub(r"\s+", "", env.group(2))))
    for r in eq_rows:
        # An unlabelled equation is named by a piece of its LaTeX (`contains`) and given an id that stands for its label.
        if "contains" in r and "label" not in r:
            r["label"] = r.get("id") or "unlabelled"
            want = re.sub(r"\s+", "", r["contains"])
            hits = [w for w, body in unlabelled if want in body]
            if len(hits) == 1:
                labels_in_tex[r["label"]] = hits[0]
    if not args.no_equations:
        runs = run_equation_scripts([r for r in eq_rows if r.get("scripts")], args.workers)
    else:
        runs = {}
    seen = set()
    for r in eq_rows:
        lab = r["label"]
        seen.add(lab)
        where = labels_in_tex.get(lab, "label not in tex")
        scripts = r.get("scripts") or []
        if lab not in labels_in_tex:
            why = "unlabelled equation not found (or not unique) by its `contains`" if "contains" in r else "label not in tex"
            results.append(Result("equation", lab, "FAIL", where if "contains" not in r else "not in tex", "",
                                  ", ".join(scripts), "", why))
            continue
        if not scripts and r.get("kind") == "definition":
            results.append(Result("equation", lab, "DEF", where, "", "", "", "definition, nothing to check: " + r.get("note", "")[:120]))
            continue
        if not scripts:
            results.append(Result("equation", lab, "FAIL", where, "", "", "", "no check script: " + r.get("note", "")[:160]))
            continue
        if args.no_equations:
            results.append(Result("equation", lab, "SKIP", where, "", ", ".join(scripts), "", "not run (--no-equations)"))
            continue
        bad = [(s, runs[s]) for s in scripts if runs[s][0] != 0]
        status = "FAIL" if bad else "PASS"
        val = ", ".join(f"{Path(s).name}: exit {runs[s][0]} ({runs[s][1]:.0f} s)" for s in scripts)
        note = "; ".join(f"{Path(s).name}: {t}" for s, (_, _, t) in bad)
        results.append(Result("equation", lab, status, where, "", ", ".join(scripts), val, note))
    for lab, where in labels_in_tex.items():
        if lab not in seen:
            results.append(Result("equation", lab, "FAIL", where, "", "", "", "labelled equation with no row"))

    # Coverage.
    tokens: list[Token] = []
    counts: dict[str, int] = {}
    if not args.no_coverage:
        tokens, counts = coverage(ctx, spans, spec.get("exemptions", {}) or {}, spec.get("deferred", []) or [])
        for t in tokens:
            deferred = bool(t.exempt and t.exempt.startswith("deferred"))
            if t.covered_by is None and (t.exempt is None or deferred):
                tf = tex[t.file]
                snippet = tf.raw[max(0, t.start - 50): t.end + 30].replace("\n", " ")
                why = t.exempt if deferred else "no row"
                results.append(Result("coverage", f"{t.file}:{t.line}", "FAIL", f"{t.file}:{t.line}", t.text, "", "", f"{why}: ...{snippet}..."))

    # Report.
    n_pass = sum(r.status == "PASS" for r in results)
    n_fail = sum(r.status == "FAIL" for r in results)
    flt = None
    if args.filter:
        fname, _, rng = args.filter.partition(":")
        fkey = tex_key(fname, tex)
        lo, hi = (int(x) for x in rng.split("-")) if rng else (0, 10**9)
        flt = (fkey, lo, hi)
    for r in results:
        if args.quiet and r.status != "FAIL":
            continue
        if flt:
            m = re.match(r"(.+?):(\d+)$", r.where)
            if not m or m.group(1) != flt[0] or not flt[1] <= int(m.group(2)) <= flt[2]:
                continue
        if r.kind == "coverage" and not args.uncovered and args.quiet:
            continue
        line = f"{r.status:4}  {r.kind:8}  {r.id:28}  {r.where:34}  printed={r.printed:14}  source={r.value}"
        if r.note:
            line += f"  [{r.note}]"
        if r.kind != "coverage":
            line += f"  <- {r.source}"
        print(line)
    by_kind: dict[str, dict[str, int]] = {}
    for r in results:
        by_kind.setdefault(r.kind, {}).setdefault(r.status, 0)
        by_kind[r.kind][r.status] += 1
    print()
    print("Summary")
    for k, d in by_kind.items():
        print(f"  {k:9} " + ", ".join(f"{s} {n}" for s, n in sorted(d.items())))
    if counts:
        print("  tokens    " + ", ".join(f"{s} {n}" for s, n in sorted(counts.items())))
        ex_counts: dict[str, int] = {}
        for t in tokens:
            if t.exempt and not t.exempt.startswith("deferred"):
                name = t.exempt.split(":")[0] if t.exempt.startswith("specific") else t.exempt
                ex_counts[name] = ex_counts.get(name, 0) + 1
        print("  exempt    " + ", ".join(f"{k} {v}" for k, v in sorted(ex_counts.items())))
    print(f"  total     PASS {n_pass}, FAIL {n_fail}")
    if args.json:
        Path(args.json).write_text(json.dumps({
            "results": [r.__dict__ for r in results],
            "tokens": [{**{k: (str(v) if isinstance(v, Decimal) else v) for k, v in t.__dict__.items()}} for t in tokens],
        }, indent=1))
    return 1 if n_fail else 0


if __name__ == "__main__":
    sys.exit(main())
