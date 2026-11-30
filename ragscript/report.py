"""Every measurement taken on a finished script, in one object: the Checks section of the output, and the numbers the
eval scripts compare. The Report also decides what deserves a warning (`flags`), from config values, so `render` only
prints and the eval scripts only read. Adding a check means adding a field here and a line in `render`. The same module turns
a `Doc`, the script and the Report into the output markdown."""
import json
import re
import time
from dataclasses import dataclass, field
from pathlib import Path

from . import checks, config, grounding, logic
from .grounding import clean_narration


@dataclass
class Report:
    words: int
    target_words: int
    word_accuracy: float
    repeated_phrase_rate: float
    avg_sentence_words: float
    sentence_range: str             # the configured target, e.g. "10-15", shown next to the measurement
    overlap_flags: list
    banned_hits: list
    invented: list
    unsupported_cites: list
    uncited_facts: list
    pause_cues: int
    minutes: int
    mixed_tense: bool
    overused_words: list
    repeated_wording: list          # [(phrase, times)] details that came back in the same words
    motif_limit: int                # the most times one detail may return (config checks.motif_max)
    flags: list = field(default_factory=list)            # warnings the Report itself decided on
    notes: list = field(default_factory=list)
    repeated_outside_setting: float = 0.0   # repeated-phrase rate without phrases that hold a setting word
    detail_returns: list = field(default_factory=list)   # [(detail, paragraphs)] how often each outline detail came back
    detail_wording: list = field(default_factory=list)   # [(phrase, times)] a detail's name said word for word too often

    @property
    def pauses_per_minute(self) -> float:
        return self.pause_cues / self.minutes


FACT_COPY = "## Fact-check copy (annotated script)"


def _beat_field(b, k):
    return b[k] if isinstance(b, dict) else getattr(b, k)  # a Beat, or a Beat saved as a dict in the trace


def details_of(beats):
    """The names of the outline's recurring details ("salt" from "salt: how it changes")."""
    return [_beat_field(b, "detail").split(":")[0].strip() for b in beats]


def setting_of(brief, beats):
    """The story's setting words: the brief plus each beat's place, sees and detail. Repeats that hold one of them are
    the setting, not a habit. The one definition, for the pipeline and for a re-measure."""
    return checks.setting_words(brief, *[" ".join(_beat_field(b, k) for k in ("place", "sees", "detail")) for b in beats])


def context(brief, beats, *, target_words, minutes, grounded, refs, cited_text):
    """Everything `build` needs besides the script and config: saved in the trace so a script can be measured again."""
    return dict(brief=brief, outline=[b if isinstance(b, dict) else vars(b) for b in beats], target_words=target_words,
                minutes=minutes, grounded=grounded, refs=list(dict.fromkeys(refs)),  # each chunk once: it is cited per beat
                cited_text=cited_text)


def build(script, *, target_words, minutes, refs, cited_text, grounded, banned, cfg, notes, brief="", details=(),
          setting=frozenset()) -> Report:
    """Measure `script`. refs: every source chunk text shown to the model; cited_text: {S number: chunk text};
    the two fact checks only run for grounded genres."""
    ck = cfg["checks"]
    words = checks.spoken_count(script)
    r = Report(
        words=words, target_words=target_words,
        word_accuracy=round(1 - abs(words - target_words) / target_words, 3),
        repeated_phrase_rate=round(checks.repeated_rate(script, ck["repeated_ngram"]), 4),
        avg_sentence_words=round(checks.avg_sentence_words(script), 1),
        sentence_range=config.sentence_range(cfg),
        overlap_flags=checks.overlap_flags(script, refs, ck["ngram"], ck["overlap_threshold"]),
        banned_hits=checks.banned_hits(script, banned),
        invented=grounding.invented(script),
        unsupported_cites=grounding.unsupported_cites(script, cited_text) if grounded else [],
        uncited_facts=grounding.uncited_facts(script) if grounded else [],
        pause_cues=script.count("[PAUSE]"), minutes=minutes,
        mixed_tense=checks.mixed_tense(script, ck),
        overused_words=checks.overused_words(script, ck, skip=checks.crutch_skip(brief, details)),
        repeated_wording=checks.repeated_wording(script), motif_limit=ck["motif_max"], notes=notes,
        detail_returns=logic.detail_returns(script, details),
        detail_wording=logic.detail_wording(script, details, ck["wording_max"]),
        repeated_outside_setting=round(checks.repeated_rate_outside(script, ck["repeated_ngram"], setting), 4))
    if r.mixed_tense:
        r.flags.append("**The narration is not in the past tense: it switches to the present or stays in it (check before recording).**")
    if over := [p for p, n in r.repeated_wording if n > r.motif_limit]:
        r.flags.append(f"A detail returned in the same words more than {r.motif_limit} times: " + "; ".join(over))
    if over := [f"{n} ({c})" for n, c in r.detail_returns if c > r.motif_limit]:
        r.flags.append(f"A recurring detail came back in more than {r.motif_limit} paragraphs: " + "; ".join(over))
    if same := r.detail_wording:
        r.flags.append(f"A recurring detail comes back in the same words more than {ck['wording_max']} times: "
                       + "; ".join(f'"{p}" x{n}' for p, n in same))
    if r.repeated_outside_setting > ck["repeat_flag"]:
        r.flags.append(f"{r.repeated_outside_setting:.1%} of the script repeats phrases that are not part of the setting "
                       "(real repetition: vary or cut them)")
    limit = cfg["style"]["max_pauses_per_minute"]
    if r.pauses_per_minute > limit:
        r.flags.append(f"{r.pause_cues} [PAUSE] cues in {minutes} minutes: more than {limit} a minute reads as halting")
    return r


@dataclass
class Doc:
    """What the markdown shows besides the script and its Checks."""
    brief: str
    genre: str
    minutes: int
    narrator: str
    pkg: dict       # titles, thumbnails, description, tags from the packaging step
    chapters: list  # [(start second, title)]
    sources: dict   # {source file: [S numbers]}, style-only sources map to []


def _ts(sec: int) -> str:
    return f"{sec // 60:02d}:{sec % 60:02d}"


def chapters(sections, total_words, wpm):
    """[(start second, title)]: each beat's share of the finished length `total_words`, spoken at `wpm`.
    sections: [(beat, words drafted)], the drafted lengths only give the proportions."""
    scale = total_words / sum(w or 1 for _, w in sections)
    out, acc = [], 0
    for b, w in sections:
        out.append((int(acc * scale / wpm * 60), b.title or b.beat))
        acc += w or 1
    return out


def render(doc: Doc, script, report) -> str:
    pkg, r = doc.pkg, report
    titles = pkg.get("titles", [])
    clean = clean_narration(script)
    L = [f"# {titles[0] if titles else doc.brief}", "",
         f"*Genre: {doc.genre} · Target: {doc.minutes} min · {r.words} words (target {r.target_words})*", "",
         "## Title options", *[f"{i}. {t}" for i, t in enumerate(titles, 1)], "",
         "## Thumbnail text", *[f"- {t}" for t in pkg.get("thumbnails", [])], "",
         "## Narrator", str(doc.narrator), "",
         # the main script is the clean copy (no [S#] tags, no INVENTED braces): it reads and records as is
         "## Script", "", clean, "",
         "## Chapters (estimated)", *[f"- {_ts(s)} {t}" for s, t in doc.chapters], "",
         "## Description", pkg.get("description", ""), "",
         "## Tags", ", ".join(pkg.get("tags", [])), "",
         "## Sources used", *[f"- {src}" + (" (as " + ", ".join(f"S{n}" for n in ns) + ")" if ns else " (style)")
                              for src, ns in doc.sources.items()], "",
         "## Checks",
         f"- Word accuracy: {r.word_accuracy:.1%}",
         f"- Repeated-phrase rate: {r.repeated_phrase_rate:.1%} "
         f"({r.repeated_outside_setting:.1%} outside the setting words)",
         f"- Average sentence length: {r.avg_sentence_words} words (natural narration is about {r.sentence_range})"]
    if r.overused_words:
        L.append("- Words used often (crutch words, consider varying): "
                 + ", ".join(f"{w} ×{n}" for w, n in r.overused_words))
    if r.repeated_wording:
        L.append("- Details returning in the same words (fine when few; vary them): "
                 + ", ".join(f"\"{p}\" ×{n}" for p, n in r.repeated_wording))
    if r.detail_returns:
        L.append("- Outline details and the paragraphs that bring them back: "
                 + ", ".join(f"{n} x{c}" for n, c in r.detail_returns))
    L += [f"- {f}" for f in r.flags]
    if r.overlap_flags:
        L += ["- **>80% overlap with a source (rewrite these):**"] + [f"  - ({x}) {p}…" for p, x in r.overlap_flags]
    else:
        L.append("- No passage over the overlap threshold")
    if r.banned_hits:
        L.append("- Banned phrases still present: " + "; ".join(r.banned_hits))
    if r.invented:
        L += ["- **Invented details to fact-check:**"] + [f"  - {x}" for x in r.invented]
    if r.unsupported_cites:
        L += ["- **Cited [S#] but numbers, quotes or names not found in that lore chunk (verify or delete):**"]
        L += [f"  - {s} → missing: {', '.join(m)}" for s, m in r.unsupported_cites]
    if r.uncited_facts:
        L += ["- **Names/dates/numbers with no [S#] citation and no INVENTED mark (check each):**"]
        L += [f"  - {s}" for s in r.uncited_facts]
    L += [f"- Note: {n}" for n in r.notes]
    if clean != script:  # the version with every [S#] tag and {{INVENTED}} mark, for locating what the Checks list names
        L += ["", FACT_COPY, "", script]
    return "\n".join(L) + "\n"


def script_of(md):
    """The narration of a rendered file: the text between its '## Script' heading and the next '## ' heading."""
    m = re.search(r"(?ms)^## Script\s*\n(.*?)(?=^## |\Z)", md)
    return m.group(1).strip() if m else md


def trace_of(md_path, cfg):
    """The trace saved with a script: next to it, else in output_dir (eval label copies once held only the .md).
    {} when there is none."""
    name = Path(md_path).with_suffix(".trace.json").name
    for p in (Path(md_path).with_suffix(".trace.json"), config.path(cfg, "output_dir") / name):
        if p.exists():
            return json.loads(p.read_text(encoding="utf-8"))
    return {}


def measure_saved(md_path, cfg, banned=()):
    """The Report of a saved script, measured again with the current checks: the annotated copy when there is one (the
    fact checks need its [S#] tags and marks), and the measurement context from its trace. Traces from before the
    context was saved give the brief and outline; the target, length and grounding then come from the file itself."""
    md = Path(md_path).read_text(encoding="utf-8")
    script = md.split(FACT_COPY, 1)[1].strip() if FACT_COPY in md else script_of(md)
    t = trace_of(md_path, cfg)
    ctx = t.get("measure")
    if ctx is None:
        head = re.search(r"Target: (\d+) min · \d+ words \(target (\d+)\)", md)
        if not head:
            raise ValueError(f"{md_path}: no measurement context in its trace and no target line in the file")
        ctx = dict(brief=t.get("brief", ""), outline=t.get("outline", []), target_words=int(head.group(2)),
                   # [S#] tags survive only in grounded scripts; a fact-check copy alone can come from a stray {{...}}
                   minutes=int(head.group(1)), grounded=bool(re.search(r"\[S\d+\]", script)), refs=[], cited_text={})
    beats = ctx["outline"]
    return build(script, target_words=ctx["target_words"], minutes=ctx["minutes"], refs=ctx["refs"],
                 cited_text={int(k): v for k, v in ctx["cited_text"].items()}, grounded=ctx["grounded"],
                 banned=banned, cfg=cfg, notes=[], brief=ctx["brief"], details=details_of(beats),
                 setting=setting_of(ctx["brief"], beats))


def save(out_dir, slug, minutes, brief, md, trace):
    """Write the markdown and, next to it, the run's trace as JSON (so a later stage can be replayed without the
    model); returns the markdown path. The name carries a time stamp, and a counter if two runs share a second, so a
    rerun never overwrites an earlier script."""
    out_dir.mkdir(exist_ok=True)
    name = re.sub(r"[^a-z0-9]+", "-", brief.lower())[:50].strip("-") or "script"
    stem = f"{slug}-{minutes}min-{name}-{time.strftime('%m%d-%H%M%S')}"
    path, n = out_dir / f"{stem}.md", 1
    while path.exists():
        n += 1
        path = out_dir / f"{stem}-{n}.md"
    path.write_text(md, encoding="utf-8")
    path.with_suffix(".trace.json").write_text(json.dumps(trace, indent=1, default=str), encoding="utf-8")
    return path
