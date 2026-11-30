"""The [PAUSE] cue rule, in one place: where a cue may stand (`style.pause_beats`), how many a section may hold
(`style.max_pause_per_section`), how many a minute read as halting (`style.max_pauses_per_minute`), the sentence the
prompts give the model, and the code that holds the script to it. The model put a cue in nearly every section, so a
pause stopped marking a reveal; the prompt alone did not stop it, so the code removes the cues it does not allow."""
import re

CUE = "[PAUSE]"
_CUE_RE = re.compile(r"[ \t]*\[PAUSE\][ \t]*")


def rule(cfg) -> str:
    """The sentence every genre's prompt carries."""
    st = cfg["style"]
    n, where = st["max_pause_per_section"], " and ".join(b.replace("_", " ") for b in st["pause_beats"])
    return (f"Use the {CUE} cue only in the {where}, at most " + ("once" if n == 1 else f"{n} times")
            + " per section and only right before a reveal, never for ordinary beats and never to end a section on a "
              "short line.")


def over_limit(text, cfg):
    """How many cues a section holds beyond `style.max_pause_per_section` (0 when within it)."""
    return max(0, text.count(CUE) - cfg["style"]["max_pause_per_section"])


def keep(sections, cfg):
    """The section texts, from (beat name, text) pairs, with the cue removed outside `style.pause_beats`. The words
    after a removed cue stay."""
    return [t if b in cfg["style"]["pause_beats"] else _CUE_RE.sub(" ", t) for b, t in sections]


def halting(script, minutes, cfg):
    """The Checks warning when the finished script has more than `style.max_pauses_per_minute` cues a minute, else
    None."""
    n, limit = script.count(CUE), cfg["style"]["max_pauses_per_minute"]
    if n / minutes > limit:
        return f"{n} {CUE} cues in {minutes} minutes: more than {limit} a minute reads as halting"
    return None
