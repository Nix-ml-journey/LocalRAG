"""Section-by-section drafting: for each outline beat, retrieve style examples and lore, write the section, check it,
retry once, and keep a rolling summary and word budget. `Drafter.draft` is the one interface the pipeline uses."""
import logging
from dataclasses import replace
from pathlib import Path

from . import checks
from .refine import clean_reply, draft_issues

log = logging.getLogger("ragscript")


def kept(chunks, avoid):
    """`chunks` without the narration scripts named in `avoid` (file names without .md). An eval passes a brief's own
    example story here, so the script is not written from its own plot; books and lore are never left out."""
    return [c for c in chunks if not (c["meta"].get("form") == "script"
                                      and Path(c["meta"]["source"]).stem in avoid)]


def _narration(c):
    """Written to be read aloud: a narration script (`form: script`) or the hand-written hooks library (genre any)."""
    return c["meta"].get("form") == "script" or c["meta"].get("genre") == "any"


def pick(ret, coll, q, genre, beat, k, r, avoid=()):
    """`k` examples from collection `coll` for one beat ("hook", "ending", a story beat): narration first, then
    chunks of books for period and voice, at most `r["book_examples"]` of them unless narration runs short. Books
    outnumbered the narration about 100 to 1 in both the style and the hooks collection (a chapter's first chunk
    was a "hook" example), so a plain search gave mostly book prose. Each kind prefers this beat's chunks."""
    def find(form=None, n=k):
        n += len(avoid)  # room for the chunks `kept` drops
        return kept(ret.search(coll, q, genre, beat=beat, k=n, form=form)
                    or ret.search(coll, q, genre, k=n, form=form), avoid)
    # books carry no form tag, so they are what is left of an unfiltered search; narration ranks high, so take the
    # whole candidate list or a genre with many scripts gets no book at all. The library is only in this list.
    rest = find(n=r["candidates"])
    narration = list({c["id"]: c for c in find("script") + [c for c in rest if _narration(c)]}.values())
    scripts = narration[:k - min(r["book_examples"], k - 1)]
    return scripts + [c for c in rest if not _narration(c)][:k - len(scripts)]


class Drafter:
    """ret.search(...) answers retrieval; ask(stage, vars, tail=, **chat_options) answers model calls; k() is how many
    chunks to retrieve now (it shrinks if the context was halved after an out-of-memory error)."""

    def __init__(self, ret, ask, k, cfg, banned):
        self.ret, self.ask, self.k, self.cfg, self.banned = ret, ask, k, cfg, banned

    def draft(self, story, beats, ledger, outline_txt, stage, avoid=()):
        """The drafted sections [(beat, text)] for every beat of the outline. Each section's beat is a copy whose
        `words` is the budget that section was written for (the rolling budget); polish and the length fit read it.
        The outline's own `beats` are never changed, so their `words` stays the planned size. `avoid`: see `kept`."""
        genre, summary, sections = story.genre, "(nothing written yet)", []
        budgets = [b.words for b in beats]
        for i, b in enumerate(beats):
            stage(f"Writing {i+1}/{len(beats)}: {b.beat}")
            if i:
                budgets[i:] = self._rebudget(beats[i:], sections, story.total)
            b = replace(b, words=budgets[i])
            k = self.k()  # re-read each beat: an OOM retry may have halved num_ctx
            q = f"{b.title} {b.summary}"
            examples = self._style(q, genre.slug, b.beat, k, avoid)
            if b.beat == "outro":  # use the endings library for the last beat
                examples += pick(self.ret, "hooks", q, genre.slug, "ending", k, self.cfg["retrieval"], avoid)
            lore = self.ret.search("lore", f"{story.brief} {q}", genre.slug, k=k)
            beat_txt = f"{b.beat}: {b.title} - {b.summary}"
            for key, label in (("place", "Where the narrator is for this whole beat"),
                               ("sees", "What the narrator looks at from that place"),
                               ("change", "What this beat adds that is new"),
                               ("detail", "The one recurring detail to use here, and how it changes (show it in "
                                          "new words each time, never in the words of this name)"),
                               ("plant", "Show this in passing here, concretely, because the ending uses it"),
                               ("payoff", "The final image: exactly the thing planted earlier, shown once more with a "
                                          "new meaning; add nothing new in the last lines")):
                if getattr(b, key):
                    beat_txt += f"\n{label}: {getattr(b, key)}"
            if b.beat == "hook":
                beat_txt += f"\nOpen with this chosen hook, polished and extended:\n{story.hook}"
            ledger.add_style(examples)  # so the >80% overlap check also covers style examples
            tail = ""
            if sections:
                tail = ("\n\nEnd of the text written so far. Do NOT reuse its sentences or their wording; "
                        "a recurring detail may return only if it has changed; advance the story with new events:\n"
                        + " ".join(sections[-1][1].split()[-120:]))
            vars_ = dict(brief=story.brief, genre_rules=genre.rules, narrator=story.narrator, outline=outline_txt,
                         beat=beat_txt, beat_words=b.words, summary=summary + tail,
                         style_examples="\n\n".join(f"- {c['text']}" for c in examples) or "(none)",
                         lore=ledger.cite(lore) or "(none)")
            earlier = "\n\n".join(t for _, t in sections)
            text = self._write_section(vars_, b, earlier, genre.grounded)
            # drop re-told paragraphs/sentences now so the rolling budget compensates for the lost words
            text = checks.dedupe(text, self.cfg["checks"], earlier) or text
            sections.append((b, text))
            if i < len(beats) - 1:  # the last summary would never be read
                summary = self.ask("summary", dict(previous_summary=summary, new_text=text),
                                   temperature=0.2, max_tokens=300)
        return sections

    def _style(self, q, genre, beat, k, avoid=()):
        """`k` style examples for one beat (see `pick`)."""
        return pick(self.ret, "scripts", q, genre, beat, k, self.cfg["retrieval"], avoid)

    @staticmethod
    def _rebudget(rest, sections, total):
        """Rolling budget: the budgets of the beats still to write (`rest`), spreading any over/undershoot of the
        written `sections` across them. Overshoot counts only up to a section's budget, because the polish pass trims
        drafts back to it."""
        done = sum(min(checks.spoken_count(t), x.words) for x, t in sections)
        left = (total - done) / sum(x.orig for x in rest)
        return [max(30, round(x.orig * min(1.8, max(0.5, left)))) for x in rest]

    def _write_section(self, vars_, b, earlier, grounded):
        # models write 3-5x a small word budget, so cap generation and cut the unfinished last sentence
        cap = int(b.words * self.cfg["length"]["token_cap"]) + 40
        text = clean_reply(self.ask("section", vars_, max_tokens=cap))
        issues = draft_issues(text, earlier, self.cfg, self.banned, b.words, grounded)
        if issues:  # one corrective retry
            log.info("retry '%s': %s", b.beat, "; ".join(i.message[:60] for i in issues))
            tail = "\n\nPrevious attempt:\n" + text + "\n\nRewrite it; " + "; ".join(i.message for i in issues) + "."
            text = clean_reply(self.ask("section", vars_, tail=tail, max_tokens=cap))
        return text
