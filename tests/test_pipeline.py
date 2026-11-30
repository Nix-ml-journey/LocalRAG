"""Offline tests of the pipeline stages: model JSON, verify, chunking, ingest, prompts, reports and budgets."""
from support import FakeLLM, FakeRetriever, ingest_cfg
from support import make_pipeline as pipeline
from support import write_script as write

from ragscript import chunking, config
from ragscript.ingest import Ingest

CFG = config.load()


def test_package_answer_that_is_not_an_object_is_retried(tmp_path):
    class L(FakeLLM):
        packs = 0

        def chat(self, prompt, **kw):
            if kw.get("stage") == "package":
                self.packs += 1
                return '["a", "b"]' if self.packs == 1 else super().chat(prompt, **kw)
            return super().chat(prompt, **kw)

    llm = L()
    md = write(pipeline(tmp_path, llm))["markdown"]
    assert llm.packs == 2 and "## Title options\n1. a" in md


def test_verify_uses_the_lore_chunk_that_matches_the_sentence(tmp_path):
    fact = "Captain Morehouse sailed from Gibraltar in November."

    class R(FakeRetriever):
        n = 0

        def search(self, coll, *a, **k):
            if coll != "lore":
                return []
            out = []
            for _ in range(4):
                R.n += 1
                text = fact if R.n == 20 else f"Filler note {R.n} about unrelated matters."
                out.append({"id": f"lore:f.md:{R.n}", "text": text, "meta": {"source": "f.md"}})
            return out

    class L(FakeLLM):
        def chat(self, prompt, **kw):
            if kw.get("stage") == "verify":
                lore, sentence = kw["vars"]["lore"], kw["vars"]["sentence"]
                return "YES" if "Morehouse" in sentence and "Gibraltar in November" in lore else "NO"
            text = super().chat(prompt, **kw)
            if kw.get("stage") == "section" and not self.written[1:]:
                text = fact + " " + text
                self.written[-1] = text
            return text

    md = write(pipeline(tmp_path, L(), R()), genre="history")["markdown"]
    script = md[md.index("## Script"): md.index("## Chapters")]
    assert "Captain Morehouse sailed" in script
    assert "{{INVENTED: Captain Morehouse" not in script, "the sentence's own source was left out of the check"


def test_text_without_full_stops_is_still_chunked():
    text = " ".join(f"w{i}" for i in range(3000))
    chunks = chunking.sliding(text, CFG["chunking"]["min_tokens"], CFG["chunking"]["max_tokens"], CFG["chunking"]["overlap"])
    assert len(chunks) > 5
    assert all(chunking.tokens(c) <= CFG["chunking"]["max_tokens"] for c in chunks)


def test_deleted_file_leaves_no_chunks_even_if_its_tagging_failed(tmp_path, monkeypatch):
    from ragscript.store import Store
    cfg = ingest_cfg(tmp_path, "state.json")
    (tmp_path / "data/horror").mkdir(parents=True)
    f = tmp_path / "data/horror/a.txt"
    f.write_text("The tide came in. " * 80, encoding="utf-8")
    st = Store(cfg)
    monkeypatch.setattr(st, "embed", lambda texts: [[1.0, 0.0] for _ in texts])

    def tagger_down(text):
        raise ConnectionError("ollama is down")

    assert Ingest(st, cfg).run(tagger_down)["scripts"] > 0  # indexed, but the file is not marked done
    f.unlink()
    assert Ingest(st, cfg).run(tagger_down) == {"scripts": 0, "lore": 0, "hooks": 0}


def test_every_genre_gets_the_shared_tense_and_pause_rules(tmp_path):
    from ragscript import genre
    for name in ("horror", "history", "sci-fi", "unknown-genre"):
        assert "past tense" in genre.load(CFG, name).rules and "[PAUSE]" in genre.load(CFG, name).rules


def test_store_filter_exists_once_as_chroma_where_and_python_test(tmp_path, monkeypatch):
    from ragscript.store import Store
    cfg = ingest_cfg(tmp_path)
    fm = "---\nsubgenre: s\ntone: t\npov: first\n---\n"
    for genre, name, word in (("horror", "a", "tide"), ("fantasy", "a", "tide"), ("horror", "b", "lantern"),
                              ("horror", "c", "ladder"), ("horror", "d", "cellar"), ("horror", "e", "window")):
        (tmp_path / "data" / genre).mkdir(parents=True, exist_ok=True)
        text = fm + f"The {word} stood near the old {genre} wall. " * 60
        (tmp_path / "data" / genre / f"{name}.txt").write_text(text, encoding="utf-8")
    st = Store(cfg)
    monkeypatch.setattr(st, "embed", lambda texts: [[1.0, 0.0] for _ in texts])
    Ingest(st, cfg).run(lambda text: "{}")
    hits = st.lexical("scripts", "tide", 5, "horror")
    assert hits and all(h["meta"]["genre"] == "horror" for h in hits)  # the fantasy file is filtered out
    assert Store.matches({"genre": "any"}, "horror") and not Store.matches({"genre": "fantasy"}, "horror")
    assert not Store.matches({"genre": "horror", "beat": "hook"}, "horror", "setup")
    assert Store.where("horror", "hook") == {"$and": [{"genre": {"$in": ["horror", "any"]}}, {"beat": "hook"}]}
    assert st.lexical("scripts", "tide", 5, "cthulhu") == []


def test_interrupted_ingest_keeps_the_progress_of_the_files_already_done(tmp_path, monkeypatch):
    import json as _json
    import pytest
    from ragscript.store import Store
    cfg = ingest_cfg(tmp_path)
    (tmp_path / "data/horror").mkdir(parents=True)
    fm = """---
subgenre: s
tone: t
pov: first
---
"""
    for name in ("a", "b"):
        text = fm + f"The {name} tide came in over the rocks. " * 80
        (tmp_path / "data/horror" / f"{name}.txt").write_text(text, encoding="utf-8")
    st = Store(cfg)
    calls = []

    def embed(texts):
        calls.append(1)
        if len(calls) > 2:  # each file embeds twice (scripts, hooks): the second file is "killed" half way
            raise KeyboardInterrupt
        return [[1.0, 0.0] for _ in texts]

    monkeypatch.setattr(st, "embed", embed)
    with pytest.raises(KeyboardInterrupt):
        Ingest(st, cfg).run(lambda text: "{}")
    state = _json.loads((tmp_path / "db/s.json").read_text())
    assert list(state["files"]) == ["horror/a.txt"]  # the finished file is recorded, so the next run skips it


def test_a_value_that_looks_like_a_placeholder_is_inserted_as_it_is():
    from ragscript import prompts
    out = prompts.stage(config.load(), "revise", ["bad phrase"], text="the lore says <<banned>> here", narrator="n",
                        genre_rules="g", problems="p", target_words=5)
    assert out.count("<<banned>>") == 1 and "bad phrase" in out  # the template's own placeholder was filled


def test_report_measures_the_script_and_only_fact_checks_grounded_genres():
    from ragscript import report
    cfg = config.load()
    script = "Captain Briggs sailed in 1872. [PAUSE] {{INVENTED: A cold wind rose.}}"
    kw = dict(target_words=10, minutes=5, refs=[], cited_text={}, banned=[], cfg=cfg, notes=[])
    plain = report.build(script, grounded=False, **kw)
    assert plain.uncited_facts == [] and plain.pause_cues == 1 and plain.invented == ["A cold wind rose."]
    assert report.build(script, grounded=True, **kw).uncited_facts == ["Captain Briggs sailed in 1872."]
    assert plain.sentence_range == "12-16"


def test_report_decides_which_warnings_to_show_and_render_only_prints_them():
    from ragscript import report
    cfg = config.load()
    kw = dict(target_words=10, minutes=5, refs=[], cited_text={}, grounded=False, banned=[], cfg=cfg, notes=[])
    calm = report.build("I walked in. [PAUSE] Then I left.", **kw)
    assert calm.flags == [] and calm.pauses_per_minute == 0.2
    halting = report.build("I walked in. " + "[PAUSE] I stood. " * 12, **kw)
    pause = next(f for f in halting.flags if "[PAUSE] cues in 5 minutes" in f)
    md = report.render(report.Doc("b", "horror", 5, "n", {}, [(0, "c")], {}), "text", halting)
    assert all("- " + f in md for f in halting.flags) and "- " + pause in md


def test_rolling_budget_spreads_an_overshoot_over_the_beats_still_to_write():
    from ragscript.draft import Drafter
    beats = [chunking.Beat("hook", 100, 100) for _ in range(3)]
    sections = [(beats[0], "word " * 250)]  # 250 written for a 100-word beat: counts only up to its plan
    assert Drafter._rebudget(beats[1:], sections, 300) == [100, 100]  # 100 done, 200 left for 200 planned
    sections = [(beats[0], "word " * 40)]  # an undershoot is made up by the later beats
    assert all(w > 100 for w in Drafter._rebudget(beats[1:], sections, 300))
    assert [b.words for b in beats] == [100, 100, 100]  # the outline's beats keep their planned size


def test_each_drafted_section_carries_its_own_budget_and_the_outline_keeps_its_plan(tmp_path):
    from ragscript import genre
    from ragscript.draft import Drafter
    from ragscript.pipeline import Story
    from ragscript.sources import SourceLedger
    cfg = config.load()
    beats = [chunking.Beat(b, 100, 100, title=b) for b in ("hook", "setup", "outro")]
    written = []

    def ask(stage, vars_, **kw):  # the hook undershoots (40 of 100 words), the rest write their budget
        if stage != "section":
            return "summary"
        written.append(vars_["beat_words"])
        n = 40 if vars_["beat"].startswith("hook") else vars_["beat_words"]  # short on its retry too
        return " ".join(f"w{i}x{len(written)}" for i in range(n)) + "."

    d = Drafter(FakeRetriever(), ask, lambda: 4, cfg, [])
    story = Story("b", genre.load(cfg, "horror"), "Eli", 300, 2)
    sections = d.draft(story, beats, SourceLedger(), "outline", lambda m: None)
    budgets = [b.words for b, _ in sections]
    assert budgets[0] == 100 and budgets[1] > 100  # the later beats make up the short hook
    assert [b.words for b in beats] == [100, 100, 100]
    assert sections[1][0] is not beats[1]  # a copy: refine reads the budget from the section, not the outline


def test_prompt_filling_uses_config_values_and_leaves_unknown_placeholders():
    from ragscript import prompts
    cfg = config.load()
    out = prompts.fill("range <<sentence_range>>, pause <<max_pause>>, <<unknown>>, <<name>>", cfg, (), name="<<banned>>")
    assert out == "range 12-16, pause 1, <<unknown>>, <<banned>>"


def test_two_runs_of_the_same_brief_keep_both_files(tmp_path, monkeypatch):
    import time
    stamps = iter(["0101-000001", "0101-000002"])
    monkeypatch.setattr(time, "strftime", lambda fmt: next(stamps))
    a = write(pipeline(tmp_path))["path"]
    b = write(pipeline(tmp_path))["path"]
    assert a != b and a.exists() and b.exists()


def test_save_never_overwrites_an_earlier_script(tmp_path, monkeypatch):
    import time
    from ragscript import report
    monkeypatch.setattr(time, "strftime", lambda fmt: "0101-000001")
    a = report.save(tmp_path, "horror", 5, "A Brief!", "one", {"k": 1})
    b = report.save(tmp_path, "horror", 5, "A Brief!", "two", {"k": 2})
    assert a != b and a.read_text(encoding="utf-8") == "one" and b.read_text(encoding="utf-8") == "two"
    assert a.name.startswith("horror-5min-a-brief-") and a.with_suffix(".trace.json").exists()


def test_a_file_straight_in_data_is_skipped_with_a_warning_not_indexed_under_its_own_name(tmp_path, monkeypatch, caplog):
    from ragscript.store import Store
    cfg = ingest_cfg(tmp_path)
    (tmp_path / "data/horror").mkdir(parents=True)
    fm = "---\nsubgenre: s\ntone: t\npov: first\n---\n"
    (tmp_path / "data/stray.txt").write_text(fm + "The tide came in. " * 80, encoding="utf-8")
    (tmp_path / "data/horror/a.txt").write_text(fm + "The tide came in. " * 80, encoding="utf-8")
    st = Store(cfg)
    monkeypatch.setattr(st, "embed", lambda texts: [[1.0, 0.0] for _ in texts])
    Ingest(st, cfg).run(lambda text: "{}")
    assert st.sources() == {"horror/a.txt"} and "skipping stray.txt" in caplog.text


def test_ingest_tags_a_genre_folder_with_the_slug_the_search_uses():
    from ragscript import genre
    from ragscript.ingest import file_meta
    fm = {"subgenre": "x", "tone": "y", "pov": "z"}
    meta, _ = file_meta("True Crime/case.txt", fm, "text", "h", {"tags": {}}, None)
    assert meta["genre"] == genre.slugify("true crime") == "true-crime"


def test_only_lore_underscore_files_are_lore():
    from ragscript.ingest import kind_of
    assert kind_of("history/lore_roanoke.md", {}) == "lore"
    assert kind_of("horror/lorelei_night.txt", {}) == "scripts"
    assert kind_of("horror/notes.md", {"kind": "lore"}) == "lore"


def test_one_unreadable_file_is_skipped_and_the_rest_is_ingested(tmp_path, monkeypatch):
    from ragscript.store import Store
    cfg = ingest_cfg(tmp_path)
    (tmp_path / "data/horror").mkdir(parents=True)
    (tmp_path / "data/horror/bad.md").write_text("---\ntitle: The: Ship\n---\nx", encoding="utf-8")  # broken YAML
    (tmp_path / "data/horror/rule.md").write_text("---\nChapter One\n---\n" + "The tide came in. " * 80,
                                                   encoding="utf-8")  # a heading between rules, not front matter
    st = Store(cfg)
    monkeypatch.setattr(st, "embed", lambda texts: [[1.0, 0.0] for _ in texts])
    assert Ingest(st, cfg).run(lambda text: "{}")["scripts"] > 0
    assert st.sources() == {"horror/rule.md"}


def test_package_answers_must_hold_lists():
    import pytest
    from ragscript.pipeline import _valid_package
    _valid_package({"titles": ["A"], "tags": ["x"]})
    for bad in ({"titles": "The Ship"}, {"titles": []}, {"titles": ["A"], "tags": "ghost, sea"}):
        with pytest.raises(ValueError):
            _valid_package(bad)


def test_a_saved_script_is_measured_again_the_same_way_from_its_file_and_trace(tmp_path):
    from ragscript import report
    pl = pipeline(tmp_path)
    r = write(pl)
    again = report.measure_saved(r["path"], pl.cfg, pl.banned)
    first = r["stats"]
    assert (again.words, again.repeated_outside_setting, again.overused_words, again.detail_returns) == \
        (first.words, first.repeated_outside_setting, first.overused_words, first.detail_returns)


def test_the_report_never_lists_a_crutch_word_the_rewrite_was_told_to_keep():
    from ragscript import checks
    text = " ".join(["The lantern swung."] * 8 + ["I walked on."] * 8)
    ck = config.load()["checks"]
    assert "lantern" in dict(checks.overused_words(text, ck))
    assert "lantern" not in dict(checks.overused_words(text, ck, skip=checks.crutch_skip("a night walk", ["lantern"])))


def test_finish_cleans_the_script_on_plain_strings_without_a_pipeline():
    from ragscript.pipeline import finish
    ck = config.load()["checks"]
    para = "I walked down the cold corridor and counted every locked door on the way to the end."
    calls = []
    ask = lambda lore, s: calls.append(s) or "NO"  # noqa: E731
    out, notes = finish([para + " [S1]", para, "I left at dawn."], ck, False, {1: "lore"}, lambda m: None, ask)
    assert "[S1]" not in out and out.count("counted every locked door") == 1 and "I left at dawn." in out
    assert notes and "repeat guard" in notes[0] and not calls  # ungrounded: repeat noted, Verify never asked

    fact = "The ship sailed in 1872 [S1]. I closed the log."
    out, notes = finish([fact], ck, True, {1: "It sailed in 1872."}, lambda m: None, lambda lore, s: "NO")
    assert "{{INVENTED: The ship sailed in 1872.}}" in out and "marked 1" in notes[0]

    out, notes = finish([fact], ck, True, {}, lambda m: None, ask)  # grounded, no lore: tags stay, no Verify
    assert out == fact and notes == [] and not calls


def test_the_trace_keeps_the_budget_each_section_was_written_for(tmp_path):
    import json
    r = write(pipeline(tmp_path))
    trace = json.loads(r["path"].with_suffix(".trace.json").read_text(encoding="utf-8"))
    assert len(trace["budgets"]) == len(trace["outline"]) and all(w > 0 for w in trace["budgets"])
    assert len(trace["measure"]["refs"]) == len(set(trace["measure"]["refs"]))  # each chunk once


def test_narration_scripts_are_found_apart_from_books(tmp_path, monkeypatch):
    from ragscript.store import Store
    cfg = ingest_cfg(tmp_path)
    (tmp_path / "data/horror").mkdir(parents=True)
    book, script = "---\nsubgenre: s\ntone: t\npov: first\n---\n", "---\nsubgenre: s\ntone: t\npov: first\nform: script\n---\n"
    (tmp_path / "data/horror/novel.txt").write_text(book + "The tide rose over the pier. " * 60, encoding="utf-8")
    (tmp_path / "data/horror/other.txt").write_text(book + "A gull cried. " * 60, encoding="utf-8")  # BM25 needs 3 docs
    (tmp_path / "data/horror/horror_pier.md").write_text(script + "## Hook\nI watched the tide rise over the pier.\n",
                                                         encoding="utf-8")
    st = Store(cfg)
    monkeypatch.setattr(st, "embed", lambda texts: [[1.0, 0.0] for _ in texts])
    Ingest(st, cfg).run(lambda text: "{}")
    hits = st.lexical("scripts", "watched", 5, "horror", form="script")  # in one doc: BM25 gives words in both a negative weight
    assert [h["meta"]["source"] for h in hits] == ["horror/horror_pier.md"]
    assert not st.lexical("scripts", "watched", 5, "horror", form="book")
    assert Store.where("horror", "hook", "script") == {"$and": [{"genre": {"$in": ["horror", "any"]}},
                                                                {"beat": "hook"}, {"form": "script"}]}
    assert not Store.matches({"genre": "horror"}, "horror", form="script")


def test_style_examples_are_mostly_scripts_with_one_book_for_period():
    from ragscript.draft import Drafter
    cfg = config.load()
    script = lambda i: {"id": f"s{i}", "text": f"script {i}",  # noqa: E731
                          "meta": {"form": "script", "source": f"horror/horror_s{i}.md"}}
    book = lambda i: {"id": f"b{i}", "text": f"book {i}", "meta": {}}  # noqa: E731

    class R:
        def __init__(self, n_scripts):
            self.n = n_scripts

        def search(self, coll, q, genre, beat=None, k=4, form=None):
            pool = [script(i) for i in range(self.n)] if form == "script" else (
                [book(i) for i in range(8)] + [script(i) for i in range(self.n)])
            return pool[:k]

    texts = lambda r: [c["text"] for c in Drafter(r, None, None, cfg, [])._style("q", "horror", "hook", 4)]  # noqa: E731
    assert texts(R(5)) == ["script 0", "script 1", "script 2", "book 0"]
    assert texts(R(1)) == ["script 0", "book 0", "book 1", "book 2"]  # too few scripts: books fill the rest
    assert texts(R(0)) == ["book 0", "book 1", "book 2", "book 3"]  # a genre with no scripts works as before

    class Crowded(R):  # the real ranking: script chunks match a beat best, so they lead the unfiltered list too
        def search(self, coll, q, genre, beat=None, k=4, form=None):
            pool = [script(i) for i in range(self.n)] + ([] if form == "script" else [book(i) for i in range(8)])
            return pool[:k]

    assert texts(Crowded(12))[-1] == "book 0"  # 12 scripts per beat still leave room for the book chunk

    # an eval's retriever leaves out the brief's own example story, and every slot is still filled
    from eval.run_eval import WithoutOwnStory
    own = Drafter(WithoutOwnStory(R(5), {"horror_s0"}), None, None, cfg, [])._style("q", "horror", "hook", 4)
    assert [c["text"] for c in own] == ["script 1", "script 2", "script 3", "book 0"]


def test_the_eval_retriever_drops_only_the_briefs_own_scripts():
    from eval.run_eval import WithoutOwnStory
    chunks = [{"meta": {"form": "script", "source": "horror/horror_night_shift.md"}},
              {"meta": {"form": "script", "source": "horror/horror_snowplow.md"}},
              {"meta": {"source": "horror/horror_night_shift.md"}},  # same name but a book: kept
              {"meta": {"source": "history/lore_mary_celeste.md"}}]
    asked = []

    class R:
        def search(self, coll, q, genre, beat=None, k=4, form=None):
            asked.append(k)
            return chunks[:k]

    got = WithoutOwnStory(R(), ["horror_night_shift", "lore_mary_celeste"]).search("scripts", "q", "horror", k=3)
    assert got == chunks[1:4] and asked == [5]  # it asks for 2 more, one per name it may drop


def test_the_form_tag_is_read_whatever_its_case():
    from ragscript.ingest import file_meta
    fm = {"subgenre": "x", "tone": "y", "pov": "z", "form": " Script"}
    assert file_meta("horror/a.md", fm, "t", "h", {"tags": {}}, None)[0]["form"] == "script"


def test_hook_options_are_parsed_whatever_the_numbering():
    from ragscript.pipeline import parse_hooks
    three = ["First hook.", "Second hook.", "Third hook."]
    assert parse_hooks("1. First hook.\n2. Second hook.\n3. Third hook.") == three
    assert parse_hooks("**1.** First hook.\n**2.** Second hook.\n**3.** Third hook.") == three
    assert parse_hooks("Here are three:\n\nHook 1: First hook.\nHook 2: Second hook.\nHook 3: Third hook.") == three
    assert parse_hooks("1. **The Ticket** First hook.\n2. **Late:** Second hook.\n3. Third hook.") == three
    assert parse_hooks("1. **A hook in bold.**\n2. Second hook.") == ["A hook in bold.", "Second hook."]
    assert parse_hooks("1. The ship left in\n1872. It drifted.\n2. Second hook.") == [
        "The ship left in\n1872. It drifted.", "Second hook."]  # a year at a line start is no item number
    assert parse_hooks("Just one hook, no numbers.") == ["Just one hook, no numbers."]


def test_hook_and_ending_examples_prefer_narration_and_the_library_over_book_chapters():
    from ragscript.draft import pick
    r = config.load()["retrieval"]
    book = lambda i: {"id": f"b{i}", "text": f"Chapter {i}", "meta": {"genre": "history", "source": f"history/b{i}.txt"}}  # noqa: E731
    lib = {"id": "l0", "text": "library hook", "meta": {"genre": "any", "form": "library", "source": "hooks/hooks_openers.md"}}
    own = {"id": "s0", "text": "own story", "meta": {"genre": "history", "form": "script",
                                                    "source": "history/history_mary_celeste_archive.md"}}

    class R:
        def search(self, coll, q, genre, beat=None, k=4, form=None):  # books rank first, as in the real index
            return ([own] if form == "script" else [book(i) for i in range(6)] + [lib, own])[:k]

    from eval.run_eval import WithoutOwnStory
    no_own = WithoutOwnStory(R(), {"history_mary_celeste_archive"})
    got = [c["text"] for c in pick(no_own, "hooks", "q", "history", "hook", 4, r)]
    assert got == ["library hook", "Chapter 0", "Chapter 1", "Chapter 2"]  # the brief's own script is left out
    got = [c["text"] for c in pick(R(), "hooks", "q", "history", "hook", 4, r)]
    assert got[:2] == ["own story", "library hook"] and got[2:] == ["Chapter 0", "Chapter 1"]


def test_the_pause_rule_lives_in_one_module():
    from ragscript import genre, pauses
    cfg = config.load()
    sections = [("setup", "I walked in.\n\n[PAUSE] It was a gate."), ("reveal", "The lamp went out. [PAUSE] A shape."),
                ("outro", "I ran.\n\n[PAUSE]\n\nIt was over.")]
    kept = pauses.keep(sections, cfg)
    assert [t.count("[PAUSE]") for t in kept] == [0, 1, 0]  # only the reveal keeps its cue
    assert "It was a gate." in kept[0] and "It was over." in kept[2]  # the words stay, only the cue goes
    assert "reveal and climax" in genre.common_rule(cfg)  # the prompt names the same beats the code keeps
    assert pauses.over_limit("[PAUSE] a [PAUSE] b", cfg) == 1 and pauses.over_limit("[PAUSE] a", cfg) == 0
    assert pauses.halting("x " + "[PAUSE] y " * 11, 5, cfg) and pauses.halting("[PAUSE] y", 5, cfg) is None

def test_the_hooks_library_is_tagged_as_its_own_kind_at_ingest(tmp_path, monkeypatch):
    from ragscript.store import Store
    cfg = ingest_cfg(tmp_path)
    (tmp_path / "data/hooks").mkdir(parents=True)
    (tmp_path / "data/hooks/hooks_openers.md").write_text("TYPE: hook\nThe bell rang at midnight.\n", encoding="utf-8")
    st = Store(cfg)
    monkeypatch.setattr(st, "embed", lambda texts: [[1.0, 0.0] for _ in texts])
    Ingest(st, cfg).run(lambda text: "{}")
    metas = st.cols["hooks"].get(include=["metadatas"])["metadatas"]
    assert metas and all(m["form"] == "library" and m["genre"] == "any" for m in metas)
