"""Incremental ingestion and per-file metadata (front-matter first, then folder rules, then a cached one-time LLM tag):
read data_dir, and index only the files whose content hash changed. The ingest state (file hashes
and the LLM's cached tags) is saved after every file, so an interrupted run resumes where it stopped."""
import hashlib
import json
import logging
import re

from . import chunking, config, loaders, vram
from .genre import slugify

log = logging.getLogger("ragscript")
TAG_KEYS = ("subgenre", "tone", "pov")


def kind_of(rel: str, fm: dict) -> str:
    parts = rel.split("/")
    if parts[0] == "hooks":
        return "hooks"
    if fm.get("kind") == "lore" or parts[-1].lower().startswith("lore_"):  # "lorelei.txt" is a story
        return "lore"
    return "scripts"


def file_meta(rel: str, fm: dict, text: str, h: str, state: dict, llm_fn):
    """Returns (meta, tagged). llm_fn(prompt)->str is only called for files missing subgenre/tone/pov
    (cached by file hash). tagged=False means the tagger failed: the caller must not mark the file as ingested."""
    tagged = True
    parts = rel.split("/")
    # the same slug `genre.load` searches with: data/True Crime/ must match --genre "true crime"
    meta = {"genre": "any" if parts[0] == "hooks" else slugify(parts[0]), "source": rel}
    for k in TAG_KEYS + ("views", "retention"):
        if fm.get(k) is not None:
            meta[k] = fm[k]
    if fm.get("form") is not None:  # form: script marks a narration example; the store matches it exactly
        meta["form"] = str(fm["form"]).strip().lower()
        if meta["form"] != "script":
            log.warning("%s: front matter form: %r is not 'script'; it is used as a book", rel, fm["form"])
    if parts[0] != "hooks" and any(k not in meta for k in TAG_KEYS):
        tags = state["tags"].get(h)
        if tags is None:
            try:
                m = re.search(r"\{.*\}", llm_fn(" ".join(text.split()[:1500])), re.S)
                tags = json.loads(m.group(0))
            except Exception as e:  # Ollama down or bad JSON: index with 'unknown', retry on the next ingest
                log.warning("tagging %s failed (%s); using 'unknown', will retry next ingest", rel, e)
                tags, tagged = {}, False
            else:
                state["tags"][h] = tags
        for k in TAG_KEYS:
            meta.setdefault(k, str(tags.get(k, "unknown")))
    return meta, tagged



class Ingest:
    """Fills a Store (anything with add, remove, sources and counts) from the files in data_dir."""

    def __init__(self, store, cfg):
        self.store, self.cfg = store, cfg
        self.state_file = config.path(cfg, "state_file")

    def run(self, llm_tag_fn):
        """Index new and changed files, drop deleted ones. llm_tag_fn(text) -> JSON str, only called for files
        without subgenre/tone/pov in their front matter. Returns the collection sizes."""
        state = json.loads(self.state_file.read_text()) if self.state_file.exists() else {}
        state.setdefault("files", {})
        state.setdefault("tags", {})
        seen = set()
        for f, rel, h in self._files(config.path(self.cfg, "data_dir"), seen):
            if state["files"].get(rel) == h:
                continue
            log.info("ingesting %s", rel)
            self.store.remove(rel)
            try:
                ok = self._index_file(f, rel, h, state, llm_tag_fn)
            except Exception as e:  # one broken file (encrypted PDF, bad front matter) must not stop the whole ingest
                log.warning("skipping %s: could not read it (%s); fix it and ingest again", rel, e)
                continue
            if ok:  # an untagged file stays "changed": next ingest retries
                state["files"][rel] = h
                self._save(state)  # per file: an interrupted ingest resumes here instead of redoing everything
        self._prune(seen, state)
        self._save(state)
        vram.log_stage("ingest done")
        return self.store.counts()

    def _save(self, state):
        """Write the state through a temp file, so a kill during the write cannot leave broken JSON."""
        self.state_file.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.state_file.with_suffix(".tmp")
        tmp.write_text(json.dumps(state, indent=1))
        tmp.replace(self.state_file)

    @staticmethod
    def _files(data, seen):
        """(path, relative name, content hash) of every supported file; their names are added to `seen`."""
        for f in sorted(data.rglob("*")):
            if f.is_file() and f.suffix.lower() in loaders.SUPPORTED:
                rel = f.relative_to(data).as_posix()
                if "/" not in rel:  # the folder is the genre: a file straight in data/ would get its own file name as genre
                    log.warning("skipping %s: put it in data/<genre>/ (for example data/horror/)", rel)
                    continue
                seen.add(rel)
                yield f, rel, hashlib.sha256(f.read_bytes()).hexdigest()

    def _index_file(self, f, rel, h, state, llm_tag_fn) -> bool:
        """Chunk and add one file to its collection. False when the LLM tagger failed for it."""
        if rel.startswith("hooks/"):
            self._hooks(rel, loaders.clean(loaders.read_raw(f)))
            return True
        fm, text = loaders.load(f)
        meta, tagged = file_meta(rel, fm, text, h, state, llm_tag_fn)
        items = chunking.chunk(text, self.cfg)
        kind = kind_of(rel, fm)
        self.store.add(kind, rel, items, meta)
        if kind == "scripts" and items:
            # auto-fill the hooks library from each script's opening and closing beats
            self.store.add("hooks", rel, [("hook", items[0][1]), ("ending", items[-1][1])], meta)
        return tagged

    def _prune(self, seen, state):
        """Remove deleted files from the index; also files indexed but never recorded (tagger was down)."""
        for rel in (set(state["files"]) | self.store.sources()) - seen:
            log.info("removing deleted %s", rel)
            self.store.remove(rel)
            state["files"].pop(rel, None)

    def _hooks(self, rel, text):
        """Hand-written library: blocks separated by '---', first line 'TYPE: hook|ending'."""
        items = []
        for block in re.split(r"\n\s*---\s*\n", text):
            m = re.match(r"\s*TYPE:\s*(hook|ending)\s*\n(.+)", block, re.S | re.I)
            if m:
                items.append((m.group(1).lower(), m.group(2).strip()))
        self.store.add("hooks", rel, items, {"genre": "any", "source": rel, "form": "library"})  # written to be read aloud
