"""CLI: python cli.py ingest | hooks | write | eval"""
import argparse
import logging

from ragscript.config import DURATIONS
from ragscript.pipeline import Pipeline

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", datefmt="%H:%M:%S")
logging.getLogger("httpx").setLevel(logging.WARNING)  # one line per Ollama call buries the VRAM log


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("ingest", help="index data/ (incremental)")
    for name in ("hooks", "write"):
        p = sub.add_parser(name)
        p.add_argument("brief")
        p.add_argument("--genre", required=True, help="any genre, e.g. horror, sci-fi, true crime")
        p.add_argument("--style", default="", help='optional style notes, e.g. "dry humour, short sentences"')
        if name == "write":
            p.add_argument("--minutes", type=int, choices=DURATIONS, default=10)
            p.add_argument("--hook", default="1",
                           help="the hook text printed by `hooks` (paste it in quotes), or 1-3 to generate new hooks "
                                "and use that one")
    e = sub.add_parser("eval")
    e.add_argument("--retrieval-only", action="store_true")
    e.add_argument("--ids", help="comma-separated brief ids from eval/briefs.yaml, e.g. b01,b03 (default: all)")
    e.add_argument("--minutes", type=int, choices=DURATIONS, help="write every brief at this length instead of its own")
    e.add_argument("--label", help="copy the written scripts and a stats.json to output/<label>/")
    c = sub.add_parser("compare", help="which of two eval runs wrote the better scripts (a pairwise judge)")
    c.add_argument("run_a", help="an eval --label folder under output/")
    c.add_argument("run_b", help="another eval --label folder with the same briefs")
    a = ap.parse_args()

    if a.cmd == "eval":
        from eval.run_eval import run
        ids = [x.strip() for x in a.ids.split(",") if x.strip()] if a.ids else None  # "b01, b02" works too
        return run(retrieval_only=a.retrieval_only, ids=ids, minutes=a.minutes, label=a.label)
    if a.cmd == "compare":
        from eval.run_eval import compare
        return compare(a.run_a, a.run_b)
    pl = Pipeline.from_config()
    if a.cmd == "ingest":
        print(pl.ingest())
    elif a.cmd == "hooks":
        for i, h in enumerate(pl.hooks(a.brief, a.genre, a.style), 1):
            print(f"\n{i}. {h}")
    else:
        hook = a.hook.strip()
        if hook in ("1", "2", "3"):  # a number regenerates hooks, so it is not the one an earlier `hooks` run showed
            hooks = pl.hooks(a.brief, a.genre, a.style)
            hook = hooks[min(int(hook), len(hooks)) - 1]
        print(f"Hook: {hook}\n")
        r = pl.write(a.brief, a.genre, a.minutes, hook, a.style)
        print(f"\nSaved {r['path']}  ({r['stats'].words}/{r['stats'].target_words} words)")


if __name__ == "__main__":
    main()
