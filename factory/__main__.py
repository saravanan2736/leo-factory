"""Command line:  python -m factory <command>

  tick                 check GPU job, start next episode, publish approved, handle rejected
  assemble --episodes  voice + edit + captions + thumbnails + upload to Drive for review
  publish              only the publish/reject step
  make --episode N     do one episode end to end right now (good for testing)
  status               show the status board
  check                show which tools / secrets are available

Add --mock to any command to run offline with placeholder images, beeps and a local "drive".
"""
import argparse
import sys

from .config import load_config
from .util import setup_logging


def main():
    p = argparse.ArgumentParser(prog="factory", description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", default=None)
    sub = p.add_subparsers(dest="cmd", required=True)
    for name in ("tick", "publish"):
        sub.add_parser(name).add_argument("--mock", action="store_true")
    a = sub.add_parser("assemble")
    a.add_argument("--episodes", required=True, help="comma separated ids, e.g. 1,2")
    a.add_argument("--mock", action="store_true")
    m = sub.add_parser("make")
    m.add_argument("--episode", type=int, required=True)
    m.add_argument("--mock", action="store_true")
    sub.add_parser("status")
    sub.add_parser("check")
    args = p.parse_args()

    setup_logging()
    cfg = load_config(args.config)
    from . import pipeline

    if args.cmd == "tick":
        pipeline.tick(cfg, args.mock)
    elif args.cmd == "assemble":
        if pipeline.assemble_many(args.episodes, cfg, args.mock):
            sys.exit(1)
    elif args.cmd == "publish":
        pipeline.publish(cfg, args.mock)
    elif args.cmd == "make":
        pipeline.make(args.episode, cfg, args.mock)
    elif args.cmd == "status":
        pipeline.status()
    elif args.cmd == "check":
        pipeline.check(cfg)


if __name__ == "__main__":
    main()
