"""Run from the signed-in workstation against one trusted GPU host over SSH."""

import argparse
from pathlib import Path

from rung.direct_profile import load_profile
from rung.subscription_ssh import connection as connection
from rung.subscription_ssh import run

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("host")
    parser.add_argument("remote")
    parser.add_argument("profile", type=load_profile)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--timeout", type=int, default=1200)
    parser.add_argument("--calls", type=int, default=12)
    run(**vars(parser.parse_args()))
