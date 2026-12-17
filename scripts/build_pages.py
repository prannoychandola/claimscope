"""Assemble the static browser demo using Python's standard library."""
from pathlib import Path
import argparse
import shutil

ROOT=Path(__file__).resolve().parents[1]


def build(output):
    output=Path(output)
    shutil.copytree(ROOT/"web",output,dirs_exist_ok=True)
    (output/"data").mkdir(parents=True,exist_ok=True)
    shutil.copy2(ROOT/"data/demo_corpus.json",output/"data/demo_corpus.json")
    (output/".nojekyll").touch()


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output",type=Path,default=ROOT/"_site")
    build(parser.parse_args().output)
