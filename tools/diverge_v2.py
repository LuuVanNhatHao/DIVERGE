"""Separate v2 entry point; v1 numerical source inventory is unchanged."""
from pathlib import Path
import sys

sys.dont_write_bytecode=True
ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT),str(ROOT/'src')]

from diverge_v2.cli import main

if __name__=='__main__':raise SystemExit(main())
