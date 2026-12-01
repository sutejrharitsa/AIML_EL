"""Convenience alias for the optional 64-to-128 resolution experiment."""
import subprocess,sys
raise SystemExit(subprocess.call([sys.executable,"scripts/evaluate_all.py","--experiment","resolution"]))
