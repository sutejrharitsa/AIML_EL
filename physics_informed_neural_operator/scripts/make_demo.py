from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[1]
missing=[p.name for p in (ROOT/"outputs/checkpoints").glob("*_best.pt")]
if len(missing)<3: raise SystemExit("Please train first: python scripts/train_all.py --mode quick")
print("Checkpoints are ready. Start the demo with: streamlit run app.py")
