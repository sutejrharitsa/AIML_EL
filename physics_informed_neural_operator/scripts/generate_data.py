from pathlib import Path
import argparse, sys
ROOT=Path(__file__).resolve().parents[1]; sys.path.insert(0,str(ROOT))
from src.utils.config import load_config, ensure_directories
from src.utils.seed import set_seed
from src.data.generate_data import generate_dataset

if __name__ == "__main__":
    parser=argparse.ArgumentParser(); parser.add_argument("--mode",choices=["quick","full"],default="quick"); parser.add_argument("--force",action="store_true"); args=parser.parse_args()
    cfg=load_config(args.mode); ensure_directories(cfg); set_seed(cfg["project"]["seed"])
    print(generate_dataset(cfg,args.force))
