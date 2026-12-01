from pathlib import Path
import argparse, sys, platform
import yaml, torch
ROOT=Path(__file__).resolve().parents[1]; sys.path.insert(0,str(ROOT))

from src.utils.config import load_config, ensure_directories
from src.utils.seed import set_seed
from src.utils.device import get_device
from src.data.generate_data import generate_dataset
from src.data.dataset import create_loaders
from src.training.train_cnn import run as train_cnn
from src.training.train_fno import run as train_fno
from src.training.train_pino import run as train_pino
from src.evaluation.evaluate import evaluate_models


def main(mode="quick", resume=False):
    cfg=load_config(mode); ensure_directories(cfg); set_seed(cfg["project"]["seed"])
    device=get_device(cfg["hardware"]["device"])
    print(f"Seed: {cfg['project']['seed']} | Device: {device} | PyTorch: {torch.__version__} | CUDA: {torch.cuda.is_available()}")
    dataset=generate_dataset(cfg)
    loaders,input_norm,target_norm=create_loaders(dataset,cfg["training"]["batch_size"],cfg["training"]["num_workers"])
    first=next(iter(loaders["train"])); assert torch.isfinite(first["solution"]).all(),"Generated data contains non-finite values"
    models={}; histories={}
    for name,runner in (("cnn",train_cnn),("fno",train_fno),("pino",train_pino)):
        print(f"\nTraining {name.upper()} ({sum(1 for _ in loaders['train'].dataset)} trajectories)")
        models[name],histories[name]=runner(loaders,cfg,device,input_norm,target_norm,resume)
        expected=(len(first["input"]),cfg["data"]["time_steps"],cfg["data"]["spatial_points"])
        with torch.no_grad(): actual=models[name](first["input"].to(device),first["x"].to(device),first["nu"].to(device)).shape
        assert tuple(actual)==expected,f"{name} output {actual}, expected {expected}"
    metrics,rows=evaluate_models(models,loaders["test"],cfg,device,target_norm,histories,True)
    with (ROOT/"outputs/metrics/run_config.yaml").open("w",encoding="utf-8") as f: yaml.safe_dump(cfg,f,sort_keys=False)
    for name in models:
        reloaded=torch.load(ROOT/f"outputs/checkpoints/{name}_best.pt",map_location="cpu",weights_only=False)
        assert "model_state_dict" in reloaded
    sizes={s:len(loaders[s].dataset) for s in loaders}
    print("\n"+"="*64+"\nPHYSICS-INFORMED NEURAL OPERATOR EXPERIMENT COMPLETE\n"+"="*64)
    print(f"Device: {device}\nDataset: {dataset}\nTrain samples: {sizes['train']}\nValidation samples: {sizes['val']}\nTest samples: {sizes['test']}")
    for name in models:
        m=metrics[name]; print(f"\n{name.upper()}\nTest Relative L2: {m['relative_l2']['mean']:.6g}\nPDE Residual: {m['pde_residual']['mean']:.6g}\nInference Time: {m['inference_time']['mean_time']:.6g} s")
    print(f"\nBest checkpoints: {ROOT/'outputs/checkpoints'}\nFigures: {ROOT/'outputs/figures'}\nAnimation: {ROOT/'outputs/animations/burgers_comparison.gif'}\n\nRun dashboard:\nstreamlit run app.py\n"+"="*64)

if __name__ == "__main__":
    parser=argparse.ArgumentParser(); parser.add_argument("--mode",choices=["quick","full"],default="quick"); parser.add_argument("--resume",action="store_true",help="continue for the configured number of epochs from saved optimizer/model states"); args=parser.parse_args(); main(args.mode,args.resume)
