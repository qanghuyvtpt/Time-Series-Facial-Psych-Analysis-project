"""Simple CLI: preprocess, train, evaluate, or analyze."""
import argparse
from pathlib import Path

import numpy as np
import torch

from src.models import AdaptiveResNet50
from src.pipeline import extract_video, latent_metrics
from src.train import train_fer, train_sports, train_temporal


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--stage",required=True,choices=["preprocess","train","evaluate","analyze"])
    parser.add_argument("--task",choices=["fer","sports","temporal"],default="temporal")
    parser.add_argument("--input",required=True)
    parser.add_argument("--output",default="outputs/result.npz")
    parser.add_argument("--checkpoint")
    parser.add_argument("--faceqnet")
    parser.add_argument("--epochs",type=int,default=20)
    parser.add_argument("--sequence-length",type=int,default=30)
    parser.add_argument("--fps",type=float,default=25)
    args=parser.parse_args()
    device=torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if args.stage=="train":
        if args.task=="fer":
            print("best validation loss:",train_fer(args.input,args.output,args.epochs,device=device))
        elif args.task=="sports":
            if not args.checkpoint: parser.error("sports training needs --checkpoint FER model")
            print("best validation loss:",train_sports(args.input,args.checkpoint,args.output,args.epochs,device=device))
        else:
            train_temporal(args.input,args.output,epochs=args.epochs,length=args.sequence_length,device=device)
    elif args.stage=="preprocess":
        if not args.checkpoint or not args.faceqnet:
            parser.error("preprocess requires --checkpoint and --faceqnet TorchScript model")
        model=AdaptiveResNet50(7).to(device)
        model.load_state_dict(torch.load(args.checkpoint,map_location=device)["state_dict"])
        model.classifier=None
        qnet=torch.jit.load(args.faceqnet,map_location=device).eval()
        extract_video(args.input,args.output,model,qnet,args.fps,device)
    else:
        z=np.load(args.input)
        if isinstance(z,np.lib.npyio.NpzFile):
            if "latent" not in z: parser.error("NPZ input must contain a latent array")
            z=z["latent"]
        values=latent_metrics(z,window=args.sequence_length)
        Path(args.output).parent.mkdir(parents=True,exist_ok=True)
        np.savez(args.output,**values)
        print("Saved latent metrics to",args.output)


if __name__=="__main__":
    main()
