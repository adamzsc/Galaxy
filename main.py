import os
import argparse
from kcor import run_kcorrection
from crossmatch import run_crossmatch
from train import run_training_pipeline

def main():
    parser = argparse.ArgumentParser(description="Galaxy Contrastive Learning Pipeline")
    parser.add_argument("--mode", type=str, default="full", 
                        choices=["kcorr", "crossmatch", "train", "evaluate", "full"],
                        help="Pipeline stage to run")
    parser.add_argument("--input_dir", type=str, default="data", help="Path to input data directory")
    parser.add_argument("--output_dir", type=str, default="out_data", help="Path to output data directory")
    args = parser.parse_args()

    if args.mode == "kcorr" or args.mode == "full":
        input_dir = args.input_dir
        output_dir = args.output_dir
        run_kcorrection(input_dir, output_dir)

    if args.mode == "crossmatch" or args.mode == "full":
        run_crossmatch(args.input_dir, args.output_dir)

    if args.mode == "train" or args.mode == "full":
        print("Starting training pipeline...")
        run_training_pipeline(
            input_dir=args.input_dir,
            output_dir=args.output_dir,
        )

    if args.mode == "evaluate" or args.mode == "full":
        print("Starting evaluation pipeline...")
        from evaluation import run_evaluation
        run_evaluation(
            crossmatch_fits=os.path.join(args.output_dir, "out_crossmatched.fits"),
            image_dir=os.path.join(args.input_dir, "images", "images"),
            output_dir=args.output_dir
        )

if __name__ == "__main__":
    main()