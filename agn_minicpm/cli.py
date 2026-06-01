"""
AGN CLI — command-line interface for the Artificial Glial Network.

Usage:
    agn load <model_name>          Load a model with AGN
    agn viz [--output PATH]        Generate pattern vector visualization
    agn info                       Show GPU and system info
    agn --help                     Show this help
"""

import argparse
import sys
from pathlib import Path


def cmd_info(args):
    """Show GPU and system information."""
    from agn_minicpm import gpu_info, auto_detect_device, auto_dtype
    info = gpu_info()
    device = auto_detect_device()
    dtype = auto_dtype(device)
    print(f"PyTorch: {info['pytorch_version']}")
    print(f"Device:  {device} ({info['dtype']})")
    if info['gpu_name']:
        backend = "ROCm" if info['hip_version'] else "CUDA"
        print(f"GPU:     {info['gpu_name']} ({backend})")
        print(f"Count:   {info['gpu_count']}")
    else:
        print("GPU:     none (CPU mode)")


def cmd_load(args):
    """Load a model with AGN wrapper."""
    from agn_minicpm import load_agn_model
    model, agn, tokenizer = load_agn_model(
        model_name_or_path=args.model,
        num_patterns=args.patterns,
        suppression_strength=args.strength,
        force_cpu=args.cpu,
    )
    print(f"\nAGN ready with {len(agn.agn.glial_layers)} glial layers")
    print(f"Tokenizer vocabulary size: {tokenizer.vocab_size}")
    return model, agn, tokenizer


def cmd_viz(args):
    """Generate the pattern vector visualization HTML."""
    from agn_minicpm.visualize_patterns import main as viz_main
    output = args.output or "/tmp/pattern_visualization.html"
    viz_main(output_path=output)


def cmd_train(args):
    """Run contrastive training with repulsion."""
    from agn_minicpm import load_agn_model, save_agn
    from agn_minicpm.glial_layer import AGNWrapper, SuppressionConfig
    import torch

    model, agn, tokenizer = load_agn_model(
        model_name_or_path=args.model,
        num_patterns=args.patterns,
        suppression_strength=args.strength,
    )

    # Load cross-architecture dataset
    ds = torch.load("/tmp/cross_arch_dataset.pt", map_location='cpu')
    device = "cuda" if torch.cuda.is_available() else "cpu"

    for epoch in range(args.epochs):
        for step in range(len(ds['prompts']) // 2):
            idx = (epoch * (len(ds['prompts']) // 2) + step) % len(ds['prompts'])
            is_good = (step % 2) == 0
            key = 'qwen' if is_good else 'mini_cpm'
            text = ds['model_data'][key]['text'][idx]
            input_ids = tokenizer(text, return_tensors="pt",
                                  truncation=True, max_length=192).input_ids.to(device)
            agn.hebbian_adapt_step(input_ids, lr=args.lr,
                                   repulsion_strength=args.repulsion)

    if args.save:
        save_agn(agn, args.save)
        print(f"AGN saved to {args.save}")


def main():
    parser = argparse.ArgumentParser(
        description="Artificial Glial Network (AGN) CLI",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
    agn info                          # Show system info
    agn load openbmb/MiniCPM5-1B      # Load model with AGN
    agn viz                           # Generate visualization
    agn train --epochs 30 --repulsion 0.3  # Train with repulsion
        """
    )
    sub = parser.add_subparsers(dest="command")

    # info
    p_info = sub.add_parser("info", help="Show GPU/system info")

    # load
    p_load = sub.add_parser("load", help="Load a model with AGN")
    p_load.add_argument("model", nargs="?", default="openbmb/MiniCPM5-1B")
    p_load.add_argument("--patterns", type=int, default=4)
    p_load.add_argument("--strength", type=float, default=1.0)
    p_load.add_argument("--cpu", action="store_true")

    # viz
    p_viz = sub.add_parser("viz", help="Generate pattern visualization")
    p_viz.add_argument("--output", "-o", default=None,
                       help="Output HTML path (default: /tmp/pattern_visualization.html)")

    # train
    p_train = sub.add_parser("train", help="Run contrastive training")
    p_train.add_argument("--model", default="openbmb/MiniCPM5-1B")
    p_train.add_argument("--patterns", type=int, default=4)
    p_train.add_argument("--strength", type=float, default=1.0)
    p_train.add_argument("--epochs", type=int, default=30)
    p_train.add_argument("--lr", type=float, default=0.01)
    p_train.add_argument("--repulsion", type=float, default=0.3)
    p_train.add_argument("--save", default=None,
                         help="Save trained AGN to path")

    args = parser.parse_args()

    if args.command == "info":
        cmd_info(args)
    elif args.command == "load":
        cmd_load(args)
    elif args.command == "viz":
        cmd_viz(args)
    elif args.command == "train":
        cmd_train(args)
    else:
        parser.print_help()


if __name__ == "__main__":
    main()
