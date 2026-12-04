import os
import argparse
import torch
import torchvision.utils as vutils

from diffusion import Diffusion
from models import build_model


def load_model(path, device, use_ema=True):
    ckpt = torch.load(path, map_location=device)
    model = build_model(ckpt["model_args"]).to(device)
    model.load_state_dict(ckpt["ema"] if use_ema else ckpt["model"])
    model.eval()
    diffusion = Diffusion(ckpt["timesteps"], ckpt["beta_start"], ckpt["beta_end"], device)
    return model, diffusion, ckpt


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=str, default="outputs/checkpoints/last.pt")
    parser.add_argument("--num", type=int, default=64)
    parser.add_argument("--steps", type=int, default=1000, help="1000 = full DDPM, fewer = DDIM")
    parser.add_argument("--batch_size", type=int, default=256)
    parser.add_argument("--out", type=str, default="outputs/generated")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--no_ema", action="store_true")
    parser.add_argument("--grid_only", action="store_true")
    parser.add_argument("--trajectory", action="store_true", help="also save a denoising-process figure")
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, diffusion, ckpt = load_model(args.checkpoint, device, not args.no_ema)
    size = ckpt["model_args"]["image_size"]
    nc = ckpt["model_args"]["nc"]
    print("loaded", args.checkpoint, "epoch", ckpt["epoch"], "step", ckpt["step"])

    os.makedirs(args.out, exist_ok=True)
    images = []
    done = 0
    while done < args.num:
        b = min(args.batch_size, args.num - done)
        noise = torch.randn(b, nc, size, size, device=device)
        x, _ = diffusion.sample(model, noise, steps=args.steps)
        images.append(x.cpu())
        done += b
        print(done, "/", args.num, flush=True)
    images = torch.cat(images)

    vutils.save_image(images[:64], os.path.join(args.out, "grid.png"),
                      nrow=8, normalize=True, value_range=(-1, 1))

    if not args.grid_only:
        for i in range(args.num):
            vutils.save_image(images[i], os.path.join(args.out, "%05d.png" % i),
                              normalize=True, value_range=(-1, 1))

    if args.trajectory:
        # rows = samples, columns = denoising progress from noise (left) to image (right)
        noise = torch.randn(8, nc, size, size, device=device)
        steps = args.steps if args.steps < diffusion.timesteps else diffusion.timesteps
        save_every = max(steps // 10, 1)
        _, traj = diffusion.sample(model, noise, steps=args.steps, save_every=save_every)
        traj = torch.stack([noise.cpu()] + [t.cpu() for t in traj], dim=1)
        traj = traj.reshape(-1, nc, size, size).clamp(-1, 1)
        vutils.save_image(traj, os.path.join(args.out, "trajectory.png"),
                          nrow=traj.size(0) // 8, normalize=True, value_range=(-1, 1))

    print("saved", args.num, "images to", args.out)


if __name__ == "__main__":
    main()
