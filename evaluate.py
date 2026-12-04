import os
import argparse
import torch
import torch.nn.functional as F
from ignite.metrics import FID, InceptionScore
from torchvision.transforms.functional import normalize
import torchvision.utils as vutils

import config
from dataset import HistopathologyDataset
from generate import load_model


def to_inception(images):
    images = (images + 1.0) / 2.0
    images = images.clamp(0.0, 1.0)
    images = F.interpolate(images, size=299, mode="bilinear", align_corners=False)
    images = normalize(images, mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    return images


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=str, default="outputs/checkpoints/last.pt")
    parser.add_argument("--mode", type=str, default="diffusion", choices=["diffusion", "real"])
    parser.add_argument("--num", type=int, default=5000)
    parser.add_argument("--steps", type=int, default=config.SAMPLE_STEPS, help="1000 = full DDPM, fewer = DDIM")
    parser.add_argument("--batch_size", type=int, default=250)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--no_ema", action="store_true")
    parser.add_argument("--tag", type=str, default=None)
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    model = None
    if args.mode == "diffusion":
        model, diffusion, ckpt = load_model(args.checkpoint, device, not args.no_ema)
        print("loaded", args.checkpoint, "epoch", ckpt["epoch"], "step", ckpt["step"])

    data = HistopathologyDataset(config.DATA_DIR, config.IMAGE_SIZE, augment=False)
    num = args.num
    if args.mode == "real":
        num = min(num, len(data) // 2)
    else:
        num = min(num, len(data))
    perm = torch.randperm(len(data))
    real_images = data.images[perm[:num]]
    other_real = data.images[perm[num:2 * num]]

    fid = FID(device=device)
    inception_score = InceptionScore(device=device)

    fake_row = None
    done = 0
    while done < num:
        b = min(args.batch_size, num - done)
        real = real_images[done:done + b].to(device).float() / 127.5 - 1.0
        if args.mode == "real":
            fake = other_real[done:done + b].to(device).float() / 127.5 - 1.0
        else:
            noise = torch.randn(b, config.NC, config.IMAGE_SIZE, config.IMAGE_SIZE, device=device)
            fake, _ = diffusion.sample(model, noise, steps=args.steps)
        if fake_row is None:
            fake_row = fake[:8].clone()

        fid.update((to_inception(fake), to_inception(real)))
        inception_score.update(to_inception(fake))

        done += b
        print(done, "/", num, flush=True)

    fid_value = fid.compute()
    is_value = inception_score.compute()
    print("mode:", args.mode)
    print("FID: %.4f" % fid_value)
    print("IS: %.4f" % is_value)

    name = args.mode
    if args.mode == "diffusion":
        name = "diffusion_steps%d" % args.steps
    if args.tag is not None:
        name = name + "_" + args.tag

    os.makedirs(config.OUT_DIR, exist_ok=True)
    f = open(os.path.join(config.OUT_DIR, "eval_" + name + ".txt"), "w")
    f.write("mode: %s\n" % args.mode)
    if args.mode == "diffusion":
        f.write("checkpoint: %s\n" % args.checkpoint)
        f.write("epoch: %d\n" % ckpt["epoch"])
        f.write("step: %d\n" % ckpt["step"])
        f.write("sampling_steps: %d\n" % args.steps)
        f.write("ema: %s\n" % (not args.no_ema))
    f.write("num_images: %d\n" % num)
    f.write("FID: %.4f\n" % fid_value)
    f.write("IS: %.4f\n" % is_value)
    f.close()

    if args.mode == "diffusion":
        real_row = real_images[:8].to(device).float() / 127.5 - 1.0
        comparison = torch.cat([real_row, fake_row])
        vutils.save_image(comparison, os.path.join(config.OUT_DIR, "comparison_grid_" + name + ".png"),
                          nrow=8, normalize=True, value_range=(-1, 1), padding=2, pad_value=1.0)


if __name__ == "__main__":
    main()
