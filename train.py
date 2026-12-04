import os
import csv
import time
import argparse
import torch
from torch.utils.data import DataLoader
import torchvision.utils as vutils

import config
from dataset import HistopathologyDataset
from diffusion import Diffusion, EMA
from models import build_model, model_args_from_config
from plot_losses import plot_losses


def save_checkpoint(path, model, ema, opt, epoch, step, model_args):
    torch.save({
        "epoch": epoch,
        "step": step,
        "model": model.state_dict(),
        "ema": ema.model.state_dict(),
        "opt": opt.state_dict(),
        "model_args": model_args,
        "timesteps": config.TIMESTEPS,
        "beta_start": config.BETA_START,
        "beta_end": config.BETA_END,
    }, path + ".tmp")
    os.replace(path + ".tmp", path)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=config.EPOCHS)
    parser.add_argument("--batch_size", type=int, default=config.BATCH_SIZE)
    parser.add_argument("--resume", type=str, default=None)
    args = parser.parse_args()

    torch.manual_seed(config.SEED)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.backends.cudnn.benchmark = True

    sample_dir = os.path.join(config.OUT_DIR, "samples")
    ckpt_dir = os.path.join(config.OUT_DIR, "checkpoints")
    os.makedirs(sample_dir, exist_ok=True)
    os.makedirs(ckpt_dir, exist_ok=True)

    data = HistopathologyDataset(config.DATA_DIR, config.IMAGE_SIZE)
    print("dataset size:", len(data))
    loader = DataLoader(data, batch_size=args.batch_size, shuffle=True,
                        num_workers=config.NUM_WORKERS, drop_last=True,
                        pin_memory=True, persistent_workers=config.NUM_WORKERS > 0)

    model_args = model_args_from_config(config)
    model = build_model(model_args).to(device)
    ema = EMA(model, config.EMA_DECAY)
    diffusion = Diffusion(config.TIMESTEPS, config.BETA_START, config.BETA_END, device)
    print("parameters: %.2fM" % (sum(p.numel() for p in model.parameters()) / 1e6))

    opt = torch.optim.AdamW(model.parameters(), lr=config.LR, weight_decay=0.0)

    start_epoch = 0
    step = 0
    if args.resume is not None:
        ckpt = torch.load(args.resume, map_location=device)
        model.load_state_dict(ckpt["model"])
        ema.model.load_state_dict(ckpt["ema"])
        opt.load_state_dict(ckpt["opt"])
        start_epoch = ckpt["epoch"] + 1
        step = ckpt["step"]
        print("resumed from", args.resume, "epoch", start_epoch, "step", step)

    gen = torch.Generator(device="cpu").manual_seed(config.SEED)
    fixed_noise = torch.randn(64, config.NC, config.IMAGE_SIZE, config.IMAGE_SIZE, generator=gen).to(device)

    log_path = os.path.join(config.OUT_DIR, "losses.csv")
    log_file = open(log_path, "a", newline="")
    log = csv.writer(log_file)
    if start_epoch == 0:
        log.writerow(["epoch", "iter", "step", "loss", "lr"])

    use_amp = device.type == "cuda"
    start_time = time.time()
    for epoch in range(start_epoch, args.epochs):
        for i, x0 in enumerate(loader):
            x0 = x0.to(device, non_blocking=True)

            lr = config.LR * min(1.0, (step + 1) / config.WARMUP_STEPS)
            for g in opt.param_groups:
                g["lr"] = lr

            with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_amp):
                loss = diffusion.loss(model, x0)

            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), config.GRAD_CLIP)
            opt.step()
            ema.update(model)
            step += 1

            log.writerow([epoch, i, step, loss.item(), lr])

            if i % 50 == 0:
                elapsed = time.time() - start_time
                print("[%d/%d][%d/%d] step %d loss %.4f lr %.2e %.1f min"
                      % (epoch, args.epochs, i, len(loader), step, loss.item(), lr, elapsed / 60), flush=True)

        log_file.flush()

        if epoch % config.SAMPLE_EVERY == 0 or epoch == args.epochs - 1:
            samples, _ = diffusion.sample(ema.model, fixed_noise, steps=config.SAMPLE_STEPS)
            vutils.save_image(samples, os.path.join(sample_dir, "epoch_%03d.png" % epoch),
                              nrow=8, normalize=True, value_range=(-1, 1))

        if (epoch + 1) % config.CHECKPOINT_EVERY == 0 or epoch == args.epochs - 1:
            save_checkpoint(os.path.join(ckpt_dir, "epoch_%03d.pt" % epoch), model, ema, opt, epoch, step, model_args)
        save_checkpoint(os.path.join(ckpt_dir, "last.pt"), model, ema, opt, epoch, step, model_args)

    log_file.close()
    plot_losses(log_path, os.path.join(config.OUT_DIR, "loss_curve.png"))
    print("done")


if __name__ == "__main__":
    main()
