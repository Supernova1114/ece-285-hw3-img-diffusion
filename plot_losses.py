import csv
import argparse
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def moving_average(values, window):
    out = []
    total = 0.0
    for i in range(len(values)):
        total += values[i]
        if i >= window:
            total -= values[i - window]
        count = min(i + 1, window)
        out.append(total / count)
    return out


def plot_losses(log_path, path):
    loss = []
    epochs = []
    f = open(log_path, newline="")
    for row in csv.DictReader(f):
        loss.append(float(row["loss"]))
        epochs.append(int(row["epoch"]))
    f.close()

    iters_per_epoch = 0
    for e in epochs:
        if e == epochs[0]:
            iters_per_epoch += 1
    iters_per_epoch = max(iters_per_epoch, 1)

    x = []
    for i in range(len(loss)):
        x.append(epochs[0] + i / iters_per_epoch)

    window = max(iters_per_epoch, 10)
    smooth = moving_average(loss, window)
    plt.figure(figsize=(8, 4))
    plt.plot(x, loss, color="tab:blue", alpha=0.15, linewidth=0.5, label="per iteration")
    plt.plot(x, smooth, color="tab:blue", label="moving average (1 epoch)")
    plt.xlabel("Epoch")
    plt.ylabel("MSE loss (noise prediction)")
    plt.yscale("log")
    plt.legend()
    plt.tight_layout()
    plt.savefig(path, dpi=150)
    plt.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--log", type=str, default="outputs/losses.csv")
    parser.add_argument("--out", type=str, default="outputs/loss_curve.png")
    args = parser.parse_args()
    plot_losses(args.log, args.out)
