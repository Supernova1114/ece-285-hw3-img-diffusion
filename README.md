# ece-285-hw3-img-diffusion

DDPM (eps-prediction UNet, linear beta schedule, EMA) trained on the Histopathology
collection of the Kaggle dataset `rushilprajapati/data-final`. Hyperparameters live in `config.py`.

## Pipeline

```bash
pip install -r requirements.txt
export KAGGLE_API_TOKEN=...            # or put it in .env/kaggle_api

python download_dataset.py             # downloads the zip, extracts only Histopathology/ -> data/histopathology
python resize_dataset.py               # -> data/histopathology_64 (64x64 PNG)
python train.py                        # -> outputs/{losses.csv,loss_curve.png,samples/,checkpoints/}
python train.py --resume outputs/checkpoints/last.pt   # continue training

python generate.py --steps 1000 --trajectory           # full DDPM sampling -> outputs/generated/
python evaluate.py --steps 100                         # FID + IS (DDIM 100 steps, 5000 samples)
python evaluate.py --mode real                         # real-vs-real reference FID/IS
python plot_losses.py
```

`--steps` below 1000 uses deterministic DDIM sampling on a timestep subsequence; 1000 uses ancestral DDPM.
