# Brain MRI GAN (BraTS2020)

A DCGAN project for generating synthetic brain MRI slices (FLAIR) from BraTS2020 data, with:
- training and evaluation workflow in a notebook
- saved generator/discriminator checkpoints
- a Streamlit app for interactive image generation and download

## Project Structure

- `ethics_gan_mrugi.ipynb`: data prep, GAN training, FID evaluation, visual analysis
- `app.py`: Streamlit inference app using a trained generator checkpoint
- `checkpoints/`: saved model checkpoints (up to epoch 100)
- `data/`: BraTS2020 metadata and sliced `.h5` files
- `fid_eval/real`, `fid_eval/fake`: folders used for FID computation

## Requirements

Recommended Python: 3.10+

Install core dependencies:

```bash
pip install torch torchvision streamlit numpy pillow h5py pandas matplotlib tqdm pytorch-fid
```

## Run the App

```bash
streamlit run app.py
```

What it does:
- loads `checkpoints/checkpoint_epoch_100.pth`
- samples random latent vectors
- generates grayscale MRI-like images
- displays images in rows (max 5 columns per row)
- provides per-image PNG download buttons

## Train / Evaluate

Open `ethics_gan_mrugi.ipynb` and run cells in order for:
- environment setup
- dataset loading and normalization
- DCGAN training
- checkpoint saving
- sample visualization and FID calculation

## Notes

- Paths in both notebook and app are currently Windows-absolute (e.g., `C:\ethics\...`).
- Update these paths if you move the project folder.
- The Streamlit app architecture must match the generator used during training.
