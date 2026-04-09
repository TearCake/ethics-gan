import streamlit as st
import torch
import numpy as np
from PIL import Image
import io

# ---------------------------
# CONFIG
# ---------------------------
LATENT_DIM = 100
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
CHECKPOINT_PATH = r"C:\ethics\checkpoints\checkpoint_epoch_100.pth"

# ---------------------------
# DEFINE GENERATOR (MUST MATCH YOUR MODEL)
# ---------------------------
import torch.nn as nn

import torch.nn as nn

class Generator(nn.Module):
    def __init__(self, latent_dim=100, features=64):
        super().__init__()
        # input: (batch, 100, 1, 1) noise vector
        # output: (batch, 1, 128, 128) fake brain slice
        self.net = nn.Sequential(
            # block 1: 1x1 -> 4x4
            nn.ConvTranspose2d(latent_dim, features * 16, 4, 1, 0, bias=False),
            nn.BatchNorm2d(features * 16),
            nn.ReLU(True),
            # block 2: 4x4 -> 8x8
            nn.ConvTranspose2d(features * 16, features * 8, 4, 2, 1, bias=False),
            nn.BatchNorm2d(features * 8),
            nn.ReLU(True),
            # block 3: 8x8 -> 16x16
            nn.ConvTranspose2d(features * 8, features * 4, 4, 2, 1, bias=False),
            nn.BatchNorm2d(features * 4),
            nn.ReLU(True),
            # block 4: 16x16 -> 32x32
            nn.ConvTranspose2d(features * 4, features * 2, 4, 2, 1, bias=False),
            nn.BatchNorm2d(features * 2),
            nn.ReLU(True),
            # block 5: 32x32 -> 64x64
            nn.ConvTranspose2d(features * 2, features, 4, 2, 1, bias=False),
            nn.BatchNorm2d(features),
            nn.ReLU(True),
            # block 6: 64x64 -> 128x128
            nn.ConvTranspose2d(features, 1, 4, 2, 1, bias=False),
            nn.Tanh()  # output in [-1, 1] to match our normalized data
        )

    def forward(self, z):
        return self.net(z)

# ---------------------------
# LOAD MODEL
# ---------------------------
@st.cache_resource
def load_model():
    G = Generator(LATENT_DIM).to(DEVICE)
    checkpoint = torch.load(CHECKPOINT_PATH, map_location=DEVICE)
    G.load_state_dict(checkpoint['G_state'])
    G.eval()
    return G

G = load_model()

# ---------------------------
# UI
# ---------------------------
st.title("🧠 Brain Tumor MRI Generator (DCGAN)")

n = st.number_input("Enter number of images (max 10):", min_value=1, max_value=10, value=1)

if st.button("Generate Images"):
    st.write(f"Generating {n} images...")

    with torch.no_grad():
        noise = torch.randn(n, LATENT_DIM, 1, 1).to(DEVICE)
        fake_imgs = G(noise).cpu()

    max_cols = 5
    cols_per_row = min(n, max_cols)

    for row_start in range(0, n, cols_per_row):
        row_end = min(row_start + cols_per_row, n)
        cols = st.columns(cols_per_row)

        for col_idx, i in enumerate(range(row_start, row_end)):
            img = (fake_imgs[i, 0] + 1) / 2
            img = (img * 255).clamp(0, 255).byte().numpy()

            img_rgb = np.stack([img, img, img], axis=-1)
            pil_img = Image.fromarray(img_rgb)

            # Convert image to bytes for download
            buf = io.BytesIO()
            pil_img.save(buf, format="PNG")

            with cols[col_idx]:
                st.image(pil_img, caption=f"Generated Image {i+1}", use_container_width=True)
                st.download_button(
                    label=f"Download Image {i+1}",
                    data=buf.getvalue(),
                    file_name=f"fake_{i+1}.png",
                    mime="image/png",
                    key=f"download_{i+1}"
                )