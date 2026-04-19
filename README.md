# 🎨 Pix2Pix Conditional GAN: Sketch to Realistic Photo 

![PyTorch](https://img.shields.io/badge/PyTorch-%23EE4C2C.svg?style=for-the-badge&logo=PyTorch&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white)
![Hugging Face](https://img.shields.io/badge/%F0%9F%A4%97%20Hugging%20Face-Models-orange?style=for-the-badge)

A professional end-to-end implementation of the **Pix2Pix Conditional Generative Adversarial Network (cGAN)** built from scratch in PyTorch. This project transforms simple pencil sketches into fully colorized, realistic photos in real-time.

It includes a heavily documented Jupyter Notebook for training the model on Kaggle using Dual T4 GPUs, and a beautifully designed **Streamlit** web application for live inference, seamlessly connected to **Hugging Face** for dynamic model weight serving.

---

## 🌟 Live Demo / Interface

The project includes a state-of-the-art Streamlit interface featuring:
* Custom CSS styling and dark mode UI
* Real-time side-by-side inference viewer
* Dynamic weight loading from Hugging Face Hub (bypassing GitHub's 100MB limit)
* CPU-optimized denormalization and tensor conversion

*(Add your Streamlit Cloud live link here once deployed!)*

---

## 🧠 Neural Network Architecture

This model relies on the exact architecture specified in the original [Image-to-Image Translation with Conditional Adversarial Networks](https://arxiv.org/abs/1611.07004) paper:

### 1. The Generator (U-Net)
* **Structure:** An 8-level deep Encoder-Decoder architecture (`Base features: 64`).
* **Why U-Net?** Traditional Convolutional Networks lose spatial precision as they compress information. By utilizing **Skip Connections**, we bypass the bottleneck layer, appending high-resolution edge details directly from the Encoder into the Decoder.
* **Output:** A `Tanh` activation squishing predictions into the `[-1, 1]` tensor range.

### 2. The Discriminator (PatchGAN)
* **Structure:** A Markovian Discriminator with a 70x70 receptive field.
* **Why PatchGAN?** Unlike standard GAN discriminators that output a single `1` or `0` for the whole image, PatchGAN outputs a grid of probabilities (e.g., `30x30`). It classifies whether each individual *patch* of the image looks real or fake, forcing the Generator to perfect high-frequency textures (edges, microscopic details).
* **Conditioning:** It receives a `6-channel` concatenated tensor (Input Sketch + Fake/Real Photo), ensuring the output isn't just real, but *matches the original sketch explicitly*.

---

## 📉 Loss Functions

The success of Pix2Pix relies on balancing two competing loss functions:

1. **Adversarial Loss (`BCEWithLogitsLoss`)**: Forces the Generator to create photo-realistic textures that fool the Discriminator.
2. **Reconstruction Loss (`L1Loss` / Mean Absolute Error)**: Forces the Generator's output to structurally mimic the exact layout of the target ground truth photo.
   * *Formula:* $G_{loss} = GAN_{loss} + \lambda \times L1_{loss}$
   * *Note:* $\lambda$ (Lambda) is set to `100` to heavily prioritize structural accuracy alongside realism.

---

## 🚀 How To Run The App Locally

**1. Clone the repository:**
```bash
git clone https://github.com/shabanaftab01/pix2pix-sketch-to-realistic.git
cd pix2pix-sketch-to-realistic
```

**2. Install dependencies:**
```bash
pip install -r requirements.txt
```

**3. Run the Streamlit Interface:**
```bash
streamlit run app.py
```
*Note: The first time you generate an image, the app will automatically download the ~200MB generator weights from Hugging Face. Subsequent runs will use the cached model.*

---

## 📚 Repository Structure

* `Notebook_Guide.md` — The ultimate step-by-step masterclass (50+ cells) on how the GAN was built, structured for Kaggle training.
* `app.py` — The Streamlit application containing the UI, the Model architecture, and Hugging Face integration logic.
* `requirements.txt` — Dependencies for Streamlit Cloud deployment.
* `loss_curves.png` / `final_results.png` *(Generated artifacts during training)*.

---
**Developed by Shaban Aftab**
