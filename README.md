# ChangeBuilding

Official repository for **ChangeBuilding: Localization-Guided Multi-Task Learning for Building Semantic Change Detection and Captioning**.

---

## 1. Environment Installation

1. **Create and activate a Conda environment (Python 3.10 recommended):**

```bash
conda create -n changebuilding python=3.10 -y
conda activate changebuilding
```

2. **Install PyTorch (compatible with your CUDA version, e.g., CUDA 11.8 / 12.1):**

```bash
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu118
```

3. **Install required dependencies:**

```bash
pip install transformers timm einops opencv-python pillow scipy scikit-learn pycocoevalcap nltk tqdm
```

4. **Prepare pretrained weights (optional for custom training):**
   * **DINOv3:** `dinov3_vitl16_pretrain_sat493m`
   * **LLM:** `facebook/opt-2.7b`

---


---

## 2. Dataset Download

The four reconstructed **BSCDC** benchmarks (paired with directional semantic change masks and five-attribute captions) are derived from the following public datasets:

| Dataset | Original Source | Reconstructed BSCDC Dataset (Masks + Captions) |
| :--- | :--- | :--- |
| **WHU-CD** | [Official Link](https://gpcv.whu.edu.cn/data/building_dataset.html) | Google Drive / Baidu Netdisk (`<To be released>`) |
| **S2Looking** | [Official GitHub](https://github.com/S2Looking/Dataset) | Google Drive / Baidu Netdisk (`<To be released>`) |
| **SMARS** | [Official Source](https://github.com/rodriguez-carlos/SMARS) | Google Drive / Baidu Netdisk (`<To be released>`) |
| **LsSCD-Ex** | [Official Source](https://github.com/likyoo/Open-CD) | Google Drive / Baidu Netdisk (`<To be released>`) |

After downloading or preprocessing via `preprocess_data.py`, organize the datasets under a `datasets/` directory as follows:

```text
datasets/
├── WHU-CD/
├── S2Looking/
├── SMARS/
└── LsSCD-Ex/
```
