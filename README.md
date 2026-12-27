# Generative Models

## Environment

Create the `gen` environment:

```bash
conda env create --file environment.yml
```

Activate it and register the notebook kernel:

```bash
conda activate gen
python -m ipykernel install --sys-prefix --name gen --display-name "Python (gen)"
```

Open a notebook and select the `Python (gen)` kernel. The VAE notebook logs to
SwanLab online when `SWANLAB_API_KEY` is defined in `.env`; otherwise, it uses
local mode. Run `swanlab watch swanlog` to open the local dashboard.

## Notebooks

- [变分自编码器（VAE）](code/Variational_Autoencoders.ipynb) — 生成新图只需要 Decoder，训练时为什么还要 Encoder？
  从贝叶斯推断推到 ELBO、重参数化和 FashionMNIST 的训练损失。第 5 节的两状态实验可独立运行，用来核对两个 KL。
- `code/Diffusion_DDPM.ipynb`: noise-prediction DDPM
- `code/Flow_Matching.ipynb`: conditional flow matching
