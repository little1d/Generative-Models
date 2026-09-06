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

- `code/Variational_Autoencoders.ipynb`: VAE on FashionMNIST
- `code/Diffusion_DDPM.ipynb`: noise-prediction DDPM with a cosine schedule
- `code/Flow_Matching.ipynb`: conditional flow matching with Heun integration
