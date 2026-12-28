"""Treina as duas redes do paper: o PASDNet do Yang e o PASDNet com a receita mista. Mesma rede, custo e épocas.

Uso: python codigo/treinar.py --recipes yang misto --seeds 0 1 2
Grava em modelos/retreino/, para não sobrescrever os pesos congelados do paper (modelos/yang_seed*.pt e misto_seed*.pt).
A escala do campo continua a de modelos/escala_campo.npy.
"""

import argparse

import numpy as np
import torch

from dados import RECIPES, ROOT, training_data
from pasdnet import DEVICE, PASDNet, predict, pretrain

OUTPUT = ROOT / "modelos/retreino"

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--recipes", nargs="+", default=RECIPES)
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    args = parser.parse_args()
    OUTPUT.mkdir(parents=True, exist_ok=True)
    for seed in args.seeds:
        for recipe in args.recipes:
            path = OUTPUT / f"{recipe}_seed{seed}.pt"
            if path.exists():
                continue
            rng = np.random.default_rng(seed)
            torch.manual_seed(seed)
            train, validation = training_data(recipe, rng)
            model = PASDNet().to(DEVICE)
            losses = pretrain(model, train)
            torch.save(model.state_dict(), path)
            prediction = predict(model, validation["seismic"])
            r = np.mean([np.corrcoef(a, b)[0, 1] for a, b in zip(prediction, validation["reflectivity"])])
            print(f"{recipe} semente {seed}: r na validação {r:.3f}, perda final {losses[-1]:.5f}", flush=True)
