"""PASDNet-DA de Yang et al. (2025): adaptação de domínio do PASDNet já treinado, com traços do Marlim sem rótulo.

O encoder mantém os pesos do sintético. Só o decoder é reajustado, com a Eq. (7) do artigo:
    ||r̂_sin − r_sin||² + λ3 D(P, Q),  D = (1/N) (Σ p log(p/q) + Σ q log(q/p)), em cada nível do decoder, menos a saída
1.500 traços sintéticos do treino do Yang, 3.500 traços do Marlim em janelas sorteadas de 512 amostras, 75 épocas.
λ3 = 10, a taxa de 10⁻⁴ e o lote de 128 são escolhas nossas: o artigo não os informa.

Os pesos congelados do paper, modelos/yang_da_seed*.pt, vieram do repositório original, onde cada semente sorteou os seus
3.500 traços do Marlim. Aqui as 3 sementes usam os 3.500 traços congelados em dados/marlim_tracos.npz.
Uso: python codigo/adaptar.py  (parte de modelos/yang_seed*.pt e grava modelos/retreino/yang_da_seed*.pt)
"""

import numpy as np
import torch
import torch.nn.functional as F

from dados import ROOT, WINDOW, training_data
from pasdnet import DEVICE, load_model, to_tensor

LAMBDA3 = 10.0
EPOCHS = 75
N_SYNTHETIC = 1500
LR = 1e-4
BATCH = 128
SEEDS = [0, 1, 2]


def encode(model, x):
    x = model.encoder[0](model.first_conv(x))
    skips = [x]
    for block in model.encoder[1:]:
        x = block(F.max_pool1d(x, kernel_size=2, stride=2))
        skips.append(x)
    return skips


def decode(model, skips):
    """Refletividade e as ativações de cada nível do decoder."""
    x = skips[-1]
    features = []
    for up_conv, block, skip in zip(model.up_convs, model.decoder, skips[-2::-1]):
        x = block(torch.cat([skip, up_conv(x)], dim=1))
        features.append(x)
    return model.output(x), features


def distribution(features, epsilon=1e-5):
    """Ativação média do lote em uma dimensão, com soma 1."""
    values = features.float().mean(dim=0).flatten() + epsilon
    return values / values.sum()


def jeffrey_divergence(source, target):
    total = 0
    for a, b in zip(source, target):
        p, q = distribution(a), distribution(b)
        total = total + ((p * torch.log(p / q)).sum() + (q * torch.log(q / p)).sum()) / len(p)
    return total


def random_windows(traces, rng):
    starts = rng.integers(traces.shape[1] - WINDOW + 1, size=len(traces))
    return np.array([trace[start : start + WINDOW] for trace, start in zip(traces, starts)])


def adapt(model, seismic, reflectivity, field):
    """Reajusta o decoder no lugar. Devolve (erro do rótulo, divergência) por época."""
    seismic, reflectivity, field = (to_tensor(x)[:, None] for x in (seismic, reflectivity, field))
    decoder = [*model.up_convs.parameters(), *model.decoder.parameters(), *model.output.parameters()]
    optimizer = torch.optim.Adam(decoder, lr=LR)
    losses = []
    for epoch in range(EPOCHS):
        model.train()
        model.encoder.eval()
        total = 0
        field_batches = torch.randperm(len(field), device=DEVICE).split(BATCH)
        order = torch.cat([torch.randperm(len(seismic), device=DEVICE) for _ in range(len(field) // len(seismic) + 1)])
        for k_field, k in zip(field_batches, order.split(BATCH)):
            optimizer.zero_grad()
            with torch.autocast(DEVICE.type, dtype=torch.bfloat16):
                with torch.no_grad():
                    source_skips, target_skips = encode(model, seismic[k]), encode(model, field[k_field])
                prediction, source = decode(model, source_skips)
                target = decode(model, target_skips)[1]
            loss_label = F.mse_loss(prediction.float(), reflectivity[k])
            loss_domain = jeffrey_divergence(source, target)
            (loss_label + LAMBDA3 * loss_domain).backward()
            optimizer.step()
            total = total + torch.stack([loss_label.detach(), loss_domain.detach()])
        losses.append((total / len(field_batches)).tolist())
    return losses


if __name__ == "__main__":
    output = ROOT / "modelos/retreino"
    output.mkdir(parents=True, exist_ok=True)
    field = np.load(ROOT / "dados/marlim_tracos.npz")["tracos"]
    scales = np.load(ROOT / "modelos/escala_campo.npy")
    for seed in SEEDS:
        rng = np.random.default_rng(seed)
        torch.manual_seed(seed)
        train = training_data("yang", rng)[0]
        selected = rng.choice(len(train["seismic"]), size=N_SYNTHETIC, replace=False)
        model = load_model(ROOT / f"modelos/yang_seed{seed}.pt")
        losses = adapt(model, train["seismic"][selected], train["reflectivity"][selected], random_windows(field / scales[seed], rng))
        torch.save(model.state_dict(), output / f"yang_da_seed{seed}.pt")
        print(f"semente {seed}: divergência {losses[0][1]:.2e} -> {losses[-1][1]:.2e}, erro do rótulo {losses[0][0]:.2e} -> {losses[-1][0]:.2e}", flush=True)
