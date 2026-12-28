"""PASDNet de Yang et al. (2025), Geophysics 90(3), R113–R125: rede, função de custo, treino, inferência e a inferência
simétrica da nossa proposta."""

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from tqdm import tqdm

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
LAMBDA1 = 10.0
LAMBDA2 = 1e-4
EPOCHS = 70


def double_conv(in_channels, out_channels):
    return nn.Sequential(
        nn.Conv1d(in_channels, out_channels, kernel_size=3, padding=1),
        nn.BatchNorm1d(out_channels),
        nn.ReLU(),
        nn.Conv1d(out_channels, out_channels, kernel_size=3, padding=1),
        nn.BatchNorm1d(out_channels),
        nn.ReLU(),
    )


class PASDNet(nn.Module):
    """U-Net 1D aplicada traço a traço: (lote, 1, tempo) -> refletividade (lote, 1, tempo). Tempo múltiplo de 16.
    Os canais (16 a 256) são nossos: o artigo não os informa."""

    def __init__(self, channels=(16, 32, 64, 128, 256)):
        super().__init__()
        self.first_conv = nn.Conv1d(1, channels[0], kernel_size=3, padding=1)
        self.encoder = nn.ModuleList([double_conv(channels[0], channels[0])])
        for n_in, n_out in zip(channels[:-1], channels[1:]):
            self.encoder.append(double_conv(n_in, n_out))
        self.up_convs = nn.ModuleList()
        self.decoder = nn.ModuleList()
        for n_in, n_out in zip(channels[:0:-1], channels[-2::-1]):
            self.up_convs.append(nn.ConvTranspose1d(n_in, n_out, kernel_size=2, stride=2))
            self.decoder.append(double_conv(2 * n_out, n_out))
        self.output = nn.Conv1d(channels[0], 1, kernel_size=1)

    def forward(self, x):
        x = self.encoder[0](self.first_conv(x))
        skips = [x]
        for block in self.encoder[1:]:
            x = block(F.max_pool1d(x, kernel_size=2, stride=2))
            skips.append(x)
        x = skips[-1]
        for up_conv, block, skip in zip(self.up_convs, self.decoder, skips[-2::-1]):
            x = block(torch.cat([skip, up_conv(x)], dim=1))
        return self.output(x)


def convolve_wavelet(reflectivity, wavelet):
    """Módulo direto, sem pesos treináveis. reflectivity: (lote, 1, tempo); wavelet: (lote, amostras), número ímpar."""
    batch, n_samples = wavelet.shape
    kernel = torch.flip(wavelet, dims=[1])[:, None]
    synthetic = F.conv1d(reflectivity.transpose(0, 1), kernel, padding=n_samples // 2, groups=batch)
    return synthetic.transpose(0, 1)


def pasdnet_loss(prediction, seismic, reflectivity, wavelet, lambda1=LAMBDA1, lambda2=LAMBDA2):
    """MSE(w * r̂, s) + λ1 MSE(r̂, r) + λ2 |r̂|."""
    loss_physics = F.mse_loss(convolve_wavelet(prediction, wavelet), seismic)
    loss_label = F.mse_loss(prediction, reflectivity)
    loss_sparsity = prediction.abs().mean()
    return loss_physics + lambda1 * loss_label + lambda2 * loss_sparsity


def to_tensor(data):
    return torch.tensor(np.asarray(data), dtype=torch.float32, device=DEVICE)


def pretrain(model, data, n_epochs=EPOCHS, lr=1e-3, batch_size=128):
    """data: dict com seismic (n, tempo), reflectivity (n, tempo) e wavelet (n, amostras). Devolve a perda por época."""
    seismic = to_tensor(data["seismic"])[:, None]
    reflectivity = to_tensor(data["reflectivity"])[:, None]
    wavelet = to_tensor(data["wavelet"])
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    losses = []
    for epoch in tqdm(range(n_epochs), desc="PASDNet"):
        model.train()
        epoch_loss = 0
        batches = torch.randperm(len(seismic), device=DEVICE).split(batch_size)
        for k in batches:
            optimizer.zero_grad()
            with torch.autocast(DEVICE.type, dtype=torch.bfloat16):
                prediction = model(seismic[k])
            loss = pasdnet_loss(prediction.float(), seismic[k], reflectivity[k], wavelet[k])
            loss.backward()
            optimizer.step()
            epoch_loss = epoch_loss + loss.detach()
        losses.append(epoch_loss.item() / len(batches))
    return losses


def predict(model, traces, batch_size=512):
    """traces: (traço, tempo), já divididos pela escala. Qualquer comprimento: completado até um múltiplo de 16."""
    n_samples = traces.shape[1]
    padded = np.pad(traces, ((0, 0), (0, -n_samples % 16)), mode="reflect")
    model.eval()
    reflectivity = []
    with torch.no_grad():
        for k in range(0, len(traces), batch_size):
            batch = to_tensor(padded[k : k + batch_size])[:, None]
            reflectivity.append(model(batch)[:, 0].cpu().numpy())
    return np.concatenate(reflectivity)[:, :n_samples]


def group_average(model, x):
    """Inferência simétrica: média da rede sobre a troca de polaridade e a inversão do tempo,
    (f(s) − f(−s) + R f(Rs) − R f(−Rs)) / 4, com R a inversão do tempo."""
    f = lambda y: predict(model, np.ascontiguousarray(y))
    return (f(x) - f(-x) + f(x[:, ::-1])[:, ::-1] - f(-x[:, ::-1])[:, ::-1]) / 4


def load_model(path):
    model = PASDNet().to(DEVICE)
    model.load_state_dict(torch.load(path, map_location=DEVICE))
    return model.eval()
