import csv
import math
import pickle
import random
import shutil
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision
import torchvision.transforms.functional as TF
from tqdm import tqdm

RAIZ = Path(__file__).resolve().parents[1]

DATASET = RAIZ / "dados/cnn_fronteira"
CNN_INICIAL = RAIZ / "modelos/cnn_inicial/cnn_model.pt"
NORMALIZACAO = RAIZ / "modelos/cnn_inicial/cnn_data.pkl"
SAIDA = RAIZ / "modelos/cnn_fronteira"

CFG = SimpleNamespace(epocas=30, batch=64, lr=3e-5, peso_fronteira=3.0, peso_neg=1.5, peso_k0=2.0,
                      lambda_cons=1.0, p_aumento=0.9, p_textura=0.7, amp_textura=0.12,
                      frac_val=0.10, k_val=3, seed=0)
LIMIARES = (0.5, 0.6, 0.7, 0.75, 0.8, 0.85, 0.9, 0.95)


class CNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.embed_color = nn.Sequential(*list(torchvision.models.densenet121(weights=None).children())[:-1])
        canais = [1024, 512, 256, 128, 64, 32, 16, 8, 1]
        camadas = []
        for i, (a, b) in enumerate(zip(canais, canais[1:])):
            camadas += [nn.BatchNorm2d(a), nn.ReLU(inplace=True), nn.Conv2d(a, b, (2, 1) if i == 0 else 1, bias=False)]
        self.embed_state = nn.Sequential(*camadas)

    def forward(self, x):
        return torch.sigmoid(self.embed_state(self.embed_color(x)).view(-1, 1))


def _u(a, b, g):
    return a + (b - a) * torch.rand(1, generator=g).item()


def textura_procedural(n, H, W, g):
    S = 2 * max(H, W)
    fino = torch.randn(n, 1, S, 1, generator=g)
    medio = F.interpolate(torch.randn(n, 1, S // 8, 1, generator=g), size=(S, 1), mode="bilinear", align_corners=False)
    w_fino = torch.rand(n, 1, 1, 1, generator=g)
    veios = (w_fino * fino + (1 - w_fino) * medio).expand(n, 1, S, S).contiguous()
    ang = torch.rand(n, generator=g) * math.pi
    cos, sin = torch.cos(ang), torch.sin(ang)
    theta = torch.zeros(n, 2, 3)
    theta[:, 0, 0], theta[:, 0, 1] = cos * W / S, -sin * H / S
    theta[:, 1, 0], theta[:, 1, 1] = sin * W / S, cos * H / S
    grade = F.affine_grid(theta, (n, 1, H, W), align_corners=False)
    veios = F.grid_sample(veios, grade, mode="bilinear", padding_mode="reflection", align_corners=False)
    grao = torch.randn(n, 1, H, W, generator=g)
    manchas = F.interpolate(torch.randn(n, 1, 3, 2, generator=g), size=(H, W), mode="bicubic", align_corners=False)

    yy, xx = torch.meshgrid(torch.arange(H).float(), torch.arange(W).float(), indexing="ij")
    riscos = torch.zeros(n, 1, H, W)
    for i in range(n):
        for _ in range(int(torch.randint(0, 5, (1,), generator=g))):
            x0, y0, a = _u(0, W, g), _u(0, H, g), _u(0, math.pi, g)
            d = torch.abs((xx - x0) * math.sin(a) - (yy - y0) * math.cos(a))
            ao_longo = (xx - x0) * math.cos(a) + (yy - y0) * math.sin(a)
            mascara = (ao_longo.abs() < _u(10, 60, g) / 2).float()
            riscos[i, 0] += _u(-1, 1, g) * torch.exp(-(d / 0.6) ** 2) * mascara

    pesos = torch.rand(n, 4, 1, 1, generator=g)
    tex = pesos[:, 0:1] * veios + pesos[:, 1:2] * 0.5 * grao + pesos[:, 2:3] * manchas + pesos[:, 3:4] * 2.0 * riscos
    tex = tex - tex.mean(dim=(2, 3), keepdim=True)
    return tex / (tex.std(dim=(2, 3), keepdim=True) + 1e-6)


def aumentar(x, cfg, g):
    n, _, H, W = x.shape
    saida = []
    for xi in x:
        if torch.rand(1, generator=g).item() < cfg.p_aumento:
            if torch.rand(1, generator=g).item() < 0.3:
                xi = xi[torch.randperm(3, generator=g)]
            xi = TF.adjust_hue(xi, _u(-0.5, 0.5, g))
            xi = TF.adjust_saturation(xi, _u(0.4, 1.6, g))
            xi = TF.adjust_brightness(xi, _u(0.6, 1.4, g))
            xi = TF.adjust_contrast(xi, _u(0.6, 1.4, g))
            if torch.rand(1, generator=g).item() < 0.1:
                xi = TF.rgb_to_grayscale(xi, num_output_channels=3)
            if torch.rand(1, generator=g).item() < 0.2:
                xi = TF.gaussian_blur(xi, kernel_size=3, sigma=_u(0.3, 1.0, g))
        saida.append(xi)
    x = torch.stack(saida)
    usar = (torch.rand(n, generator=g) < cfg.p_textura).float().view(n, 1, 1, 1)
    amp = (torch.rand(n, generator=g) * cfg.amp_textura).view(n, 1, 1, 1)
    tinta = 1 + 0.15 * (torch.rand(n, 3, 1, 1, generator=g) * 2 - 1)
    x = x + (usar * amp * tinta * textura_procedural(n, H, W, g)).to(x.device)
    sigma = (torch.rand(n, generator=g) * 0.02).view(n, 1, 1, 1)
    x = x + (sigma * torch.randn(x.shape, generator=g)).to(x.device)
    return x.clamp(0.0, 1.0)


def carregar_dataset():
    with open(DATASET / "rotulos.csv", encoding="utf-8") as f:
        linhas = list(csv.DictReader(f, delimiter=";"))
    imgs = []
    for l in tqdm(linhas, desc="carregando"):
        bgr = cv2.imdecode(np.fromfile(str(DATASET / l["arquivo"]), dtype=np.uint8), cv2.IMREAD_COLOR)
        imgs.append(torch.from_numpy(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)).permute(2, 0, 1))
    col = lambda c: torch.tensor([int(l[c]) for l in linhas])
    return torch.stack(imgs).float() / 255.0, col("trajetoria"), col("offset"), col("rotulo").float()


@torch.no_grad()
def scores(model, x, mean, std, device, bs=512):
    model.eval()
    return torch.cat([model((x[i:i + bs].to(device) - mean) / std).view(-1).float().cpu()
                      for i in range(0, len(x), bs)])


def montar_val(x, traj, off, ids_val, offsets):
    limpo, aum = [], [[] for _ in range(CFG.k_val)]
    for t in ids_val.tolist():
        sel = traj == t
        if sel.sum() != len(offsets):
            continue
        seq = x[sel][torch.argsort(off[sel])]
        limpo.append(seq)
        for k in range(CFG.k_val):
            semente = 10_000 + 97 * t + k
            aum[k].append(torch.cat([aumentar(seq[j:j + 1], CFG, torch.Generator().manual_seed(semente))
                                     for j in range(len(seq))]))
    return torch.stack(limpo), [torch.stack(a) for a in aum]


def resumo_gatilho(s, offsets, limiar):
    disparou = s >= limiar
    dk = torch.tensor(offsets)[torch.argmax(disparou.int(), dim=1)].float()
    dk[~disparou.any(1)] = float("nan")
    n, d = len(dk), dk[~torch.isnan(dk)]
    return {"exato": (d == 0).sum().item() / n, "cedo2": (d <= -2).sum().item() / n,
            "sem": torch.isnan(dk).sum().item() / n}


def main():
    random.seed(CFG.seed)
    np.random.seed(CFG.seed)
    torch.manual_seed(CFG.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    SAIDA.mkdir(parents=True, exist_ok=True)

    x, traj, off, rot = carregar_dataset()
    offsets = sorted(set(off.tolist()))
    with open(NORMALIZACAO, "rb") as f:
        dados = pickle.load(f)
    shutil.copy(NORMALIZACAO, SAIDA / "cnn_data_fronteira.pkl")
    mean = torch.from_numpy(np.asarray(dados["state_mean"], np.float32).transpose(2, 0, 1)).to(device)
    std = torch.from_numpy(np.asarray(dados["state_std"], np.float32).transpose(2, 0, 1)).to(device)

    ids = torch.unique(traj)
    perm = ids[torch.randperm(len(ids), generator=torch.Generator().manual_seed(CFG.seed))]
    n_val = max(1, int(round(CFG.frac_val * len(ids))))
    ids_val, ids_tr = perm[:n_val], perm[n_val:]
    idx_tr = torch.nonzero(torch.isin(traj, ids_tr)).view(-1)
    val_limpo, val_aum = montar_val(x, traj, off, ids_val, offsets)
    nt, no = val_limpo.shape[:2]

    peso = torch.ones(len(x))
    peso[off == -1] = CFG.peso_fronteira
    peso[off <= -2] = CFG.peso_neg
    peso[off == 0] = CFG.peso_k0

    model = CNN()
    w = torch.load(CNN_INICIAL, map_location="cpu")
    w = w.get("state_dict", w)
    model.load_state_dict({k.removeprefix("module."): v for k, v in w.items()})
    model = model.to(device)

    def avaliar():
        s_l = scores(model, val_limpo.flatten(0, 1), mean, std, device).view(nt, no)
        s_a = torch.cat([scores(model, v.flatten(0, 1), mean, std, device).view(nt, no) for v in val_aum])
        melhor = (-math.inf, None)
        for lim in LIMIARES:
            rl, ra = resumo_gatilho(s_l, offsets, lim), resumo_gatilho(s_a, offsets, lim)
            nota = 0.5 * (rl["exato"] + ra["exato"] - rl["cedo2"] - ra["cedo2"] - rl["sem"] - ra["sem"])
            if nota > melhor[0]:
                melhor = (nota, lim)
        return melhor

    opt = torch.optim.Adam(model.parameters(), lr=CFG.lr)
    passos = CFG.epocas * math.ceil(len(idx_tr) / CFG.batch)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=CFG.lr, total_steps=passos, pct_start=0.1)
    bce = nn.BCELoss(reduction="none")
    g = torch.Generator().manual_seed(CFG.seed + 1)
    melhor = -9.0
    for ep in range(1, CFG.epocas + 1):
        model.train()
        ordem = idx_tr[torch.randperm(len(idx_tr), generator=g)]
        for b in tqdm(range(0, len(ordem), CFG.batch), desc=f"epoca {ep}", leave=False):
            ib = ordem[b:b + CFG.batch]
            xb, yb, wb = x[ib], rot[ib].to(device), peso[ib].to(device)
            v1 = (aumentar(xb, CFG, g).to(device) - mean) / std
            v2 = (aumentar(xb, CFG, g).to(device) - mean) / std
            p = model(torch.cat([v1, v2])).view(-1).clamp(1e-6, 1 - 1e-6)
            p1, p2 = p[:len(ib)], p[len(ib):]
            perda = 0.5 * ((bce(p1, yb) + bce(p2, yb)) * wb).mean() + CFG.lambda_cons * ((p1 - p2) ** 2).mean()
            opt.zero_grad(set_to_none=True)
            perda.backward()
            opt.step()
            sched.step()
        nota, lim = avaliar()
        print(f"epoca {ep} | nota {nota:.3f} | limiar {lim}")
        if nota > melhor:
            melhor = nota
            torch.save(model.state_dict(), SAIDA / "cnn_model_fronteira.pt")
            (SAIDA / "limiar.txt").write_text(f"{lim}\n", encoding="utf-8")


if __name__ == "__main__":
    main()
