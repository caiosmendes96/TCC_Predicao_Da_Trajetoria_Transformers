import copy
import csv
import json
import math
import pickle
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
import torch.nn as nn
import torchvision.transforms.functional as TF
from torchvision.io import ImageReadMode, read_image
from tqdm import tqdm

RAIZ = Path(__file__).resolve().parents[1]

PASTA_GPT = RAIZ
DADOS = RAIZ / "dados"
SAIDA = RAIZ / "modelos/transformer_kfold"

K_FOLDS = 5
FOLDS_RODAR = None
USAR_REFORCO = True
ID_REFORCO = 2000
T_MIN_P1 = 0.5

NUM_FRAMES, MAX_EP_LEN, ACTION_DIM = 10, 11, 8
COORD = {"tempo": [0, 4], "x": [1, 5], "y": [2, 6], "z": [3, 7]}
HP = {"embed_dim": 128, "n_layer": 3, "n_head": 1, "dropout": 0.0, "activation_function": "relu"}

LR_INICIAL = 3e-5
WARMUP_EPOCAS = 2.0
FATOR_REDUCAO = 1 / 3
PACIENCIA_LR = 3
MELHORA_MIN_CM = 0.02
LR_MINIMO = 3e-6
PACIENCIA_PARADA = 6
EPOCAS_MAX = 60
WEIGHT_DECAY = 1e-4
CLIP = 0.25
STD_MASCARA = 1e-4
SEED = 123
AMP = True

AUMENTO = SimpleNamespace(p_aumento=0.8, hue=0.5, saturacao=0.6, brilho=0.3, contraste=0.3,
                          perm_canais=0.5, cinza=0.2)
FAIXAS_V = [(1.00, 1.25), (1.25, 1.50), (1.50, 1.75), (1.75, 2.0001)]
_huber = nn.HuberLoss(reduction="none", delta=1.0)


def carregar_pickle(caminho):
    with open(caminho, "rb") as f:
        return pickle.load(f)


def ler_velocidades():
    with open(DADOS / "params_vel.csv", encoding="utf-8") as f:
        return {int(l["id"]): float(l["velocidade"]) for l in csv.DictReader(f, delimiter=";")}


def carregar_itens():
    st = np.asarray(carregar_pickle(DADOS / "start_time_vel.pkl")).astype(int)
    lab = np.asarray(carregar_pickle(DADOS / "label_vel.pkl"), dtype=np.float64)
    validos = set(int(i) for i in carregar_pickle(DADOS / "ids_validos_vel.pkl"))
    vel = ler_velocidades()
    itens = []
    for i in range(len(st)):
        pasta = DADOS / "roll_resize_vel" / f"img{i}"
        if (i in validos and st[i] >= 0 and np.isfinite(lab[i]).all() and lab[i, 0, 0] >= T_MIN_P1
                and 0.6 < lab[i, 0, 2] < 0.66 and np.isfinite(vel.get(i, np.nan))
                and all((pasta / f"{j}.png").is_file() for j in range(st[i], st[i] + NUM_FRAMES))):
            itens.append({"pasta": pasta, "st": int(st[i]), "label": lab[i], "id": i, "v": vel[i]})
    print(f"Lancamentos usados: {len(itens)} de {len(st)}")
    return itens


def ler_frames(it):
    return torch.stack([read_image(str(it["pasta"] / f"{j}.png"), mode=ImageReadMode.RGB)
                        for j in range(it["st"], it["st"] + NUM_FRAMES)])


def dividir_kfold(itens, k, seed):
    rng = np.random.default_rng(seed)
    faixas = {}
    for i, it in enumerate(itens):
        faixas.setdefault(min(max(int((it["v"] - 1.0) / 0.1), 0), 9), []).append(i)
    folds, desloc = [[] for _ in range(k)], 0
    for b in sorted(faixas):
        for j, i in enumerate(int(i) for i in rng.permutation(faixas[b])):
            folds[(j + desloc) % k].append(i)
        desloc += len(faixas[b])
    return [sorted(f) for f in folds]


def normalizacao(cache, ks):
    soma = soma2 = 0.0
    for k in tqdm(ks, desc="Normalizacao"):
        x = cache[k].to(torch.float64) / 255.0
        soma = soma + x.sum(0)
        soma2 = soma2 + (x ** 2).sum(0)
    total = NUM_FRAMES * len(ks)
    mean = soma / total
    std = torch.sqrt(torch.clamp(soma2 / total - mean ** 2, min=0.0)) + 1e-6
    return mean.permute(1, 2, 0).numpy(), std.permute(1, 2, 0).numpy()


def _u(a, b):
    return a + (b - a) * torch.rand(1).item()


def aumentar_aparencia(x, cfg):
    if torch.rand(1).item() < cfg.perm_canais:
        x = x[:, torch.randperm(3)]
    x = TF.adjust_hue(x, _u(-cfg.hue, cfg.hue))
    x = TF.adjust_saturation(x, _u(1 - cfg.saturacao, 1 + cfg.saturacao))
    x = TF.adjust_brightness(x, _u(1 - cfg.brilho, 1 + cfg.brilho))
    x = TF.adjust_contrast(x, _u(1 - cfg.contraste, 1 + cfg.contraste))
    if torch.rand(1).item() < cfg.cinza:
        x = x.mean(dim=1, keepdim=True).expand_as(x).contiguous()
    return x.clamp(0.0, 1.0)


class Preparo:
    def __init__(self, mean, std, mascara, am, asd, device):
        t = lambda a: torch.from_numpy(np.ascontiguousarray(a.transpose(2, 0, 1)).astype(np.float32)).to(device)
        self.mean, self.std = t(mean), t(std)
        self.mascara = torch.from_numpy(np.ascontiguousarray(mascara.transpose(2, 0, 1))).to(device)
        self.am, self.asd, self.device = am, asd, device
        self.ts = torch.arange(MAX_EP_LEN, device=device).unsqueeze(0)
        self.msk = torch.ones((1, MAX_EP_LEN), dtype=torch.long, device=device)

    def __call__(self, xu8, it, treino):
        x = xu8.to(self.device).float().div_(255.0)
        if treino and torch.rand(1).item() < AUMENTO.p_aumento:
            x = aumentar_aparencia(x, AUMENTO)
        estados = (x - self.mean) / self.std
        estados[:, self.mascara] = 0.0
        a = ((it["label"] - self.am) / self.asd).reshape(1, 1, ACTION_DIM)
        return estados.unsqueeze(0), torch.as_tensor(a, dtype=torch.float32, device=self.device)


def construir_modelo(state_dim, device):
    sys.path.insert(0, str(PASTA_GPT.resolve()))
    from GPT.models.transformer import Transformer
    return Transformer(state_dim=tuple(int(v) for v in state_dim), act_dim=ACTION_DIM, channel=3,
                       max_length=MAX_EP_LEN, max_ep_len=MAX_EP_LEN, hidden_size=HP["embed_dim"],
                       n_layer=HP["n_layer"], n_head=HP["n_head"], n_inner=3 * HP["embed_dim"],
                       activation_function=HP["activation_function"], n_positions=1024,
                       resid_pdrop=HP["dropout"], attn_pdrop=HP["dropout"]).to(device)


def bn_por_lancamento(model):
    m = copy.deepcopy(model)
    for mod in m.modules():
        if isinstance(mod, nn.modules.batchnorm._BatchNorm):
            mod.running_mean = mod.running_var = None
    return m


def perda(pred, alvo):
    el = _huber(pred, alvo)
    return el.sum(), {c: float(el[:, v].sum().item()) for c, v in COORD.items()}


def metricas(P, G, V):
    d = P - G
    p1x = np.abs(d[:, 0, 1]) * 100
    m = {"p1_x_mae_cm": float(p1x.mean()), "p1_x_p90_cm": float(np.percentile(p1x, 90)),
         "p1_x_max_cm": float(p1x.max()), "p1_x_ate_2cm": float(np.mean(p1x <= 2.0) * 100),
         "y_mae_cm": float((np.abs(d[:, :, 2]) * 100).mean()),
         "tempo_mae_ms": float((np.abs(d[:, :, 0]) * 1000).mean())}
    for lo, hi in FAIXAS_V:
        sel = (V >= lo) & (V < hi)
        if sel.any():
            m[f"p1_x_cm_v{lo:.2f}"] = float(p1x[sel].mean())
    return m


def autocast(device):
    return torch.autocast(device_type="cuda", dtype=torch.float16, enabled=AMP and device.type == "cuda")


@torch.no_grad()
def avaliar(model, cache, itens, ks, prep, device):
    model.eval()
    P, G, V, soma = [], [], [], 0.0
    for k in tqdm(ks, desc="Validacao", leave=False):
        estados, acoes = prep(cache[k], itens[k], treino=False)
        with autocast(device):
            pred = model(estados, torch.zeros_like(acoes), prep.ts, attention_mask=prep.msk).float()
        soma += float(perda(pred, acoes.reshape(-1, ACTION_DIM))[0])
        P.append(pred.double().cpu().numpy().reshape(2, 4) * prep.asd + prep.am)
        G.append(itens[k]["label"])
        V.append(itens[k]["v"])
    return {"loss": soma / len(ks), **metricas(np.stack(P), np.stack(G), np.array(V))}


def treinar_fold(itens, cache, tr_k, va_k, pasta, fold, device):
    pasta.mkdir(parents=True, exist_ok=True)
    pkl, ultimo = pasta / "data_vel.pkl", pasta / "ultimo.pt"
    retomar = ultimo.is_file() and pkl.is_file()

    if retomar:
        dados = carregar_pickle(pkl)
    else:
        mean, std = normalizacao(cache, tr_k)
        acoes = np.concatenate([itens[k]["label"] for k in tr_k], axis=0)
        dados = {"state_mean": mean, "state_std": std, "action_mean": acoes.mean(0),
                 "action_std": np.maximum(acoes.std(0), 1e-3), "mascara_baixo_std": std < STD_MASCARA,
                 "max_ep_len": MAX_EP_LEN, "action_dim": ACTION_DIM}
        with pkl.open("wb") as f:
            pickle.dump(dados, f)
        (pasta / "divisao.json").write_text(json.dumps({"treino_ids": [itens[k]["id"] for k in tr_k],
                                                        "validacao_ids": [itens[k]["id"] for k in va_k]}))
    am = np.asarray(dados["action_mean"], np.float64).reshape(-1)
    asd = np.asarray(dados["action_std"], np.float64).reshape(-1)
    prep = Preparo(dados["state_mean"], dados["state_std"], dados["mascara_baixo_std"], am, asd, device)

    model = construir_modelo(dados["state_mean"].shape, device)
    opt = torch.optim.AdamW(model.parameters(), lr=LR_INICIAL, weight_decay=WEIGHT_DECAY)
    scaler = torch.amp.GradScaler("cuda", enabled=AMP and device.type == "cuda")
    est = {"epoca": 0, "passo": 0, "melhor": math.inf, "melhor_info": None, "lr": LR_INICIAL,
           "melhor_plateau": math.inf, "sem_melhora_lr": 0, "reducoes": []}
    if retomar:
        ck = torch.load(ultimo, map_location="cpu", weights_only=False)
        model.load_state_dict(ck["model_state_dict"])
        opt.load_state_dict(ck["optimizer_state_dict"])
        scaler.load_state_dict(ck["scaler_state_dict"])
        est = ck["estado"]

    warmup = max(1, int(round(WARMUP_EPOCAS * len(tr_k))))

    def aplicar_lr():
        for g in opt.param_groups:
            g["lr"] = est["lr"] * min((est["passo"] + 1) / warmup, 1.0)

    aplicar_lr()
    historico = pasta / "historico.csv"
    for ep in range(est["epoca"] + 1, EPOCAS_MAX + 1):
        model.train()
        soma, n = 0.0, 0
        partes = dict.fromkeys(COORD, 0.0)
        for k in tqdm(np.random.permutation(tr_k), desc=f"Fold {fold} | epoca {ep}"):
            estados, acoes = prep(cache[k], itens[k], treino=True)
            with autocast(device):
                pred = model(estados, torch.zeros_like(acoes), prep.ts, attention_mask=prep.msk)
            loss, p = perda(pred.float(), acoes.reshape(-1, ACTION_DIM))
            opt.zero_grad(set_to_none=True)
            if not torch.isfinite(loss):
                continue
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), CLIP)
            scaler.step(opt)
            scaler.update()
            est["passo"] += 1
            aplicar_lr()
            soma += float(loss.item())
            n += 1
            for c in partes:
                partes[c] += p[c]

        n = max(n, 1)
        va = avaliar(bn_por_lancamento(model), cache, itens, va_k, prep, device)
        lr_ep = opt.param_groups[0]["lr"]
        print(f"Fold {fold} | epoca {ep} | lr {lr_ep:.2e} | perda treino {soma / n:.4f} | "
              f"P1 x {va['p1_x_mae_cm']:.3f} cm")

        if va["p1_x_mae_cm"] < est["melhor"]:
            est["melhor"] = va["p1_x_mae_cm"]
            est["melhor_info"] = {"melhor_epoca": ep, "val": va}
            torch.save({**HP, "model_state_dict": model.state_dict(), "epoch": ep, "val": va},
                       pasta / "transformer_melhor.pt")

        parar = False
        if est["passo"] >= warmup:
            if va["p1_x_mae_cm"] < est["melhor_plateau"] - MELHORA_MIN_CM:
                est["melhor_plateau"], est["sem_melhora_lr"] = va["p1_x_mae_cm"], 0
            else:
                est["sem_melhora_lr"] += 1
            no_minimo = est["lr"] <= LR_MINIMO * (1 + 1e-9)
            if not no_minimo and est["sem_melhora_lr"] >= PACIENCIA_LR:
                est["lr"], est["sem_melhora_lr"] = max(est["lr"] * FATOR_REDUCAO, LR_MINIMO), 0
                est["reducoes"].append({"apos_epoca": ep, "lr": est["lr"]})
                aplicar_lr()
            elif no_minimo and est["sem_melhora_lr"] >= PACIENCIA_PARADA:
                parar = True
        est["epoca"] = ep
        torch.save({"model_state_dict": model.state_dict(), "optimizer_state_dict": opt.state_dict(),
                    "scaler_state_dict": scaler.state_dict(), "estado": est}, ultimo)

        linha = {"epoch": ep, "lr": lr_ep, "online_loss": soma / n,
                 **{f"online_loss_{c}": v / n for c, v in partes.items()},
                 **{f"val_{c}": v for c, v in va.items()}}
        novo = not historico.exists()
        with historico.open("a", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(linha))
            if novo:
                w.writeheader()
            w.writerow(linha)
        if parar:
            break

    return {"fold": fold, "melhor_p1_x_cm": est["melhor"], "epocas": est["epoca"],
            "reducoes": est["reducoes"], **est["melhor_info"]}


def resumir(resultados):
    metr = ["p1_x_mae_cm", "p1_x_p90_cm", "p1_x_max_cm", "p1_x_ate_2cm", "y_mae_cm", "tempo_mae_ms"]
    linhas = [{"fold": f, "melhor_epoca": r["melhor_epoca"], **{m: r["val"][m] for m in metr}}
              for f, r in sorted(resultados.items())]
    media = {m: float(np.mean([l[m] for l in linhas])) for m in metr}
    desvio = {m: float(np.std([l[m] for l in linhas], ddof=1)) if len(linhas) > 1 else 0.0 for m in metr}
    with (SAIDA / "kfold_resumo.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(linhas[0]))
        w.writeheader()
        w.writerows(linhas)
        w.writerow({"fold": "media", **media})
        w.writerow({"fold": "desvio", **desvio})
    print(f"P1 x: {media['p1_x_mae_cm']:.3f} +- {desvio['p1_x_mae_cm']:.3f} cm ({len(linhas)} folds)")


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(SEED)
    np.random.seed(SEED)
    if device.type == "cuda":
        torch.backends.cudnn.benchmark = True

    itens = carregar_itens()
    cache = torch.empty((len(itens),) + tuple(ler_frames(itens[0]).shape), dtype=torch.uint8)
    for k, it in enumerate(tqdm(itens, desc="Carregando janelas")):
        cache[k] = ler_frames(it)
    base = [k for k, it in enumerate(itens) if it["id"] < ID_REFORCO]
    reforco = [k for k, it in enumerate(itens) if it["id"] >= ID_REFORCO] if USAR_REFORCO else []
    folds = [[base[j] for j in f] for f in dividir_kfold([itens[k] for k in base], K_FOLDS, SEED)]
    SAIDA.mkdir(parents=True, exist_ok=True)

    resultados = {}
    for f in range(1, K_FOLDS + 1):
        pasta = SAIDA / f"fold_{f}"
        fim = pasta / "concluido.json"
        if fim.is_file():
            resultados[f] = json.loads(fim.read_text(encoding="utf-8"))
            continue
        if FOLDS_RODAR is not None and f not in FOLDS_RODAR:
            continue
        va_k = folds[f - 1]
        tr_k = sorted([k for g, ks in enumerate(folds, 1) if g != f for k in ks] + reforco)
        resultados[f] = treinar_fold(itens, cache, tr_k, va_k, pasta, f, device)
        fim.write_text(json.dumps(resultados[f], indent=2, default=float), encoding="utf-8")
    if resultados:
        resumir(resultados)


if __name__ == "__main__":
    main()
