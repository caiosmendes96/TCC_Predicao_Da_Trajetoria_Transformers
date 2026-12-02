import csv
import pickle
import re
from pathlib import Path

import cv2
import numpy as np
from tqdm import tqdm

from config import DADOS as SAIDA, LANCAMENTOS as PASTA

N_JANELA = 10
OFFSETS_CNN = (-3, 2)
TAMANHO = (320, 190)
CORTE = 390


def ler_png(caminho):
    dados = np.fromfile(str(caminho), dtype=np.uint8)
    return cv2.imdecode(dados, cv2.IMREAD_UNCHANGED) if dados.size else None


def salvar_png(caminho, img):
    Path(caminho).write_bytes(cv2.imencode(".png", img)[1].tobytes())


def ler_params():
    params = {}
    for linha in (PASTA / "params.txt").read_text(encoding="utf-8", errors="ignore").splitlines():
        p = linha.split()
        if len(p) >= 4:
            params[int(p[0])] = tuple(float(v) for v in p[1:4])
    return params


def start_time(traj):
    for k, (_, x, y, _) in enumerate(traj):
        if y <= 2.907 + 0.33 * (x - 0.4):
            return k
    return -1


def rotulos(traj, k):
    rel = traj.copy()
    rel[:, 0] -= traj[k, 0]
    pontos = [l for l in rel[::-1] if -0.32 < l[1] - 0.4 < 0.32 and l[2] > 0.6][:2]
    return np.array(pontos) if len(pontos) == 2 else np.full((2, 4), np.nan)


def motivo_invalido(traj, k, lab, n_img):
    if len(traj) == 0:
        return "sem_position"
    if k < 0:
        return "nao_cruzou_regra"
    if k + OFFSETS_CNN[0] < 0:
        return "start_time_cedo_demais"
    if n_img < max(k + N_JANELA, k + OFFSETS_CNN[1] + 1):
        return "faltam_imagens"
    if np.isnan(lab).any():
        return "sem_rotulo"
    if traj[:, 2].min() > 0.6:
        return "nao_chegou_em_y0.6"
    if not 0.6 < lab[0, 2] < 0.66:
        return "P1_y_estranho"
    return ""


def main():
    ids = [int(m.group(1)) for f in PASTA.glob("position*.txt")
           if (m := re.fullmatch(r"position(\d+)\.txt", f.name))]
    n = max(ids) + 1
    params = ler_params()
    pasta_resize = SAIDA / "roll_resize_vel"

    trajetorias, sts, labels, linhas, validos = [], [], [], [], []
    for i in tqdm(range(n)):
        arq = PASTA / f"position{i}.txt"
        traj = np.loadtxt(arq, ndmin=2) if arq.exists() else np.zeros((0, 4))
        k = start_time(traj)
        lab = rotulos(traj, k) if k >= 0 else np.full((2, 4), np.nan)
        n_img = len(list((PASTA / f"img{i}").glob("*.png")))
        motivo = motivo_invalido(traj, k, lab, n_img)

        if not motivo:
            destino = pasta_resize / f"img{i}"
            destino.mkdir(parents=True, exist_ok=True)
            for f in range(k, k + N_JANELA):
                img = ler_png(PASTA / f"img{i}" / f"{f}.png")
                if img is None:
                    motivo = "png_ilegivel"
                    break
                salvar_png(destino / f"{f}.png",
                           cv2.resize(img[:CORTE], TAMANHO, interpolation=cv2.INTER_AREA))
        if not motivo:
            validos.append(i)

        trajetorias.append(traj)
        sts.append(k)
        labels.append(lab)
        x0, ang, v = params.get(i, (np.nan, np.nan, np.nan))
        linhas.append([i, x0, ang, v, k, n_img, *lab[0], int(not motivo), motivo])

    for nome, obj in (("position_vel", trajetorias), ("start_time_vel", np.array(sts)),
                      ("label_vel", np.array(labels)), ("ids_validos_vel", np.array(validos))):
        with open(SAIDA / f"{nome}.pkl", "wb") as f:
            pickle.dump(obj, f)
    with open(SAIDA / "params_vel.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f, delimiter=";")
        w.writerow(["id", "x0", "angulo", "velocidade", "start_time", "n_imagens",
                    "p1_t", "p1_x", "p1_y", "p1_z", "valido", "motivo"])
        w.writerows(linhas)
    print(f"Validos: {len(validos)} de {n}")


if __name__ == "__main__":
    main()
