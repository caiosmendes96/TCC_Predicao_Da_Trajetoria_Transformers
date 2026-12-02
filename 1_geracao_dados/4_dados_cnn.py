import csv
import pickle
import cv2
import numpy as np
from tqdm import tqdm

from config import DADOS, LANCAMENTOS as PASTA

START_TIME = DADOS / "start_time_vel.pkl"
SAIDA = DADOS / "cnn_fronteira"
OFFSETS = (-3, -2, -1, 0, 1, 2)


def ler(caminho):
    dados = np.fromfile(str(caminho), dtype=np.uint8)
    return cv2.imdecode(dados, cv2.IMREAD_COLOR) if dados.size else None


def recorte_cnn(frame):
    return cv2.resize(frame[:320, :160], (40, 80), interpolation=cv2.INTER_AREA)


def main():
    with open(START_TIME, "rb") as f:
        st = np.asarray(pickle.load(f)).astype(int)
    SAIDA.mkdir(parents=True, exist_ok=True)
    linhas = []
    for i in tqdm(range(len(st))):
        if st[i] < 0:
            continue
        for off in OFFSETS:
            k = int(st[i] + off)
            img = ler(PASTA / f"img{i}" / f"{k}.png") if k >= 0 else None
            if img is None:
                continue
            nome = f"{i}_{off:+d}.png"
            (SAIDA / nome).write_bytes(cv2.imencode(".png", recorte_cnn(img))[1].tobytes())
            linhas.append([nome, i, off, k, int(off >= 0)])
    with open(SAIDA / "rotulos.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f, delimiter=";")
        w.writerow(["arquivo", "trajetoria", "offset", "frame", "rotulo"])
        w.writerows(linhas)
    print(f"{len(linhas)} recortes em {SAIDA}")


if __name__ == "__main__":
    main()
