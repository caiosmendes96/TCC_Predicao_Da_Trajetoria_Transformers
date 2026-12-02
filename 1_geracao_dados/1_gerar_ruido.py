import random

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from perlin_noise import PerlinNoise

from config import NOISE as PASTA

TAMANHO = 369
REPETICOES = 50


def textura():
    ruidos = [PerlinNoise(octaves=random.randint(1, n)) for n in (10, 20, 30, 40)]
    img = []
    for i in range(TAMANHO):
        linha = []
        for j in range(TAMANHO):
            p = [i / TAMANHO, j / TAMANHO]
            linha.append(ruidos[0](p) + sum(random.random() * r(p) for r in ruidos[1:]))
        img.append(linha)
    return img


def main():
    PASTA.mkdir(exist_ok=True)
    n = 0
    for _ in range(REPETICOES):
        for cmap in plt.colormaps():
            plt.imshow(textura(), cmap=cmap)
            plt.axis("off")
            plt.savefig(PASTA / f"{n}.png", bbox_inches="tight", pad_inches=0)
            plt.close()
            n += 1


if __name__ == "__main__":
    main()
