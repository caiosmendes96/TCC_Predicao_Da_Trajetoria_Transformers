import numpy as np

from config import ANG_LIM, D, PARAMS, PLANO, V_LIM, X0_LIM, XI_LIM

ETAPAS = {
    "inicial": (0, 500),
    "base": (500, 2000),
    "reforco": (2000, 3000),
}

BINS = {
    "x0": np.linspace(*X0_LIM, 9),
    "ang": np.linspace(*ANG_LIM, 12),
    "xi": np.linspace(*XI_LIM, 13),
    "v": np.linspace(*V_LIM, 11),
}

INICIAL = {"seed": 0, "passo": 811}
BASE = {"seed": 2026, "candidatos": 300_000, "peso": {"xi": 1.0, "x0": 1.0, "ang": 0.7, "xi_v": 1.0, "v": 1.0}}
REFORCO = {
    "seed": 3000,
    "candidatos": 200_000,
    "peso": {"xi": 1.0, "x0": 1.0, "ang": 0.7, "v": 1.0},
    "regioes": [
        ("lenta", 350, [(1.00, 1.25)], [(0.10, 0.70)]),
        ("rapida", 150, [(1.75, 2.00)], [(0.10, 0.70)]),
        ("bordas_x", 250, [(1.25, 1.75)], [(0.10, 0.20), (0.60, 0.70)]),
        ("geral", 250, [(1.25, 1.75)], [(0.10, 0.70)]),
    ],
}


def interceptacao(x0, ang):
    return x0 + D * np.tan(np.radians(ang))


def faixa(valor, nome):
    b = BINS[nome]
    return np.clip(np.searchsorted(b, valor, side="right") - 1, 0, len(b) - 2)


def ler(arquivo):
    tabela = {}
    if arquivo.exists():
        for linha in arquivo.read_text(encoding="utf-8").splitlines():
            p = linha.split()
            if len(p) >= 4:
                tabela[int(p[0])] = tuple(float(v) for v in p[1:4])
    return tabela


def planejado(ini, fim):
    plano = ler(PLANO)
    return all(i in plano for i in range(ini, fim))


def salvar(ini, valores):
    plano = ler(PLANO)
    plano.update({ini + j: tuple(v) for j, v in enumerate(valores)})
    PLANO.parent.mkdir(parents=True, exist_ok=True)
    PLANO.write_text("".join(f"{i} {x0:.4f} {a:.3f} {v:.4f}\n" for i, (x0, a, v) in sorted(plano.items())),
                     encoding="utf-8")


def planejar_inicial(ini, fim):
    rng = np.random.default_rng(INICIAL["seed"])
    grade = [(x0, a) for x0 in 0.20 + 0.005 * np.arange(81) for a in -11 + 0.5 * np.arange(45)
             if XI_LIM[0] - 1e-9 <= interceptacao(x0, a) <= XI_LIM[1] + 1e-9]
    plano = []
    for i in range(ini, fim):
        x0, a = grade[(i * INICIAL["passo"]) % len(grade)]
        v = V_LIM[0] + (V_LIM[1] - V_LIM[0]) * ((i % 10) + rng.random()) / 10
        plano.append((x0, a, v))
    return np.array(plano)


def planejar_base(ini, fim):
    cfg = BASE
    rng = np.random.default_rng(cfg["seed"])
    params = ler(PARAMS)
    existentes = [params[i] for i in range(ini) if i in params]
    cont = {k: np.zeros(len(BINS[k]) - 1) for k in BINS}
    cont["xi_v"] = np.zeros((len(BINS["xi"]) - 1, len(BINS["v"]) - 1))

    def somar(x0, ang, v):
        bxi, bv = faixa(interceptacao(x0, ang), "xi"), faixa(v, "v")
        cont["x0"][faixa(x0, "x0")] += 1
        cont["ang"][faixa(ang, "ang")] += 1
        cont["xi"][bxi] += 1
        cont["v"][bv] += 1
        cont["xi_v"][bxi, bv] += 1

    for x0, ang, v in existentes:
        somar(x0, ang, v)
    alvo = {k: fim / cont[k].size for k in cont}

    n = cfg["candidatos"]
    x0 = rng.uniform(*X0_LIM, n * 2)
    xi = rng.uniform(*XI_LIM, n * 2)
    ang = np.degrees(np.arctan((xi - x0) / D))
    ok = (ang >= ANG_LIM[0]) & (ang <= ANG_LIM[1])
    cx0, cang = x0[ok][:n], ang[ok][:n]
    bx0, bang, bxi = faixa(cx0, "x0"), faixa(cang, "ang"), faixa(interceptacao(cx0, cang), "xi")
    usado = np.zeros(len(cx0), dtype=bool)
    p = cfg["peso"]

    plano = []
    for _ in range(fim - ini):
        d = {k: (alvo[k] - cont[k]) / alvo[k] for k in ("x0", "ang", "xi")}
        d_xiv = ((alvo["xi_v"] - cont["xi_v"]) / alvo["xi_v"]).max(axis=1)
        nota = p["x0"] * d["x0"][bx0] + p["ang"] * d["ang"][bang] + p["xi"] * d["xi"][bxi] + p["xi_v"] * d_xiv[bxi]
        nota = nota + 1e-6 * rng.random(len(nota))
        nota[usado] = -np.inf
        k = int(np.argmax(nota))
        usado[k] = True
        def_v = (alvo["xi_v"] - cont["xi_v"][bxi[k]]) / alvo["xi_v"] + p["v"] * (alvo["v"] - cont["v"]) / alvo["v"] * 0.1
        bv = int(np.argmax(def_v + 1e-9 * rng.random(len(def_v))))
        v = rng.uniform(BINS["v"][bv], BINS["v"][bv + 1])
        plano.append((cx0[k], cang[k], v))
        somar(cx0[k], cang[k], v)
    return np.array(plano)


def _sortear(rng, faixas, n):
    larg = np.array([b - a for a, b in faixas])
    qual = rng.choice(len(faixas), size=n, p=larg / larg.sum())
    return rng.uniform(np.array([faixas[k][0] for k in qual]), np.array([faixas[k][1] for k in qual]))


def _bins(faixas, passo):
    return [np.linspace(a, c, max(1, int(round((c - a) / passo))) + 1) for a, c in faixas]


def _indice(valores, lista_bins):
    idx, base = np.full(len(valores), -1), 0
    for b in lista_bins:
        dentro = (valores >= b[0] - 1e-12) & (valores <= b[-1] + 1e-12) & (idx < 0)
        k = np.clip(np.searchsorted(b, valores, side="right") - 1, 0, len(b) - 2)
        idx[dentro] = base + k[dentro]
        base += len(b) - 1
    return idx, base


def _regiao(rng, n, faixas_v, faixas_xi):
    m = REFORCO["candidatos"]
    x0 = rng.uniform(*X0_LIM, m * 3)
    xi = _sortear(rng, faixas_xi, m * 3)
    v = _sortear(rng, faixas_v, m * 3)
    ang = np.degrees(np.arctan((xi - x0) / D))
    ok = (ang >= ANG_LIM[0]) & (ang <= ANG_LIM[1])
    x0, xi, v, ang = (a[ok][:m] for a in (x0, xi, v, ang))

    b, nb = {}, {}
    b["x0"], nb["x0"] = _indice(x0, [BINS["x0"]])
    b["ang"], nb["ang"] = _indice(ang, [BINS["ang"]])
    b["xi"], nb["xi"] = _indice(xi, _bins(faixas_xi, 0.05))
    b["v"], nb["v"] = _indice(v, _bins(faixas_v, 0.05))
    cont = {k: np.zeros(nb[k]) for k in nb}
    alvo = {k: n / nb[k] for k in nb}
    usado = np.zeros(len(x0), dtype=bool)
    escolhidos = []
    for _ in range(n):
        nota = sum(REFORCO["peso"][k] * ((alvo[k] - cont[k]) / alvo[k])[b[k]] for k in nb)
        nota = nota + 1e-6 * rng.random(len(nota))
        nota[usado] = -np.inf
        j = int(np.argmax(nota))
        usado[j] = True
        escolhidos.append(j)
        for k in nb:
            cont[k][b[k][j]] += 1
    e = np.array(escolhidos)
    return np.column_stack([x0[e], ang[e], v[e]])


def planejar_reforco(ini, fim):
    rng = np.random.default_rng(REFORCO["seed"])
    novos = np.concatenate([_regiao(rng, n, fv, fxi) for _, n, fv, fxi in REFORCO["regioes"]])
    if len(novos) != fim - ini:
        raise ValueError(f"As regioes somam {len(novos)} lancamentos, mas a etapa tem {fim - ini}")
    return novos[rng.permutation(len(novos))]


PLANEJADORES = {"inicial": planejar_inicial, "base": planejar_base, "reforco": planejar_reforco}


def planejar(etapa):
    ini, fim = ETAPAS[etapa]
    salvar(ini, PLANEJADORES[etapa](ini, fim))
