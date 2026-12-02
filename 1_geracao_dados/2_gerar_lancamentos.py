import time

from tqdm import tqdm

import config
import lancamentos
import sim

ETAPAS = ["inicial", "base", "reforco"]
TIMEOUT_S = 60


def conectar():
    sim.simxFinish(-1)
    cid = sim.simxStart("127.0.0.1", config.PORTA, True, True, 2000, 1)
    if cid == -1:
        raise SystemExit(f"Sem conexao com o CoppeliaSim (porta {config.PORTA}).")
    sim.simxStopSimulation(cid, sim.simx_opmode_blocking)
    time.sleep(0.5)
    return cid


def simular(cid, ini, fim):
    for i in tqdm(range(ini, fim)):
        (config.LANCAMENTOS / f"img{i}").mkdir(exist_ok=True)
        done = config.LANCAMENTOS / f"done{i}.txt"
        if done.exists():
            continue
        (config.LANCAMENTOS / "a.txt").write_text(str(i))
        sim.simxStartSimulation(cid, sim.simx_opmode_blocking)
        t0 = time.time()
        while not done.exists() and time.time() - t0 < TIMEOUT_S:
            time.sleep(0.2)
        sim.simxStopSimulation(cid, sim.simx_opmode_blocking)
        time.sleep(0.5)


def main():
    config.LANCAMENTOS.mkdir(parents=True, exist_ok=True)
    cid = conectar()
    for etapa in ETAPAS:
        ini, fim = lancamentos.ETAPAS[etapa]
        if not lancamentos.planejado(ini, fim):
            lancamentos.planejar(etapa)
        print(f"Etapa {etapa}: lancamentos {ini} a {fim - 1}")
        simular(cid, ini, fim)
    sim.simxFinish(cid)


if __name__ == "__main__":
    main()
