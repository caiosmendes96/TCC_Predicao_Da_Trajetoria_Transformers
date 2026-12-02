from __future__ import annotations

import importlib.util
import math
import pickle
import struct
import sys
import tempfile
import time
from contextlib import contextmanager
from pathlib import Path

import cv2
import numpy as np

RAIZ = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RAIZ))

PASTA_GPT = RAIZ
CNN_MODELO = RAIZ / "modelos/cnn_fronteira/cnn_model_fronteira.pt"
CNN_DADOS = RAIZ / "modelos/cnn_fronteira/cnn_data_fronteira.pkl"
TRANSFORMER_CHECKPOINT = RAIZ / "modelos/transformer_kfold/fold_2/transformer_melhor.pt"
TRANSFORMER_DADOS = RAIZ / "modelos/transformer_kfold/fold_2/data_vel.pkl"

PORTA = 19997
OFFSET_X, Y0, Z0, Y_LINHA = 0.40, 3.15, 0.0335, 0.60
UR5_OFFSET_Z = 0.2835
LIMIAR_CNN = 0.5
FATOR_ROLAMENTO, FOLGA_S, DURACAO_MIN = 5 / 7, 0.6, 2.5
ABERTURA_GARRA_MM, DIAMETRO_BOLA_MM = 85.0, 42.0

W, H = 640, 480
CROP_H, CROP_W = 320, 160
RESIZE, CORTE = (320, 190), 390
RT_VERSAO = 12
PASTA_BUFFER = Path(tempfile.gettempdir()) / "tcc_rt_buffer"


def confirmar(rc, acao):
    if rc != sim.simx_return_ok:
        raise RuntimeError(f"{acao}: retorno Legacy={rc}")


def bytes_de(dados):
    if isinstance(dados, (bytes, bytearray, memoryview)):
        return bytes(dados)
    return np.asarray(dados, dtype=np.int16).astype(np.uint8).tobytes()


def sinal_int(cid, nome):
    rc, valor = sim.simxGetInt32Signal(cid, nome, sim.simx_opmode_blocking)
    return int(valor) if rc == sim.simx_return_ok else None


def definir_int(cid, nome, valor, esperar=False):
    modo = sim.simx_opmode_blocking if esperar else sim.simx_opmode_oneshot
    sim.simxSetInt32Signal(cid, nome, int(valor), modo)


def raw_para_bgr(raw, h=H, w=W):
    img = np.frombuffer(raw, dtype=np.uint8).reshape(h, w, 3)
    return cv2.cvtColor(np.ascontiguousarray(np.flipud(img)), cv2.COLOR_RGB2BGR)


def preparar_frame(frame):
    return cv2.resize(frame[:CORTE], RESIZE, interpolation=cv2.INTER_AREA)


def carregar_cnn(device):
    import torch
    import torch.nn as nn
    import torchvision

    class CNN(nn.Module):
        def __init__(self):
            super().__init__()
            self.embed_color = nn.Sequential(*list(torchvision.models.densenet121(weights=None).children())[:-1])
            canais = [1024, 512, 256, 128, 64, 32, 16, 8, 1]
            camadas = []
            for i, (a, b) in enumerate(zip(canais, canais[1:])):
                camadas += [nn.BatchNorm2d(a), nn.ReLU(inplace=True),
                            nn.Conv2d(a, b, (2, 1) if i == 0 else 1, bias=False)]
            self.embed_state = nn.Sequential(*camadas)

        def forward(self, x):
            return torch.sigmoid(self.embed_state(self.embed_color(x)).view(-1, 1))

    pesos = torch.load(CNN_MODELO, map_location="cpu", weights_only=True)
    pesos = pesos.get("model_state_dict", pesos.get("state_dict", pesos))
    modelo = CNN()
    modelo.load_state_dict({k.removeprefix("module."): v for k, v in pesos.items()})
    modelo.to(device).eval()
    with CNN_DADOS.open("rb") as f:
        d = pickle.load(f)
    media = torch.from_numpy(np.asarray(d["state_mean"], np.float32).transpose(2, 0, 1)).to(device)
    desvio = torch.from_numpy(np.asarray(d["state_std"], np.float32).transpose(2, 0, 1)).to(device)

    def prever(crop):
        mini = cv2.cvtColor(cv2.resize(crop, (40, 80), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB)
        x = torch.from_numpy(mini).permute(2, 0, 1).float().to(device) / 255.0
        with torch.inference_mode():
            return float(modelo(((x - media) / desvio).unsqueeze(0)).item())

    prever(np.zeros((CROP_H, CROP_W, 3), np.uint8))
    return prever


class Transformer:
    def __init__(self, device):
        import torch
        self.torch, self.device = torch, torch.device(device)
        sys.path.insert(0, str(PASTA_GPT.resolve()))
        spec = importlib.util.spec_from_file_location("transformer_rt", PASTA_GPT / "GPT" / "models" / "transformer.py")
        modulo = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(modulo)

        pacote = torch.load(TRANSFORMER_CHECKPOINT, map_location="cpu", weights_only=False)
        pesos = pacote.get("model_state_dict", pacote.get("state_dict", pacote))
        pesos = {k.removeprefix("module."): v for k, v in pesos.items()}
        dim = int(pacote.get("embed_dim", 128))
        with TRANSFORMER_DADOS.open("rb") as f:
            d = pickle.load(f)
        self.media = np.asarray(d["state_mean"], np.float32)
        self.desvio = np.asarray(d["state_std"], np.float32)
        if self.media.shape[0] == 3:
            self.media, self.desvio = self.media.transpose(1, 2, 0), self.desvio.transpose(1, 2, 0)
        self.am = np.asarray(d["action_mean"], np.float32).reshape(-1)
        self.asd = np.asarray(d["action_std"], np.float32).reshape(-1)

        self.modelo = modulo.Transformer(
            state_dim=(RESIZE[1], RESIZE[0], 3), act_dim=8, channel=3, max_length=11, max_ep_len=11,
            hidden_size=dim, n_layer=int(pacote.get("n_layer", 3)), n_head=int(pacote.get("n_head", 1)),
            n_inner=3 * dim, activation_function=str(pacote.get("activation_function", "relu")),
            n_positions=1024, resid_pdrop=0.0, attn_pdrop=0.0).to(self.device)
        self.modelo.load_state_dict(pesos)
        self.modelo.eval()
        tipos = (torch.nn.BatchNorm1d, torch.nn.BatchNorm2d)
        self.bns = [m for m in self.modelo.modules() if isinstance(m, tipos)]
        self.acoes = torch.zeros((1, 1, 8), device=self.device)
        self.tempos = torch.arange(11, device=self.device).unsqueeze(0)
        self.mascara = torch.ones((1, 11), device=self.device)
        self._forward(torch.zeros((10, 3, RESIZE[1], RESIZE[0]), device=self.device))

    @contextmanager
    def _bn_da_sequencia(self):
        for bn in self.bns:
            bn.track_running_stats = False
            bn.train(True)
        try:
            yield
        finally:
            for bn in self.bns:
                bn.train(False)
                bn.track_running_stats = True

    def _forward(self, estados):
        with self.torch.inference_mode(), self._bn_da_sequencia():
            saida = self.modelo(estados.unsqueeze(0), self.acoes, self.tempos, attention_mask=self.mascara)
        return saida.float().cpu().numpy().reshape(2, 4)

    def prever(self, frames):
        t0 = time.perf_counter()
        x = np.stack([cv2.cvtColor(f, cv2.COLOR_BGR2RGB) for f in frames]).astype(np.float32) / 255.0
        x = (x - self.media) / self.desvio
        x[:, 189] = 0.0
        estados = self.torch.from_numpy(np.ascontiguousarray(x.transpose(0, 3, 1, 2))).to(self.device)
        p = self._forward(estados) * self.asd + self.am
        return p, (time.perf_counter() - t0) * 1000


def ler_pacote_crops(cid):
    rc, dados = sim.simxGetStringSignal(cid, "TCC_RT_CROPS", sim.simx_opmode_blocking)
    if rc != sim.simx_return_ok:
        return None
    dados = bytes_de(dados)
    if len(dados) < 20:
        return None
    primeiro, qtd, _, t_agora = struct.unpack_from("<iiid", dados, 0)
    qtd = max(qtd, 0)
    meta = [struct.unpack_from("<dddd", dados, 20 + 32 * j) for j in range(qtd)]
    return primeiro, qtd, t_agora, meta, dados[20 + 32 * qtd:]


def ler_janela(cid, n):
    definir_int(cid, "TCC_RT_FULL_FROM", n, esperar=True)
    lidos, fim = [], time.monotonic() + 5.0
    while len(lidos) < 10:
        if time.monotonic() > fim:
            raise TimeoutError(f"Janela incompleta: {len(lidos)}/10 quadros")
        cont = sinal_int(cid, "TCC_RT_FULL_COUNT")
        if cont is not None and cont < 0:
            raise RuntimeError("O Lua nao conseguiu entregar a janela (buffer ou pasta)")
        while cont is not None and len(lidos) < cont:
            lidos.append((PASTA_BUFFER / f"f{len(lidos)}.raw").read_bytes())
        time.sleep(0.001)
    definir_int(cid, "TCC_RT_FULL_FROM", 0)
    return [preparar_frame(raw_para_bgr(r)) for r in lidos]


def ler_gt(cid, prazo):
    fim = time.monotonic() + prazo
    while sinal_int(cid, "TCC_FAST_GT_READY") != 1:
        if time.monotonic() > fim:
            raise TimeoutError("GT nao ficou pronto")
        time.sleep(0.02)
    rc, dados = sim.simxGetStringSignal(cid, "TCC_FAST_GT", sim.simx_opmode_blocking)
    confirmar(rc, "Receber GT")
    return np.array([[float(v) for v in l.split()] for l in bytes_de(dados).decode().splitlines()])


def chegada_real(gt):
    t, x, y = gt[:, 0], gt[:, 1], gt[:, 2]
    sel = (y >= 1.0) & (y <= 2.6)
    if sel.sum() < 10:
        return None
    return float(np.polyval(np.polyfit(y[sel], x[sel], 1), Y_LINHA)), float(np.polyval(np.polyfit(y[sel], t[sel], 1), Y_LINHA))


def enviar_ur5(cid, ident, p1):
    x, y, z = p1[1] - OFFSET_X, p1[2], p1[3] + UR5_OFFSET_Z
    msg = f"{ident}|{p1[0]:.9f}|{x:.9f}|{y:.9f}|{z:.9f}|0|5.0"
    confirmar(sim.simxSetStringSignal(cid, "TCC_UR5_CMD", msg, sim.simx_opmode_blocking), "Enviar P1 ao UR5")


def esperar_ur5(cid, ident, prazo=10.0):
    fim = time.monotonic() + prazo
    while time.monotonic() < fim:
        rc, raw = sim.simxGetStringSignal(cid, "TCC_UR5_STATUS", sim.simx_opmode_blocking)
        if rc == sim.simx_return_ok:
            estado, i, _, detalhe = bytes_de(raw).decode(errors="replace").split("|", 3)
            if int(i) == ident and estado in {"CONCLUIDO", "SEM_IK", "SEM_TEMPO", "ATRASADO", "ERRO", "OCUPADO"}:
                return estado, detalhe
        time.sleep(0.05)
    return "TIMEOUT", ""


def parar_simulacao(cid):
    sim.simxStopSimulation(cid, sim.simx_opmode_oneshot)
    fim, sem_estado = time.monotonic() + 20.0, 0
    while time.monotonic() < fim and sem_estado < 5:
        sim.simxGetPingTime(cid)
        rc, estado = sim.simxGetInMessageInfo(cid, sim.simx_headeroffset_server_state)
        if rc == 0 and not (int(estado) & 1):
            return
        sem_estado += rc != 0
        time.sleep(0.2)


def lancar(cid, bola, cnn, modelo, ident, v, x0, angulo):
    duracao = max(DURACAO_MIN, (Y0 - Y_LINHA) / (FATOR_ROLAMENTO * v) + FOLGA_S)
    a = math.radians(angulo)
    PASTA_BUFFER.mkdir(parents=True, exist_ok=True)
    for velho in PASTA_BUFFER.glob("f*.raw"):
        velho.unlink()

    sim.simxSynchronous(cid, False)
    if hasattr(sim, "sim_boolparam_realtime_simulation"):
        sim.simxSetBooleanParameter(cid, sim.sim_boolparam_realtime_simulation, True, sim.simx_opmode_blocking)
    confirmar(sim.simxSetObjectPosition(cid, bola, -1, [x0 - OFFSET_X, Y0, Z0], sim.simx_opmode_blocking), "Posicionar bola")
    for p, val in ((sim.sim_shapefloatparam_init_velocity_x, v * math.sin(a)),
                   (sim.sim_shapefloatparam_init_velocity_y, -v * math.cos(a)),
                   (sim.sim_shapefloatparam_init_velocity_z, 0.0)):
        confirmar(sim.simxSetObjectFloatParameter(cid, bola, p, val, sim.simx_opmode_blocking), "Velocidade da bola")
    sim.simxSetFloatSignal(cid, "TCC_FAST_END_TIME", duracao, sim.simx_opmode_blocking)
    confirmar(sim.simxStartSimulation(cid, sim.simx_opmode_blocking), "Iniciar simulacao")
    try:
        sim.simxSetFloatSignal(cid, "TCC_FAST_END_TIME", duracao, sim.simx_opmode_blocking)
        sim.simxSetStringSignal(cid, "TCC_RT_DIR", PASTA_BUFFER.as_posix(), sim.simx_opmode_blocking)
        fim = time.monotonic() + 5.0
        while sinal_int(cid, "TCC_RT_BRIDGE") != RT_VERSAO:
            if time.monotonic() > fim:
                raise RuntimeError("Script Lua da camera nao respondeu")
            time.sleep(0.01)
        if sinal_int(cid, "TCC_UR5_BRIDGE") != 1:
            raise RuntimeError("Script Lua do UR5 nao respondeu")

        processado, gatilho, lat_cnn = 0, None, []
        while gatilho is None:
            pac = ler_pacote_crops(cid)
            if pac is None:
                time.sleep(0.001)
                continue
            primeiro, qtd, t_agora, meta, imgs = pac
            novos = [j for j in range(qtd) if primeiro + j > processado]
            if not novos:
                if t_agora > duracao + 0.05:
                    break
                time.sleep(0.001)
                continue
            for j in novos:
                crop = raw_para_bgr(imgs[j * CROP_H * CROP_W * 3:(j + 1) * CROP_H * CROP_W * 3], CROP_H, CROP_W)
                t0 = time.perf_counter()
                score = cnn(crop)
                lat_cnn.append((time.perf_counter() - t0) * 1000)
                processado = primeiro + j
                if score >= LIMIAR_CNN:
                    gatilho = (processado, meta[j][0])
                    break
            if gatilho is None:
                definir_int(cid, "TCC_RT_ACK", processado)
        if gatilho is None:
            print("  CNN nao detectou a bola.")
            return

        frames = ler_janela(cid, gatilho[0])
        p, t_transformer = modelo.prever(frames)
        enviar_ur5(cid, ident, p[0])
        sim.simxGetPingTime(cid)
        t_envio = sim.simxGetLastCmdTime(cid) / 1000.0
        estado_ur5, detalhe = esperar_ur5(cid, ident)
        gt = ler_gt(cid, max(30.0, 4 * duracao))
    finally:
        parar_simulacao(cid)

    t_chegada_prev = gatilho[1] + p[0][0]
    print(f"  P1 previsto: x={p[0][1]:.4f} m | y={p[0][2]:.4f} m | t={p[0][0]:.3f} s")
    print(f"  CNN: {np.mean(lat_cnn):.1f} ms/quadro | Transformer: {t_transformer:.1f} ms | "
          f"gatilho->P1: {(t_envio - gatilho[1]) * 1000:.0f} ms | folga: {(t_chegada_prev - t_envio) * 1000:.0f} ms")
    print(f"  UR5: {estado_ur5} {detalhe}")
    real = chegada_real(gt)
    if real is None:
        print("  GT insuficiente para avaliar.")
        return
    x_real, t_real = real
    erro_mm = abs(p[0][1] - x_real) * 1000
    folga_mm = (ABERTURA_GARRA_MM - DIAMETRO_BOLA_MM) / 2
    if erro_mm <= folga_mm:
        garra = "entra sem encostar"
    elif erro_mm < ABERTURA_GARRA_MM / 2:
        garra = "encosta no dedo e entra"
    else:
        garra = "bate no dedo e vai para fora"
    print(f"  Real em y={Y_LINHA:.2f}: x={x_real:.4f} m | erro x={erro_mm / 10:.2f} cm | "
          f"erro t={abs(t_chegada_prev - t_real) * 1000:.0f} ms | bola: {garra}")


def pedir(texto, atual):
    r = input(f"{texto} [{atual:g}]: ").strip().replace(",", ".")
    if r.lower() in ("q", "sair"):
        raise KeyboardInterrupt
    return float(r) if r else atual


def main():
    global sim
    import sim as legacy
    import torch
    sim = legacy
    device = "cuda" if torch.cuda.is_available() else "cpu"
    cnn = carregar_cnn(device)
    modelo = Transformer(device)

    sim.simxFinish(-1)
    cid = sim.simxStart("127.0.0.1", PORTA, True, True, -8000, 5)
    if cid == -1:
        raise ConnectionError("Sem conexao com o CoppeliaSim na porta 19997")
    rc, bola = sim.simxGetObjectHandle(cid, "/ba1", sim.simx_opmode_blocking)
    confirmar(rc, "Handle da bola")
    parar_simulacao(cid)
    print(f"Pronto ({device}). Enter mantem o valor; 'q' encerra.")

    v, x0, angulo, ident = 1.5, 0.40, 0.0, 0
    try:
        while True:
            print()
            v = pedir("Velocidade inicial (1,0 a 2,0 m/s)", v)
            x0 = pedir("Posicao inicial x0 (0,20 a 0,60 m)", x0)
            angulo = pedir("Angulo de lancamento (graus)", angulo)
            ident += 1
            try:
                lancar(cid, bola, cnn, modelo, ident, v, x0, angulo)
            except Exception as exc:
                print(f"  Erro: {exc}")
    except (KeyboardInterrupt, EOFError):
        pass
    finally:
        parar_simulacao(cid)
        sim.simxFinish(cid)
        print("\nEncerrado.")


if __name__ == "__main__":
    main()
