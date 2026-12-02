import json
import math
import sys
from pathlib import Path

RAIZ = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RAIZ))
import sim

CAMERA = "Vision1"
PORTA = 19997

sim.simxFinish(-1)
cid = sim.simxStart("127.0.0.1", PORTA, True, True, 5000, 5)
if cid == -1:
    raise ConnectionError("Sem conexao com o CoppeliaSim na porta 19997")

bloq = sim.simx_opmode_blocking
_, cam = sim.simxGetObjectHandle(cid, CAMERA, bloq)
_, posicao = sim.simxGetObjectPosition(cid, cam, -1, bloq)
_, orientacao = sim.simxGetObjectOrientation(cid, cam, -1, bloq)
_, angulo = sim.simxGetObjectFloatParameter(cid, cam, sim.sim_visionfloatparam_perspective_angle, bloq)
_, w = sim.simxGetObjectIntParameter(cid, cam, sim.sim_visionintparam_resolution_x, bloq)
_, h = sim.simxGetObjectIntParameter(cid, cam, sim.sim_visionintparam_resolution_y, bloq)
sim.simxFinish(cid)

fov_x = angulo if w >= h else 2 * math.atan(math.tan(angulo / 2) * w / h)
fov_y = 2 * math.atan(math.tan(fov_x / 2) * h / w)
fx, fy = w / (2 * math.tan(fov_x / 2)), h / (2 * math.tan(fov_y / 2))

dados = {
    "posicao_m": posicao,
    "orientacao_graus": [math.degrees(a) for a in orientacao],
    "resolucao_px": [w, h],
    "fov_graus": [math.degrees(fov_x), math.degrees(fov_y)],
    "fx_fy_px": [fx, fy],
    "cx_cy_px": [(w - 1) / 2, (h - 1) / 2],
}
with open(RAIZ / "parametros_camera.json", "w", encoding="utf-8") as f:
    json.dump(dados, f, indent=2)
print(json.dumps(dados, indent=2))
