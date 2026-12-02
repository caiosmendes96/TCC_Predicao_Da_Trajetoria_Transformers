import sys
from pathlib import Path

RAIZ = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RAIZ))

NOISE = RAIZ / "noise"
DADOS = RAIZ / "dados"
LANCAMENTOS = DADOS / "roll_data_vel"
PLANO = LANCAMENTOS / "plano_lancamentos.txt"
PARAMS = LANCAMENTOS / "params.txt"
PORTA = 19997

Y0, Y_LINHA = 3.15, 0.60
D = Y0 - Y_LINHA
X0_LIM = (0.20, 0.60)
ANG_LIM = (-11.0, 11.0)
XI_LIM = (0.10, 0.70)
V_LIM = (1.0, 2.0)
