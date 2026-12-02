# Predição da Trajetória de uma Bola em Movimento Utilizando Transformers e Imagens RGB

Código do Trabalho de Conclusão de Curso em Engenharia de Computação (UFBA). O trabalho reproduz e
amplia, em simulação, o sistema de Lee, Oh e Moon (2024), *Catching Robot: Predicting the Trajectory
of a Rolling Ball Using Transformer*:

1. uma CNN de gatilho detecta, a cada quadro da câmera, o instante em que a bola entra na imagem;
2. um Transformer (DenseNet121 + GPT-2) recebe os 10 quadros seguintes e prevê onde e quando a bola
   cruza a linha de interceptação;
3. um UR5 com garra Robotiq 2F-85 se posiciona no ponto previsto, no CoppeliaSim.

Vídeo do teste em tempo real: https://www.youtube.com/watch?v=LPkcOxjvMjU

## Importante: dados e modelos não estão no repositório

O repositório tem só o código e as cenas. **Todos os dados, imagens, rótulos e modelos precisam ser
gerados** pelos scripts, na ordem abaixo. Nada em `noise/`, `dados/` ou `modelos/` é versionado.

| Arquivo ou pasta gerada | Gerado por | Usado por |
|---|---|---|
| `noise/*.png` | `1_gerar_ruido.py` | cena de geração (fundo e bola) |
| `dados/roll_data_vel/plano_lancamentos.txt` | `2_gerar_lancamentos.py` | `lancamento_bola.lua` |
| `dados/roll_data_vel/img<i>/<k>.png`, `position<i>.txt`, `params.txt`, `done<i>.txt` | `2_gerar_lancamentos.py` + cena | passos 3 e 4 |
| `dados/start_time_vel.pkl`, `label_vel.pkl`, `position_vel.pkl`, `ids_validos_vel.pkl`, `params_vel.csv`, `roll_resize_vel/` | `3_preprocessamento.py` | passos 4 e 6 |
| `dados/cnn_fronteira/` | `4_dados_cnn.py` | passo 5 |
| `modelos/cnn_fronteira/cnn_model_fronteira.pt` e `cnn_data_fronteira.pkl` | `5_treinar_cnn.py` | passo 7 |
| `modelos/transformer_kfold/fold_<k>/transformer_melhor.pt`, `data_vel.pkl`, `historico.csv` | `6_treinar_transformer.py` | passo 7 |

Os `.pkl` de normalização (`cnn_data_fronteira.pkl` e `data_vel.pkl`) guardam as médias e os desvios
das imagens e dos rótulos e são obrigatórios junto com o modelo correspondente: sem eles, a saída do
Transformer não pode ser convertida de volta para segundos e metros.

## Fluxograma

```mermaid
flowchart TD
    subgraph G1[1_geracao_dados]
        A[1_gerar_ruido.py] --> B[2_gerar_lancamentos.py<br/>inicial → base → reforco]
        B --> C[3_preprocessamento.py]
        C --> D[4_dados_cnn.py]
    end
    subgraph G2[2_treinamento]
        E[5_treinar_cnn.py]
        F[6_treinar_transformer.py]
    end
    subgraph G3[3_teste]
        G[7_tempo_real.py]
    end
    D --> E
    C --> F
    E --> G
    F --> G
```

## Estrutura

```
├── 1_geracao_dados/
│   ├── config.py                caminhos, porta e geometria da mesa
│   ├── lancamentos.py           planejamento dos lançamentos por etapa
│   ├── 1_gerar_ruido.py         texturas de ruído de Perlin
│   ├── 2_gerar_lancamentos.py   planeja e executa os lançamentos no CoppeliaSim
│   ├── 3_preprocessamento.py    start time, rótulos P1 e P2 e janelas de 10 quadros
│   ├── 4_dados_cnn.py           recortes k*-3 a k*+2 para a CNN de gatilho
│   ├── cena_geracao_dados.ttt   cena da geração (mesa, bola e câmera)
│   └── lancamento_bola.lua      script da bola
├── 2_treinamento/
│   ├── 5_treinar_cnn.py         treino da CNN de gatilho
│   └── 6_treinar_transformer.py treino do Transformer com validação cruzada (5 folds)
├── 3_teste/
│   ├── 7_tempo_real.py          sistema completo em tempo real com o UR5
│   ├── cena_teste.ttt           cena do teste (mesa, bola, câmera e UR5)
│   ├── camera_tempo_real.lua    script da câmera
│   ├── ur5_posicionamento.lua   script do UR5 (cinemática inversa DLS)
│   └── parametros_camera.py     lê pose, campo de visão e distância focal da câmera
├── sim.py, simConst.py          API remota (Legacy) do CoppeliaSim
└── requirements.txt
```

Os caminhos de `noise/`, `dados/`, `modelos/` e `GPT/` são sempre relativos à raiz do repositório, então
os scripts podem ser executados de qualquer pasta.

## Requisitos

- **CoppeliaSim 4.x** com a API remota antiga (*Legacy Remote API*) na porta 19997.
- **Biblioteca `remoteApi`**: copie `remoteApi.dll` (Windows), `remoteApi.so` (Linux) ou
  `remoteApi.dylib` (macOS) da instalação do CoppeliaSim
  (`programming/legacyRemoteApi/remoteApiBindings/lib/`) para a raiz do repositório, junto de `sim.py`.
- **Pasta `GPT/`** do repositório dos autores,
  [ILRM1/robotic-manipulator](https://github.com/ILRM1/robotic-manipulator) (licença MIT), copiada para
  a raiz. Ela contém a rede de *embeddings* e a GPT-2 usadas nos passos 6 e 7.
- **CNN inicial** para o passo 5: `modelos/cnn_inicial/cnn_model.pt` e `modelos/cnn_inicial/cnn_data.pkl`,
  treinados com o código de CNN dos autores. O passo 5 faz o ajuste fino a partir dela.
- **Python 3.10+** e `pip install -r requirements.txt`. A versão do `transformers` precisa ser
  compatível com a pasta `GPT/` (os autores usaram a 4.5.1). O treino do Transformer foi feito com GPU.

## 1. Geração dos dados

### 1. Ruído de Perlin

```
python 1_geracao_dados/1_gerar_ruido.py
```

### 2. Lançamentos

Abra `1_geracao_dados/cena_geracao_dados.ttt` no CoppeliaSim e rode:

```
python 1_geracao_dados/2_gerar_lancamentos.py
```

Os lançamentos são criados em três etapas, definidas em `lancamentos.py`:

| Etapa | Lançamentos | Como são escolhidos |
|---|---|---|
| `inicial` | 0 a 499 | grade de posição inicial e ângulo, com velocidade distribuída entre 1,0 e 2,0 m/s |
| `base` | 500 a 1999 | sorteio que completa os 2000 de forma equilibrada em velocidade, ponto de interceptação, posição inicial e ângulo |
| `reforco` | 2000 a 2999 | 1000 lançamentos nas regiões mais difíceis: lentos, rápidos e bordas da mesa |

Para cada etapa, o script escreve o plano em `plano_lancamentos.txt` e executa os lançamentos. A
etapa `base` usa os valores realmente executados na `inicial` (`params.txt`), por isso as etapas rodam
em ordem. Os intervalos, as sementes e as regiões do reforço ficam nos dicionários `ETAPAS`, `BASE` e
`REFORCO` de `lancamentos.py`; para rodar só algumas etapas, edite `ETAPAS` em `2_gerar_lancamentos.py`.

A cada lançamento, o script grava o índice em `a.txt` e inicia a simulação. O `lancamento_bola.lua`
lê o plano, posiciona a bola, aplica a velocidade, grava a posição a cada passo em `position<i>.txt` e
cria `done<i>.txt` quando a bola passa da linha de interceptação. O script da câmera da cena salva os
quadros em `img<i>/`. Lançamentos com `done<i>.txt` são pulados, então a geração pode ser retomada.

O `lancamento_bola.lua` encontra a pasta `dados/roll_data_vel/` a partir do local da cena; confira
que o script da câmera salva os quadros na mesma pasta.

### 3. Pré-processamento

```
python 1_geracao_dados/3_preprocessamento.py
```

Calcula o *start time* (primeiro quadro com y ≤ 2,907 + 0,33·(x − 0,4)), os rótulos P1 e P2 no
formato [t, x, y, z] e as janelas de 10 quadros, cortadas e redimensionadas para 320 × 190.
Lançamentos sem rótulo ou sem imagens suficientes ficam fora de `ids_validos_vel.pkl`.

### 4. Dados da CNN de gatilho

```
python 1_geracao_dados/4_dados_cnn.py
```

Recorta a borda da imagem nos quadros k\*−3 a k\*+2 de cada lançamento: os quadros antes de k\*
recebem rótulo 0 e os demais, rótulo 1.

## 2. Treinamento

### 5. CNN de gatilho

```
python 2_treinamento/5_treinar_cnn.py
```

O treino guarda o modelo e o limiar com mais disparos no quadro exato k\*.

### 6. Transformer

```
python 2_treinamento/6_treinar_transformer.py
```

Validação cruzada com 5 *folds* (lote de 1 lançamento, AdamW, perda de Huber somada, normalização em
lote por lançamento e aumento de cor). Com `USAR_REFORCO = False`, o treino usa só os 2000 lançamentos
da base. Se o treino for interrompido, ele continua de `ultimo.pt`. O modelo usado no trabalho é o do
*fold* 2.

## 3. Teste

### 7. Execução em tempo real

1. Abra `3_teste/cena_teste.ttt` e confira se `camera_tempo_real.lua` está associado à câmera
   (`Vision1`) e `ur5_posicionamento.lua`, ao UR5.
2. Confira em `3_teste/7_tempo_real.py` os caminhos dos modelos dos passos 5 e 6.
3. Rode:

```
python 3_teste/7_tempo_real.py
```

O programa pede a velocidade (1,0 a 2,0 m/s), a posição inicial (0,20 a 0,60 m) e o ângulo. Ele
mostra a predição de P1, os tempos da CNN e do Transformer, o estado do UR5, o erro em relação à
chegada real da bola e se ela entraria na garra.

## Referência

LEE, N.; OH, Y.; MOON, J. Catching Robot: Predicting the Trajectory of a Rolling Ball Using
Transformer. *IEEE Access*, v. 12, p. 128551–128558, 2024. DOI: 10.1109/ACCESS.2024.3455553.
