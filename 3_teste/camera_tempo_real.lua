local sim = require('sim')

local BRIDGE = 'TCC_RT_BRIDGE'
local CROPS = 'TCC_RT_CROPS'
local ACK = 'TCC_RT_ACK'
local FULL_FROM = 'TCC_RT_FULL_FROM'
local FULL_COUNT = 'TCC_RT_FULL_COUNT'
local FULL_META = 'TCC_RT_FULL_META'
local DIR = 'TCC_RT_DIR'
local GT = 'TCC_FAST_GT'
local GT_READY = 'TCC_FAST_GT_READY'
local END_TIME = 'TCC_FAST_END_TIME'

local BRIDGE_VERSION = 12
local W, H = 640, 480
local BYTES_LINHA = W * 3
local BYTES_FRAME = W * H * 3
local CROP_LINHA_INI = H - 320
local CROP_COLS = 160
local JANELA = 10

local RING_CROP = 240
local RING_FULL = 60
local MAX_CROPS_POR_PASSO = 16

local sensor, bola
local n, ultimo_t
local ring_t, ring_pos, ring_crop, ring_full
local gt, gt_publicado, duracao
local janela_de, janela_escritos, janela_meta

local function achar(alias)
    local ok, h = pcall(sim.getObject, '/' .. alias)
    if ok and h and h ~= -1 then return h end
    return sim.getObjectHandle(alias)
end

local function int_sinal(nome)
    local v = sim.getInt32Signal(nome)
    return v or 0
end

local function recorte_cnn(raw)
    local partes = {}
    for r = CROP_LINHA_INI, H - 1 do
        local ini = r * BYTES_LINHA + 1
        partes[#partes + 1] = string.sub(raw, ini, ini + CROP_COLS * 3 - 1)
    end
    return table.concat(partes)
end

local function publicar_crops()
    local primeiro = math.max(int_sinal(ACK) + 1, n - RING_CROP + 1, 1)
    local ultimo = math.min(n, primeiro + MAX_CROPS_POR_PASSO - 1)
    local meta, imgs = {}, {}
    for k = primeiro, ultimo do
        local s = k % RING_CROP
        local ps = ring_pos[s]
        meta[#meta + 1] = string.pack('<dddd', ring_t[s], ps[1], ps[2], ps[3])
        imgs[#imgs + 1] = ring_crop[s]
    end
    local qtd = math.max(0, ultimo - primeiro + 1)
    sim.setStringSignal(CROPS, string.pack('<i4i4i4d', primeiro, qtd, n, sim.getSimulationTime())
        .. table.concat(meta) .. table.concat(imgs))
end

local function escrever_janela()
    local de = int_sinal(FULL_FROM)
    if de <= 0 then return end
    if de ~= janela_de then
        janela_de, janela_escritos, janela_meta = de, 0, {}
    end
    local dir = sim.getStringSignal(DIR)
    if not dir then return end
    while janela_escritos < JANELA do
        local k = de + janela_escritos
        if k > n then return end
        if k <= n - RING_FULL then
            sim.setInt32Signal(FULL_COUNT, -1)
            return
        end
        local caminho = dir .. '/f' .. janela_escritos .. '.raw'
        local f = io.open(caminho, 'wb')
        if not f then
            sim.setInt32Signal(FULL_COUNT, -2)
            return
        end
        f:write(ring_full[k % RING_FULL].raw)
        f:close()
        local s = k % RING_CROP
        local ps = ring_pos[s]
        janela_meta[#janela_meta + 1] = string.format('%d %.9f %.9f %.9f %.9f', k, ring_t[s], ps[1], ps[2], ps[3])
        janela_escritos = janela_escritos + 1
        sim.setStringSignal(FULL_META, table.concat(janela_meta, '\n'))
        sim.setInt32Signal(FULL_COUNT, janela_escritos)
    end
end

function sysCall_init()
    sensor = achar('Vision1')
    bola = achar('ba1')
    n, ultimo_t = 0, nil
    ring_t, ring_pos, ring_crop, ring_full = {}, {}, {}, {}
    gt, gt_publicado = {}, false
    duracao = sim.getFloatSignal(END_TIME) or 2.5
    janela_de, janela_escritos, janela_meta = 0, 0, {}
    for _, nome in ipairs({CROPS, FULL_META, GT}) do sim.clearStringSignal(nome) end
    for _, nome in ipairs({ACK, FULL_FROM, FULL_COUNT, GT_READY}) do sim.setInt32Signal(nome, 0) end
    sim.setInt32Signal(BRIDGE, BRIDGE_VERSION)
    pcall(sim.setBoolParam, sim.boolparam_realtime_simulation, true)
end

function sysCall_sensing()
    local t = sim.getSimulationTime() + sim.getSimulationTimeStep()
    if ultimo_t and t <= ultimo_t + 1e-9 then return end
    ultimo_t = t

    local prazo = sim.getFloatSignal(END_TIME)
    if prazo then duracao = prazo end

    local p = sim.getObjectPosition(bola, -1)
    gt[#gt + 1] = string.format('%.6f %.9f %.9f %.9f', t, p[1] + 0.4, p[2], p[3])

    local img, rx, ry = sim.getVisionSensorCharImage(sensor)
    if rx ~= W or ry ~= H then
        error(string.format('Vision1 deve ser %dx%d; retornou %dx%d', W, H, rx, ry))
    end
    local raw = tostring(img)
    if #raw ~= BYTES_FRAME then error('RAW com tamanho inesperado: ' .. #raw) end

    n = n + 1
    local s = n % RING_CROP
    ring_t[s] = t
    ring_pos[s] = {p[1] + 0.4, p[2], p[3]}
    ring_crop[s] = recorte_cnn(raw)
    ring_full[n % RING_FULL] = {n = n, raw = raw}

    publicar_crops()
    escrever_janela()

    if not gt_publicado and t >= duracao - 0.0001 then
        sim.setStringSignal(GT, table.concat(gt, '\n'))
        sim.setInt32Signal(GT_READY, 1)
        gt_publicado = true
    end
end

function sysCall_cleanup()
    ring_crop, ring_full = nil, nil
end
