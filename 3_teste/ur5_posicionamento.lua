sim = require('sim')
simIK = require('simIK')

local CMD = 'TCC_UR5_CMD'
local STATUS = 'TCC_UR5_STATUS'
local BRIDGE = 'TCC_UR5_BRIDGE'

local UR5_BASE_Y_M = 0.425
local TCP_APROX_LOCAL = {0, 0, 0.15}
local DLS_DAMPING = 0.06
local DLS_ITERATIONS = 300
local TOL_POS = 0.003
local TOL_ANGLE = math.rad(2.0)
local TOL_CONFIRMACAO_TCP_M = 0.003
local CONFIRMACOES_CONSECUTIVAS = 2
local MAX_CONFIRMACAO_S = 0.50
local TOL_Z_SEGURANCA = 0.030
local ELEVAR_MAX_M = 0.080
local PASSO_ELEVACAO_M = 0.005
local X_TESTE_CALIBRACAO = {-0.22, 0.22}
local PASSO_TESTE_M = 0.0125
local MAX_PASSOS_TESTE = 80

local ur5, flange, juntas, tip, target, env, group, ik_map, ik_target, q_home_flange
local coll_mov, coll_ext, ultima_linha
local aguardando, comando_id, p_destino, t_salto, confirmacoes
local tcp_y_inicial, tcp_z_inicial, elevacao

local function publicar(estado, id, detalhe)
    local linha = string.format('%s|%d|%.6f|%s', estado, id or 0, sim.getSimulationTime(), detalhe or '')
    if linha ~= ultima_linha then
        sim.setStringSignal(STATUS, linha)
        ultima_linha = linha
    end
end

local function dist(a, b)
    return math.sqrt((a[1]-b[1])^2 + (a[2]-b[2])^2 + (a[3]-b[3])^2)
end

local function qangulo(a, b)
    local dot = 0
    for i = 4, 7 do dot = dot + a[i]*b[i] end
    return 2*math.acos(math.min(1, math.abs(dot)))
end

local function set_q(q)
    for i = 1, 6 do sim.setJointPosition(juntas[i], q[i]) end
end

local function get_q()
    local q = {}
    for i = 1, 6 do q[i] = sim.getJointPosition(juntas[i]) end
    return q
end

local function achar(alias)
    for _, h in ipairs(sim.getObjectsInTree(sim.handle_scene, sim.handle_all, 0)) do
        if sim.getObjectAlias(h) == alias then return h end
    end
end

local function encontrar_cadeia()
    ur5 = sim.getObject('/UR5')
    for _, h in ipairs(sim.getObjectsInTree(ur5, sim.handle_all, 0)) do
        if sim.getObjectAlias(h) == 'connection' then
            local js, p = {}, h
            while p ~= -1 and p ~= ur5 do
                if sim.getObjectType(p) == sim.sceneobject_joint then table.insert(js, 1, p) end
                p = sim.getObjectParent(p)
            end
            if p == ur5 and #js == 6 then return h, js end
        end
    end
    error('cadeia de seis juntas do UR5 nao encontrada')
end

local function descende(h, pai)
    while h ~= -1 do
        if h == pai then return true end
        h = sim.getObjectParent(h)
    end
    return false
end

local function colecao(handles)
    local c = sim.createCollection(0)
    for _, h in ipairs(handles) do sim.addItemToCollection(c, sim.handle_single, h, 0) end
    return c
end

local function criar_colisoes()
    local externas, bolas = {}, {achar('ba1'), achar('ba2')}
    for _, h in ipairs(sim.getObjectsInTree(sim.handle_scene, sim.sceneobject_shape, 0)) do
        local livre = not descende(h, ur5)
        for _, b in pairs(bolas) do livre = livre and not descende(h, b) end
        if livre then externas[#externas+1] = h end
    end
    coll_mov = colecao(sim.getObjectsInTree(juntas[1], sim.sceneobject_shape, 0))
    coll_ext = colecao(externas)
end

local function preparar_tcp()
    local ponta_l, ponta_r
    for _, h in ipairs(sim.getObjectsInTree(flange, sim.handle_all, 0)) do
        local nome = sim.getObjectAlias(h):lower():gsub('[^%w]', '')
        if nome:find('lfingertip', 1, true) or nome:find('leftfingertip', 1, true) then ponta_l = h end
        if nome:find('rfingertip', 1, true) or nome:find('rightfingertip', 1, true) then ponta_r = h end
    end
    local pose = sim.getObjectPose(flange, -1)
    q_home_flange = {pose[4], pose[5], pose[6], pose[7]}
    local p
    if ponta_l and ponta_r then
        local l, r = sim.getObjectPosition(ponta_l, -1), sim.getObjectPosition(ponta_r, -1)
        p = {(l[1]+r[1])/2, (l[2]+r[2])/2, (l[3]+r[3])/2}
    else
        local m, o = sim.getObjectMatrix(flange, -1), TCP_APROX_LOCAL
        p = {m[4]+m[1]*o[1]+m[2]*o[2]+m[3]*o[3], m[8]+m[5]*o[1]+m[6]*o[2]+m[7]*o[3],
             m[12]+m[9]*o[1]+m[10]*o[2]+m[11]*o[3]}
    end
    tip = sim.createDummy(0.009)
    sim.setObjectPose(tip, -1, {p[1], p[2], p[3], table.unpack(q_home_flange)})
    sim.setObjectParent(tip, flange, true)
    target = sim.createDummy(0.009)
    sim.setObjectPose(target, -1, {p[1], p[2], p[3], table.unpack(q_home_flange)})
end

local function setup_ik()
    env = simIK.createEnvironment()
    group = simIK.createGroup(env)
    simIK.setGroupCalculation(env, group, simIK.method_damped_least_squares, DLS_DAMPING, DLS_ITERATIONS)
    local element
    element, ik_map = simIK.addElementFromScene(env, group, ur5, tip, target, simIK.constraint_pose)
    simIK.setElementPrecision(env, group, element, {TOL_POS, TOL_ANGLE})
    simIK.setGroupFlags(env, group, simIK.group_enabled | simIK.group_ignoremaxsteps |
                        simIK.group_restoreonbadlintol | simIK.group_restoreonbadangtol)
    ik_target = ik_map[target]
end

local function solucao_valida(q, p)
    local atual = get_q()
    set_q(q)
    local pose = sim.getObjectPose(tip, -1)
    local ok = dist(pose, p) <= TOL_POS
        and qangulo(pose, {p[1], p[2], p[3], table.unpack(q_home_flange)}) <= TOL_ANGLE
        and sim.checkCollision(coll_mov, coll_ext) == 0
    set_q(atual)
    return ok
end

local function resolver(p, q_semente)
    for i = 1, 6 do simIK.setJointPosition(env, ik_map[juntas[i]], q_semente[i]) end
    simIK.setObjectPose(env, ik_target, {p[1], p[2], p[3], table.unpack(q_home_flange)}, simIK.handle_world)
    if simIK.handleGroup(env, group) ~= simIK.result_success then return nil end
    local q = {}
    for i = 1, 6 do
        q[i] = simIK.getJointPosition(env, ik_map[juntas[i]])
        if q[i] ~= q[i] or math.abs(q[i]) > 100 then return nil end
    end
    if not solucao_valida(q, p) then return nil end
    return q
end

local function planejar(p_ini, p_fim, q)
    local n = math.max(1, math.ceil(dist(p_ini, p_fim)/PASSO_TESTE_M))
    if n > MAX_PASSOS_TESTE then return nil end
    for k = 1, n do
        local f = k/n
        q = resolver({p_ini[1] + f*(p_fim[1]-p_ini[1]), p_ini[2] + f*(p_fim[2]-p_ini[2]),
                      p_ini[3] + f*(p_fim[3]-p_ini[3])}, q)
        if not q then return nil end
    end
    return q
end

local function aplicar(q)
    for i = 1, 6 do
        sim.setJointPosition(juntas[i], q[i])
        sim.setJointTargetPosition(juntas[i], q[i])
    end
    sim.resetDynamicObject(ur5 | sim.handleflag_model)
end

local function calibrar_elevacao()
    local p0, q0 = sim.getObjectPosition(tip, -1), get_q()
    for i = 0, math.floor(ELEVAR_MAX_M/PASSO_ELEVACAO_M + 0.5) do
        local elev, ok = i*PASSO_ELEVACAO_M, true
        for _, x in ipairs(X_TESTE_CALIBRACAO) do
            ok = ok and planejar(p0, {x, tcp_y_inicial, tcp_z_inicial + elev}, q0) ~= nil
        end
        if ok then return elev end
    end
    return 0.020
end

local function tratar_comando(texto)
    local a = {}
    for s in tostring(texto):gmatch('[^|]+') do a[#a+1] = tonumber(s) end
    local id, px = a[1], a[3]
    if aguardando then return publicar('OCUPADO', id, '') end

    local p_atual = sim.getObjectPosition(tip, -1)
    local p_alvo = {px, tcp_y_inicial, tcp_z_inicial + elevacao}
    local q = planejar(p_atual, p_alvo, get_q())
    if not q then return publicar('SEM_IK', id, '') end

    comando_id, p_destino = id, p_alvo
    aplicar(q)
    t_salto, confirmacoes, aguardando = sim.getSimulationTime(), 0, true
    publicar('APLICADO', id, '')
end

function sysCall_init()
    flange, juntas = encontrar_cadeia()
    for i = 1, 6 do sim.setJointTargetPosition(juntas[i], sim.getJointPosition(juntas[i])) end
    local base = sim.getObjectPosition(ur5, -1)
    sim.setObjectPosition(ur5, -1, {base[1], UR5_BASE_Y_M, base[3]})
    preparar_tcp()
    local p0 = sim.getObjectPosition(tip, -1)
    tcp_y_inicial, tcp_z_inicial = p0[2], p0[3]
    criar_colisoes()
    setup_ik()
    elevacao = calibrar_elevacao()
    aguardando, comando_id = false, 0
    sim.clearStringSignal(CMD)
    sim.setInt32Signal(BRIDGE, 1)
    publicar('PRONTO', 0, '')
end

function sysCall_actuation()
    local cmd = sim.getStringSignal(CMD)
    if cmd then
        sim.clearStringSignal(CMD)
        local ok = pcall(tratar_comando, cmd)
        if not ok then publicar('ERRO', tonumber(tostring(cmd):match('^(%d+)|')) or 0, '') end
    end
end

function sysCall_sensing()
    if not aguardando then return end
    local p = sim.getObjectPosition(tip, -1)
    local erro = dist(p, p_destino)
    if math.abs(p[3] - p_destino[3]) > TOL_Z_SEGURANCA or sim.checkCollision(coll_mov, coll_ext) ~= 0 then
        aguardando = false
        return publicar('ERRO', comando_id, 'colisao')
    end
    confirmacoes = erro <= TOL_CONFIRMACAO_TCP_M and confirmacoes + 1 or 0
    if confirmacoes >= CONFIRMACOES_CONSECUTIVAS then
        aguardando = false
        publicar('CONCLUIDO', comando_id, string.format('erro_xyz=%.5f', erro))
    elseif sim.getSimulationTime() - t_salto > MAX_CONFIRMACAO_S then
        aguardando = false
        publicar('ERRO', comando_id, string.format('nao_estabilizou_erro=%.5f', erro))
    end
end

function sysCall_cleanup()
    if env then simIK.eraseEnvironment(env) end
    if target then sim.removeObject(target) end
    if tip then sim.removeObject(tip) end
    sim.clearInt32Signal(BRIDGE)
end
