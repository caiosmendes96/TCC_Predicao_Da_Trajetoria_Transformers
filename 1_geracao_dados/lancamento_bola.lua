BOLA     = 'ba1'
Y0, Z0   = 3.15, 0.0335
Y_PARADA = 0.60 - 0.25
T_MAX    = 8.0

function erro(msg)
    sim.addLog(sim.verbosity_errors, '[lancamento] '..msg)
    terminou = true
    sim.stopSimulation()
end

function lerPlano(i)
    local f = io.open(PASTA..'plano_lancamentos.txt', 'r')
    if f == nil then return nil end
    for linha in f:lines() do
        local id, x0, ang, v = linha:match('^%s*(%d+)%s+(%S+)%s+(%S+)%s+(%S+)')
        if id and tonumber(id) == i then
            f:close()
            return tonumber(x0), tonumber(ang), tonumber(v)
        end
    end
    f:close()
    return nil
end

function sysCall_init()
    terminou = true
    file = nil
    PASTA = sim.getStringParam(sim.stringparam_scene_path)..'/../dados/roll_data_vel/'
    o = sim.getObjectHandle(BOLA)

    local f = io.open(PASTA..'a.txt', 'r')
    if f == nil then return erro('a.txt nao encontrado em '..PASTA) end
    i_traj = tonumber(f:read('*l'))
    f:close()
    if i_traj == nil then return erro('a.txt invalido') end

    local x0, ang, v = lerPlano(i_traj)
    if x0 == nil then return erro('lancamento '..i_traj..' fora do plano_lancamentos.txt') end

    file = io.open(PASTA..'position'..i_traj..'.txt', 'w+')
    sim.setObjectPosition(o, -1, {x0 - 0.4, Y0, Z0})
    local a = math.rad(ang)
    sim.setObjectFloatParam(o, sim.shapefloatparam_init_velocity_x,  v*math.sin(a))
    sim.setObjectFloatParam(o, sim.shapefloatparam_init_velocity_y, -v*math.cos(a))

    local p = io.open(PASTA..'params.txt', 'a')
    p:write(string.format('%d %.4f %.3f %.4f\n', i_traj, x0, ang, v))
    p:close()
    terminou = false
end

function sysCall_sensing()
    if terminou or file == nil then return end
    local p = sim.getObjectPosition(o, -1)
    local t = sim.getSimulationTime()
    file:write(string.format('%.3f', t + sim.getSimulationTimeStep()))
    file:write(' '..tostring(p[1] + 0.4)..' '..tostring(p[2])..' '..tostring(p[3])..'\n')

    if p[2] < Y_PARADA or t > T_MAX then
        terminou = true
        file:close()
        file = nil
        local d = io.open(PASTA..'done'..tostring(i_traj)..'.txt', 'w')
        d:write('ok')
        d:close()
        sim.stopSimulation()
    end
end

function sysCall_cleanup()
    if file then file:close() end
end
