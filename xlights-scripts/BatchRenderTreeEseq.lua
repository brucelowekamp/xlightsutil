-- BatchRenderTreeEseq.lua
--
-- Render every .xsq in a folder and export one .eseq per sequence for each
-- tree model in a model group, for showbuilder/build_master_fseq.py:
--
--     <folder>/eseq/large/<sequence>.eseq
--     <folder>/eseq/medium/<sequence>.eseq
--     <folder>/eseq/small/<sequence>.eseq
--
-- The size folder comes from the model's name: a model whose name contains
-- "large", "medium" or "small" (any case) goes in that folder.  Any other
-- model is exported to a folder named after the model, and a warning is
-- logged.  Set MODEL_SIZE below to map names by hand instead.
--
-- Install: copy this file into the "scripts" folder inside your show folder
-- (or into xLights' own scripts folder), then Tools > Run Script.
--
-- Each sequence is rendered once (the group renders all trees), then each
-- model is exported; the sequence itself is closed without saving.

-- "eseqcompressed" = FPP Compressed eseq: a sparse v2 fseq, zstd compressed,
-- any frame time.  "eseq" = old uncompressed eseq, only for 50 ms sequences.
local FORMAT = 'eseqcompressed'

-- Render at full definition even if low definition rendering is turned on.
local HIGHDEF = 'false'

-- Optional fixed model -> size mapping, e.g. { ['Tree 1'] = 'large' }.
local MODEL_SIZE = {}

-- Subfolder of the sequence folder for the output.
local OUT_SUBDIR = 'eseq'

------------------------------------------------------------------------------

local SEP = package.config:sub(1, 1)
local WINDOWS = SEP == '\\'

local function ok(r)
    return r ~= nil and (r['res'] == nil or r['res'] == 200)
end

local function quote(p)
    return '"' .. p .. '"'
end

local function mkdirs(path)
    if WINDOWS then
        -- cmd's mkdir makes intermediate folders; it errors if it exists.
        os.execute('if not exist ' .. quote(path) .. ' mkdir ' .. quote(path))
    else
        os.execute('mkdir -p ' .. quote(path))
    end
end

local function basename_noext(path)
    local name = path:match('([^/\\]+)$') or path
    return (name:gsub('%.[Xx][Ss][Qq]$', ''))
end

local function size_for(model)
    if MODEL_SIZE[model] then
        return MODEL_SIZE[model]
    end
    local lower = model:lower()
    for _, s in ipairs({ 'large', 'medium', 'small' }) do
        if lower:find(s, 1, true) then
            return s
        end
    end
    return nil
end

local function list_xsq(folder)
    local seqs = {}
    -- Newer xLights has a listSequences command.
    local r = RunCommand('listSequences', { folder = folder })
    if ok(r) and type(r['sequences']) == 'table' then
        for _, e in ipairs(r['sequences']) do
            if e['type'] == 'sequence' then
                table.insert(seqs, e['path'])
            end
        end
        return seqs
    end
    -- Older versions: ask the shell.
    local cmd
    if WINDOWS then
        cmd = 'dir /b /a-d ' .. quote(folder .. SEP .. '*.xsq')
    else
        cmd = 'ls -1 ' .. quote(folder)
    end
    local okp, p = pcall(io.popen, cmd)
    if not okp or p == nil then
        return nil   -- this xLights can't run shell commands
    end
    do
        for line in p:lines() do
            if line:lower():match('%.xsq$') then
                table.insert(seqs, folder .. SEP .. line)
            end
        end
        p:close()
    end
    table.sort(seqs)
    return seqs
end

local function split_models(s)
    local out = {}
    for item in tostring(s):gmatch('[^,]+') do
        local name = item:gsub('^%s+', ''):gsub('%s+$', '')
        -- group members can be submodels "Model/Sub"; keep whole models only
        if name ~= '' and not name:find('/', 1, true) then
            table.insert(out, name)
        end
    end
    return out
end

------------------------------------------------------------------------------
-- 1. Which models: the members of a model group.

local groups = RunCommand('getModels', { models = 'false', groups = 'true' })['models'] or {}
local group
if #groups == 1 then
    group = groups[1]
else
    group = PromptSelection(groups, 'Select the tree model group')
end
if group == nil or group == '' then
    Log('No group selected.')
    return
end

local g = RunCommand('getModel', { model = group })
local members = {}
if ok(g) and type(g['model']) == 'table' then
    members = split_models(g['model']['models'] or '')
end
if #members == 0 then
    -- Couldn't read the group: fall back to every model named large/medium/small.
    Log('Could not read the models in group "' .. group .. '"; using models named large/medium/small.')
    for _, m in ipairs(RunCommand('getModels', { models = 'true', groups = 'false' })['models'] or {}) do
        if size_for(m) ~= nil then
            table.insert(members, m)
        end
    end
end
if #members == 0 then
    ShowMessage('No tree models found in group "' .. group .. '".')
    return
end

local exports = {}   -- { model, size }
for _, m in ipairs(members) do
    local s = size_for(m)
    if s == nil then
        s = m:gsub('[^%w%-_ ]', '_')
        Log('WARNING: model "' .. m .. '" has no large/medium/small in its name; exporting to folder "' .. s .. '"')
    end
    table.insert(exports, { model = m, size = s })
    Log('Model ' .. m .. ' -> ' .. s)
end

------------------------------------------------------------------------------
-- 2. Which sequences: every .xsq in a folder (default: the show folder).

local folder = showfolder
if PromptDirectory ~= nil then
    local picked = PromptDirectory('Folder of .xsq sequences to export', showfolder)
    if picked == nil or picked == '' then
        Log('Cancelled.')
        return
    end
    folder = picked
end

local seqs = list_xsq(folder)
if seqs == nil then
    -- Can't list folders in this xLights: let the user pick the sequences.
    Log('Cannot list ' .. folder .. '; select the sequences instead.')
    seqs = PromptSequences()
    if #seqs > 0 then
        folder = seqs[1]:match('^(.*)[/\\][^/\\]+$') or folder
    end
end
if #seqs == 0 then
    ShowMessage('No .xsq files in ' .. folder)
    return
end
Log(string.format('%d sequences in %s', #seqs, folder))

local outdir = folder .. SEP .. OUT_SUBDIR
for _, e in ipairs(exports) do
    local dir = outdir .. SEP .. e.size
    mkdirs(dir)
    -- xLights doesn't create folders when it exports, so check we can write here.
    local probe = dir .. SEP .. '.write_test'
    local f = io.open(probe, 'w')
    if f == nil then
        ShowMessage('Cannot write to ' .. dir .. '\nCreate the folder (and the other size folders) and run again.')
        return
    end
    f:close()
    os.remove(probe)
end

------------------------------------------------------------------------------
-- 3. Render each sequence once, export every tree model.

-- Older xLights refuses openSequence while another sequence is open, so
-- close the one open in the editor first (but never throw away its edits).
local c = RunCommand('closeSequence', { quiet = 'true' })
if not ok(c) then
    ShowMessage('Save or close the open sequence first (' .. tostring(c and c['msg']) .. ').')
    return
end

local start_time = os.time()
local failures = 0
for i, seq in ipairs(seqs) do
    local name = basename_noext(seq)
    Log(string.format('[%d/%d] %s', i, #seqs, name))

    RunCommand('closeSequence', { quiet = 'true', force = 'true' })
    local r = RunCommand('openSequence', { seq = seq, promptIssues = 'false', force = 'true' })
    if not ok(r) then
        Log('  open failed: ' .. tostring(r and r['msg']))
        failures = failures + 1
    else
        local t0 = os.time()
        r = RunCommand('renderAll', { highdef = HIGHDEF })
        Log(string.format('  rendered in %d s', os.time() - t0))

        for _, e in ipairs(exports) do
            local fn = outdir .. SEP .. e.size .. SEP .. name .. '.eseq'
            r = RunCommand('exportModel', { model = e.model, format = FORMAT, filename = fn })
            if ok(r) then
                Log('  ' .. e.size .. ': ' .. fn)
            else
                Log('  ' .. e.model .. ' export failed: ' .. tostring(r and r['msg']))
                failures = failures + 1
            end
        end

        RunCommand('closeSequence', { quiet = 'true', force = 'true' })
    end
end

Log(string.format('Done: %d sequences x %d models in %d s, %d failures. Output in %s',
                  #seqs, #exports, os.time() - start_time, failures, outdir))
