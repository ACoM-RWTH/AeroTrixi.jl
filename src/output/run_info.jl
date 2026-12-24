"""
    RunInfo

Record of a simulation run, created with [`@RunInfo`](@ref). The output directory is
`run_info.dir`; `run_info.callback` has to be added to the `CallbackSet`.
"""
mutable struct RunInfo
    source::Union{String, Nothing} # the elixir
    parameters::Vector{Pair{String, Any}}
    dir::String
    save_final_state::Bool
    save_dt::Union{Float64, Nothing}
    solution_variables::Any
    toml::Dict{String, Any} # contents of `run.toml`
    start_time::Float64
    callback::Any
end

"""
    @RunInfo(semi; parameters = (;), name = nothing, files = String[],
             output_root = "out", save_final_state = true,
             save_dt = nothing, solution_variables = cons2prim,
             restart_from = nothing)

Store the output of the run of `semi` in `<output_root>/<elixir>/<label>/`, where
`<elixir>` is the name of the calling file (`"interactive"` in the REPL).
Running the same parameters again replaces the directory. It contains
- `run.toml`: parameters, versions, status, results, and output files of the run,
- `setup.txt`: the setup printed by Trixi.jl and a description of the files,
- copies of the elixir and of `files`,
- the final solution as restart and mesh file for [`load_run`](@ref),
- solution files for postprocessing, if `save_dt` is set.

# Keyword arguments
- `parameters`: `NamedTuple` of the parameters distinguishing the runs. They form the
  label in the given order, e.g., `polydeg=2__mesh_size=0.1`; long labels are cut
  and get a hash of all parameters. List every parameter that is changed from outside
  the elixir, e.g., with `trixi_include`: [`load_run`](@ref) only restores these,
  and only numbers and `Bool`s.
- `name`: label to use instead; the hash of the parameters is appended.
- `files`: further files to copy, e.g., a mesh geometry file.
- `save_final_state`: save the final solution for [`load_run`](@ref).
- `save_dt`: save `solution_variables` at the start, every `save_dt` in time (the time
  steps are adapted), and at the end with the `SaveSolutionCallback` of Trixi.jl.
- `restart_from`: the directory of the run that this run continues, see
  [`restart_file`](@ref). It is recorded in `run.toml`, and the label starts
  with `continued_`.

# Example
```julia
run_info = @RunInfo(semi; parameters = (; polydeg, mesh_size), save_dt = 0.1)
callbacks = CallbackSet(summary_callback, stepsize_callback, run_info.callback)
```
"""
macro RunInfo(args...)
    args = map(arg -> Meta.isexpr(arg, :(=)) ? Expr(:kw, arg.args...) : arg, args)
    source = Expr(:kw, :source, string(something(__source__.file, "")))
    return esc(Expr(:call, RunInfo, args..., source))
end

function RunInfo(semi; source = nothing, parameters = (;), name = nothing,
                 files = String[], output_root = "out", save_final_state = true,
                 save_dt = nothing, solution_variables = cons2prim,
                 restart_from = nothing)
    # The elixir: the file of the macro call, the file being included, or the script
    candidates = (source, Base.source_path(nothing), PROGRAM_FILE)
    index = findfirst(file -> file isa AbstractString && isfile(file), candidates)
    source = index === nothing ? nothing : abspath(candidates[index])
    elixir = source === nothing ? "interactive" : splitext(basename(source))[1]

    params = Pair{String, Any}[string(key) => toml_value(value)
                               for (key, value) in pairs(parameters)]
    label = (restart_from === nothing ? "" : "continued_") * run_label(params, name, source)
    dir = joinpath(output_root, elixir, label)
    toml = Dict{String, Any}("format_version" => 1,
                             "run" => Dict{String, Any}("elixir" => elixir,
                                                        "label" => label,
                                                        "status" => "created",
                                                        "created" => timestamp()),
                             "parameters" => Dict{String, Any}(params),
                             "parameter_order" => first.(params),
                             "environment" => environment_info(),
                             "files" => Dict{String, Any}("setup" => "setup.txt"))
    restart_from === nothing || (toml["run"]["restart_from"] = string(restart_from))
    run_info = RunInfo(source, params, dir, save_final_state,
                       save_dt === nothing ? nothing : Float64(save_dt),
                       solution_variables, toml, NaN, nothing)
    prepare_run_directory!(run_info, semi, files)

    run_info.callback = DiscreteCallback(run_info, run_info,
                                         save_positions = (false, false),
                                         initialize = initialize_run_info!,
                                         finalize = finalize_run_info!)
    if save_dt !== nothing
        # The solution callback comes first, so that the final solution is saved
        # before the output files are listed in `run.toml`
        save_solution = SaveSolutionCallback(; dt = save_dt, output_directory = dir,
                                             solution_variables)
        run_info.callback = CallbackSet(save_solution, run_info.callback)
    end
    return run_info
end

# Convert a parameter value to something that can be stored in a TOML file
toml_value(value::Union{Bool, Integer, AbstractFloat, AbstractString}) = value
toml_value(value::Union{Tuple, AbstractVector}) = [toml_value(v) for v in value]
toml_value(value) = string(value)

# Write a parameter value with characters that are safe in directory names
format_value(value::AbstractVector) = join(format_value.(value), ",")
format_value(value) = replace(string(value), r"[^A-Za-z0-9.+-]" => "-")

# Longest directory name built from the parameters alone
const MAX_LABEL_LENGTH = 60

# The name of the run directory. The parameters appear in the order given by the
# user; the hash does not depend on the order.
function run_label(params, name, source)
    if name !== nothing
        prefix = first(format_value(name), MAX_LABEL_LENGTH)
        isempty(params) && return prefix
    elseif isempty(params)
        # without parameters, interactive runs must not overwrite each other
        return source === nothing ? "run_" * replace(timestamp(), ":" => "") : "default"
    else
        parts = [key * "=" * format_value(value) for (key, value) in params]
        full = join(parts, "__")
        length(full) <= MAX_LABEL_LENGTH && return full
        # keep as many leading parameters as fit
        prefix = first(parts[1], MAX_LABEL_LENGTH)
        for part in parts[2:end]
            length(prefix) + 2 + length(part) > MAX_LABEL_LENGTH && break
            prefix *= "__" * part
        end
    end
    return prefix * "_" * parameter_hash(params)
end

# A hash of the parameters of 5 characters (a-z, 0-9), which is the same in all
# Julia versions and independent of the order of the parameters (FNV-1a)
function parameter_hash(params)
    hash = 0xcbf29ce484222325
    for (key, value) in sort(params, by = first),
        byte in codeunits(key * "=" * repr(value) * ";")

        hash = (hash ⊻ byte) * 0x00000100000001b3
    end
    return string(hash % UInt64(36)^5, base = 36, pad = 5)
end

timestamp() = Dates.format(Dates.now(), "yyyy-mm-ddTHH:MM:SS")

function environment_info()
    info = Dict{String, Any}("julia" => string(VERSION),
                             "trixi" => string(pkgversion(Trixi)),
                             "aerotrixi" => string(pkgversion(@__MODULE__)),
                             "threads" => Threads.nthreads(),
                             "mpi_ranks" => mpi_nranks())
    try # the git commit of AeroTrixi.jl, if it is used in development mode
        git = pipeline(`git -C $(pkgdir(@__MODULE__)) rev-parse HEAD`, stderr = devnull)
        info["aerotrixi_git_commit"] = strip(read(git, String))
    catch
    end
    return info
end

# Metadata must never stop a simulation: I/O problems only give a warning,
# and only the root process writes
function try_io(f, what)
    try
        mpi_isroot() && f()
    catch err
        err isa InterruptException && rethrow()
        @warn "`RunInfo`: $what failed" exception=err
    end
    return nothing
end

function write_run_toml(run_info)
    try_io("writing run.toml") do
        open(joinpath(run_info.dir, "run.toml"), "w") do io
            println(io, "# Description of a simulation run, written by AeroTrixi.jl")
            TOML.print(io, run_info.toml; sorted = true)
        end
    end
end

function prepare_run_directory!(run_info, semi, files)
    dir = run_info.dir
    if mpi_isroot()
        # Replace the results of a previous run with the same parameters, but never
        # delete a directory that was not created by `RunInfo`
        if isfile(joinpath(dir, "run.toml"))
            rm(dir; recursive = true)
        elseif isdir(dir) && !isempty(readdir(dir))
            error("The output directory `$dir` exists but was not created by " *
                  "`RunInfo`, so it is not overwritten. Move it or pass a different " *
                  "`name` or `output_root` to `@RunInfo`.")
        end
        mkpath(dir)
    end

    # Every run directory gets its own mesh file, also if the mesh was saved before
    mesh, _, _, _ = mesh_equations_solver_cache(semi)
    hasproperty(mesh, :unsaved_changes) && (mesh.unsaved_changes = true)

    files = String[string(file) for file in files]
    all(isfile, files) ||
        @warn "`RunInfo`: files not found, they are not copied" filter(!isfile, files)
    filter!(isfile, files)
    if run_info.source !== nothing
        pushfirst!(files, run_info.source)
        run_info.toml["files"]["elixir"] = basename(run_info.source)
    end
    try_io("copying the elixir and additional files") do
        foreach(file -> cp(file, joinpath(dir, basename(file)), force = true), files)
    end
    run_info.toml["files"]["copied"] = basename.(files)

    try_io("writing setup.txt") do
        open(joinpath(dir, "setup.txt"), "w") do io
            mesh, equations, solver, _ = mesh_equations_solver_cache(semi)
            for item in (semi, mesh, equations, solver)
                show(IOContext(io, :displaysize => (40, 100)), MIME"text/plain"(), item)
                println(io)
            end
            print(io,
                  """

                  Files in this directory
                  =======================
                  run.toml       parameters, versions, status and results of the run
                  restart_*.h5   final solution (conservative variables at the DG nodes),
                                 loaded by `load_run` together with its mesh file
                  solution_*.h5  solution for postprocessing (`solution_variables` at
                                 the DG nodes), written by Trixi.jl's SaveSolutionCallback
                  mesh*.h5       meshes of the restart and solution files
                  The number in a file name is the time step; run.toml lists the times.
                  """)
        end
    end
    write_run_toml(run_info)
    return nothing
end

# The callback is never triggered during the time integration; it only acts at the
# start and at the end of the simulation
(run_info::RunInfo)(u, t, integrator) = false
(run_info::RunInfo)(integrator) = nothing

function initialize_run_info!(cb, u, t, integrator)
    run_info = cb.affect!
    run_info.start_time = time()
    run_info.toml["run"]["status"] = "running"
    run_info.toml["run"]["started"] = timestamp()
    write_run_toml(run_info)
    return nothing
end

function finalize_run_info!(cb, u, t, integrator)
    run_info = cb.affect!
    (; toml, dir) = run_info
    semi = integrator.p
    mesh, _, solver, cache = mesh_equations_solver_cache(semi)
    iter = integrator.stats.naccept

    toml["run"]["status"] = isfinished(integrator) ? "finished" : "stopped"
    toml["run"]["ended"] = timestamp()
    toml["run"]["wall_time_s"] = round(time() - run_info.start_time, digits = 2)
    toml["result"] = Dict{String, Any}("final_time" => Float64(integrator.t),
                                       "timesteps" => iter,
                                       "n_elements" => nelementsglobal(mesh, solver,
                                                                       cache))
    if run_info.save_dt !== nothing
        try_io("listing the solution files") do
            toml["output"] = output_info(run_info)
        end
    end
    if run_info.save_final_state
        # The mesh is always written, even if it was saved before, since `load_run`
        # expects it next to the restart file
        try_io("saving the final solution") do
            mesh.current_filename = save_mesh_file(mesh, dir, iter)
            mesh.unsaved_changes = false
            restart_callback = SaveRestartCallback(output_directory = dir).affect!
            save_restart_file(integrator.u, integrator.t, integrator.dt, iter, semi,
                              restart_callback)
            toml["files"]["restart"] = @sprintf("restart_%09d.h5", iter)
            toml["files"]["mesh"] = basename(mesh.current_filename)
        end
    end
    write_run_toml(run_info)
    return nothing
end

# Describe the solution files written by the `SaveSolutionCallback`. The files store
# their time and time step themselves.
function output_info(run_info)
    variables = String[]
    files = map(filter(startswith("solution_"), readdir(run_info.dir))) do name
        h5open(joinpath(run_info.dir, name), "r") do file
            attribute(key) = read(attributes(file)[key])
            if isempty(variables)
                append!(variables,
                        (read(attributes(file["variables_$v"])["name"])
                         for v in 1:attribute("n_vars")))
            end
            Dict{String, Any}("file" => name, "time" => attribute("time"),
                              "timestep" => attribute("timestep"),
                              "mesh" => attribute("mesh_file"))
        end
    end
    return Dict{String, Any}("kind" => "trixi_solution", # values at the DG nodes
                             "solution_variables" => string(run_info.solution_variables),
                             "variables" => variables,
                             "save_dt" => run_info.save_dt,
                             "files" => files)
end

Base.show(io::IO, run_info::RunInfo) = print(io, "RunInfo(\"", run_info.dir, "\")")

function Base.show(io::IO, ::MIME"text/plain", run_info::RunInfo)
    setup = Pair{String, Any}["output directory" => abspath(run_info.dir)]
    for (key, value) in run_info.parameters
        push!(setup, "│ " * key => value)
    end
    push!(setup, "save final state" => run_info.save_final_state ? "yes" : "no")
    push!(setup, "save solution every" => something(run_info.save_dt, "-"))
    summary_box(io, "RunInfo", setup)
end

# The callback is shown like its `RunInfo`, also in the summary of Trixi.jl
function Base.show(io::IO, mime::MIME"text/plain",
                   cb::DiscreteCallback{<:Any, <:RunInfo})
    show(io, mime, cb.affect!)
end

# The directories and the contents of `run.toml` of all runs below `directory`
function read_runs(directory)
    runs = Pair{String, Dict{String, Any}}[]
    isdir(directory) || return runs
    for (root, _, files) in walkdir(directory)
        "run.toml" in files || continue
        info = TOML.tryparsefile(joinpath(root, "run.toml"))
        info isa Dict && push!(runs, root => info)
    end
    return sort!(runs, by = first)
end

"""
    find_runs(directory = "out"; status = "finished", parameters...)

Return the directories of the runs stored with [`@RunInfo`](@ref) below `directory`
that have the given `status` (`nothing` for any) and the given parameters,
e.g., `find_runs("out"; polydeg = 3)`.
"""
function find_runs(directory = "out"; status = "finished", parameters...)
    runs = filter(read_runs(directory)) do (_, info)
        (status === nothing || info["run"]["status"] == status) &&
            all(isequal(get(info["parameters"], string(key), nothing),
                        toml_value(value)) for (key, value) in parameters)
    end
    return first.(runs)
end

"""
    list_runs(directory = "out"; io = stdout)

Print a table of the runs stored with [`@RunInfo`](@ref) below `directory`.
"""
function list_runs(directory = "out"; io = stdout)
    rows = map(read_runs(directory)) do (dir, info)
        parameters = join((string(key, "=", info["parameters"][key])
                           for key in info["parameter_order"]), ", ")
        wall_time = get(info["run"], "wall_time_s", nothing)
        (relpath(dir, directory), info["run"]["status"],
         wall_time === nothing ? "-" : "$wall_time s", parameters)
    end
    isempty(rows) && return println(io, "No runs found in `", directory, "`.")
    pushfirst!(rows, ("directory", "status", "run time", "parameters"))
    widths = [maximum(row -> length(row[i]), rows) for i in 1:3]
    for row in rows
        println(io, join(rpad.(row[1:3], widths), "  "), "  ", row[4])
    end
    println(io, "--> Use `load_run(directory)` to load a run and its final solution.\n")
    return nothing
end

"""
    restart_file(directory)

Return the restart file with the final solution of the run stored in `directory`.
An elixir continues this run with `mesh = load_mesh(restart_file(directory))` and
`ode = semidiscretize(semi, tspan, restart_file(directory))`.
"""
function restart_file(directory)
    files = TOML.parsefile(joinpath(directory, "run.toml"))["files"]
    haskey(files, "restart") ||
        error("The run in `$directory` has no saved final state; was it finished?")
    return abspath(directory, files["restart"])
end

"""
    load_run(directory)

Load the final solution of a run stored with [`@RunInfo`](@ref). The stored elixir
is evaluated up to the definition of `semi`, with the stored mesh and parameters
in place of their top-level assignments; no time integration is performed.
Returns `(; semi, u_ode, time, info, dir)`, where `info` are the contents of `run.toml`.
"""
function load_run(directory)
    # `include` resolves relative paths with respect to the file currently being
    # included, not the working directory, so make the path absolute first
    directory = abspath(directory)
    info = TOML.parsefile(joinpath(directory, "run.toml"))
    haskey(info["files"], "elixir") ||
        error("The run in `$directory` was not started from an elixir file.")
    restart = restart_file(directory)

    # Evaluate the stored elixir up to the definition of `semi`. Its assignments
    # of the mesh and of the stored parameters (numbers and flags, which may have
    # been changed from outside the elixir) are replaced by the stored values.
    values = Dict{Symbol, Any}(:mesh => load_mesh(restart))
    for (key, value) in info["parameters"]
        value isa Real && (values[Symbol(key)] = value)
    end
    semi_defined = false
    function replace_and_stop(expr)
        semi_defined && return nothing
        if Meta.isexpr(expr, :(=)) && expr.args[1] isa Symbol
            semi_defined = expr.args[1] === :semi
            haskey(values, expr.args[1]) &&
                return Expr(:(=), expr.args[1], values[expr.args[1]])
        end
        return expr
    end
    mod = Module(:AeroTrixiLoadRun)
    Base.include(replace_and_stop, mod, joinpath(directory, info["files"]["elixir"]))
    semi_defined || error("The elixir of the run does not define `semi`.")

    semi = Base.invokelatest(getfield, mod, :semi)
    u_ode = load_restart_file(semi, restart)
    return (; semi, u_ode, time = load_time(restart), info, dir = directory)
end
