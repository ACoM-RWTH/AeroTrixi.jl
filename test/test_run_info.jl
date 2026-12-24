module TestRunInfo

using Test
using Trixi
using AeroTrixi
using AeroTrixi: run_label, parameter_hash
using TOML

# An elixir with adaptive mesh refinement and a CFL-based time step, as a file,
# since `load_run` rebuilds the semidiscretization from the stored elixir
const ELIXIR = """
using Trixi
using AeroTrixi
using OrdinaryDiffEqLowStorageRK

polydeg = 3
cfl = 1.0
tend = 0.25
restart_from = nothing
equations = LinearScalarAdvectionEquation2D((1.0, 1.0))
mesh = P4estMesh((2, 2), polydeg = 1, coordinates_min = (-1.0, -1.0),
                 coordinates_max = (1.0, 1.0), initial_refinement_level = 1,
                 periodicity = true)
restart_from === nothing || (mesh = load_mesh(restart_file(restart_from)))
solver = DGSEM(polydeg = polydeg, surface_flux = flux_lax_friedrichs)
semi = SemidiscretizationHyperbolic(mesh, equations, initial_condition_gauss, solver,
                                    boundary_conditions = boundary_condition_periodic)

ode = restart_from === nothing ? semidiscretize(semi, (0.0, tend)) :
      semidiscretize(semi, (load_time(restart_file(restart_from)), tend),
                     restart_file(restart_from))
amr_controller = ControllerThreeLevel(semi, IndicatorMax(semi, variable = first),
                                      base_level = 1, med_level = 2, med_threshold = 0.1,
                                      max_level = 3, max_threshold = 0.6)
amr_callback = AMRCallback(semi, amr_controller, interval = 2)
run_info = @RunInfo(semi; parameters = (; polydeg, cfl, tend), save_dt = 0.1,
                    solution_variables = cons2cons, output_root = OUTPUT_ROOT,
                    restart_from)
callbacks = CallbackSet(amr_callback, StepsizeCallback(cfl = cfl), run_info.callback)
sol = solve(ode, CarpenterKennedy2N54(williamson_condition = false);
            dt = 1.0, save_everystep = false, callback = callbacks)
"""

@testset "RunInfo" begin
    @testset "run label" begin
        params = Pair{String, Any}["polydeg" => 3, "mesh_size" => 0.1]
        hash = parameter_hash(params)
        @test hash == parameter_hash(reverse(params)) == "dkiue" # in all Julia versions
        # the given order is kept; a name is used as prefix of the hash
        @test run_label(params, nothing, "elixir.jl") == "polydeg=3__mesh_size=0.1"
        @test run_label(reverse(params), "my run", "elixir.jl") == "my-run_" * hash
        @test run_label(Pair{String, Any}[], nothing, "elixir.jl") == "default"
        @test startswith(run_label(Pair{String, Any}[], nothing, nothing), "run_")
        # long names are cut after a parameter and get the hash of all parameters
        many = Pair{String, Any}["parameter_$i" => i / 8 for i in 1:8]
        @test run_label(many, nothing, "elixir.jl") ==
              "parameter_1=0.125__parameter_2=0.25__parameter_3=0.375_" *
              parameter_hash(many)
    end

    root = mktempdir()
    elixir = joinpath(root, "elixir_small.jl")
    write(elixir, ELIXIR)
    mod = Module()
    @eval mod OUTPUT_ROOT=$root
    trixi_include(mod, elixir)
    sol = @eval mod sol
    dir = joinpath(root, "elixir_small", "polydeg=3__cfl=1.0__tend=0.25")

    @testset "description and output of a run" begin
        @test find_runs(root) == [dir]
        toml = TOML.parsefile(joinpath(dir, "run.toml"))
        @test toml["format_version"] == 1
        @test toml["run"]["status"] == "finished"
        @test toml["parameters"] == Dict("polydeg" => 3, "cfl" => 1.0, "tend" => 0.25)
        @test toml["result"]["final_time"] ≈ 0.25
        @test !haskey(toml["environment"], "hostname")
        @test occursin("solution_*.h5", read(joinpath(dir, "setup.txt"), String))
        @test occursin("RunInfo", sprint(show, MIME"text/plain"(), (@eval mod run_info)))

        # the solution is saved at the start, every 0.1, and at the end
        output = toml["output"]
        @test output["variables"] == ["scalar"]
        @test [file["time"] for file in output["files"]] ≈ [0.0, 0.1, 0.2, 0.25]
        @test all(isfile(joinpath(dir, file[key]))
                  for file in output["files"], key in ("file", "mesh"))
    end

    @testset "load_run, find_runs and list_runs" begin
        # the final state is restored exactly, including the adapted mesh
        stored_run = load_run(dir)
        @test stored_run.time ≈ 0.25
        @test Trixi.nelements(stored_run.semi.solver, stored_run.semi.cache) > 16
        @test stored_run.u_ode == sol.u[end]

        # a changed parameter gives a second run and is restored when loading
        trixi_include(mod, elixir, polydeg = 2)
        @test length(find_runs(root)) == 2
        @test isempty(find_runs(root; polydeg = 5))
        stored_run = load_run(only(find_runs(root; polydeg = 2)))
        @test Trixi.polydeg(stored_run.semi.solver) == 2
        @test stored_run.u_ode == (@eval mod sol).u[end]

        table = sprint(io -> list_runs(root; io))
        @test length(split(strip(table), '\n')) == 4 # header, two runs, hint
        @test occursin("finished", table) &&
              occursin("polydeg=2, cfl=1.0, tend=0.25", table)
    end

    @testset "continuing a run" begin
        trixi_include(mod, elixir, tend = 0.4, restart_from = dir)
        continued = @eval mod sol
        @test continued.t[1] ≈ 0.25 && continued.t[end] ≈ 0.4
        continued_dir = (@eval mod run_info).dir
        @test basename(continued_dir) == "continued_polydeg=3__cfl=1.0__tend=0.4"
        toml = TOML.parsefile(joinpath(continued_dir, "run.toml"))
        @test toml["run"]["restart_from"] == dir
        @test toml["output"]["files"][1]["time"] ≈ 0.25
        @test all(isfile(joinpath(continued_dir, file["mesh"]))
                  for file in toml["output"]["files"])
        rm(continued_dir, recursive = true)
    end

    @testset "replacing and protecting directories" begin
        semi = @eval mod semi
        # the same parameters replace a previous run, which is then not finished
        touch(joinpath(dir, "old_result.txt"))
        RunInfo(semi; source = elixir, parameters = (; polydeg = 3, cfl = 1.0, tend = 0.25),
                output_root = root)
        @test !isfile(joinpath(dir, "old_result.txt"))
        @test length(find_runs(root)) == 1 && length(find_runs(root; status = nothing)) == 2

        # directories not created by RunInfo are not deleted
        mkpath(joinpath(root, "elixir_small", "mine"))
        touch(joinpath(root, "elixir_small", "mine", "important.txt"))
        @test_throws ErrorException RunInfo(semi; source = elixir, name = "mine",
                                            output_root = root)
        @test isfile(joinpath(root, "elixir_small", "mine", "important.txt"))
    end
end

end # module
