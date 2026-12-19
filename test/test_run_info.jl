module TestRunInfo

using Test
using Trixi
using AeroTrixi
using AeroTrixi: run_label, parameter_hash
using OrdinaryDiffEqLowStorageRK
using TOML

# a small, fast problem to run
function small_semi()
    equations = LinearScalarAdvectionEquation2D((1.0, 1.0))
    mesh = TreeMesh((-1.0, -1.0), (1.0, 1.0), initial_refinement_level = 2,
                    periodicity = true)
    return SemidiscretizationHyperbolic(mesh, equations,
                                        initial_condition_convergence_test,
                                        DGSEM(polydeg = 3),
                                        boundary_conditions = boundary_condition_periodic)
end

function run_small(semi, run_info)
    ode = semidiscretize(semi, (0.0, 0.1))
    return solve(ode, CarpenterKennedy2N54(williamson_condition = false);
                 dt = 0.01, save_everystep = false, callback = run_info.callback)
end

# An elixir with adaptive mesh refinement and a CFL-based time step, as a file,
# since `load_run` rebuilds the semidiscretization from the stored elixir
const ELIXIR = """
using Trixi
using AeroTrixi
using OrdinaryDiffEqLowStorageRK

polydeg = 3
cfl = 1.0
equations = LinearScalarAdvectionEquation2D((1.0, 1.0))
mesh = P4estMesh((2, 2), polydeg = 1, coordinates_min = (-1.0, -1.0),
                 coordinates_max = (1.0, 1.0), initial_refinement_level = 1,
                 periodicity = true)
solver = DGSEM(polydeg = polydeg, surface_flux = flux_lax_friedrichs)
semi = SemidiscretizationHyperbolic(mesh, equations, initial_condition_gauss, solver,
                                    boundary_conditions = boundary_condition_periodic)

ode = semidiscretize(semi, (0.0, 0.25))
amr_controller = ControllerThreeLevel(semi, IndicatorMax(semi, variable = first),
                                      base_level = 1, med_level = 2, med_threshold = 0.1,
                                      max_level = 3, max_threshold = 0.6)
amr_callback = AMRCallback(semi, amr_controller, interval = 2)
run_info = @RunInfo(semi; parameters = (; polydeg, cfl), save_dt = 0.1,
                    solution_variables = cons2cons, output_root = OUTPUT_ROOT)
callbacks = CallbackSet(amr_callback, StepsizeCallback(cfl = cfl), run_info.callback)
sol = solve(ode, CarpenterKennedy2N54(williamson_condition = false);
            dt = 1.0, save_everystep = false, callback = callbacks)
"""

@testset "RunInfo" begin
    root = mktempdir()
    semi = small_semi()

    @testset "run label" begin
        params = Pair{String, Any}["polydeg" => 3, "mesh_size" => 0.1]
        # the given order is kept
        @test run_label(params, nothing, "elixir.jl") == "polydeg=3__mesh_size=0.1"
        @test run_label(reverse(params), nothing, "elixir.jl") ==
              "mesh_size=0.1__polydeg=3"
        @test run_label(Pair{String, Any}[], nothing, "elixir.jl") == "default"
        @test startswith(run_label(Pair{String, Any}[], nothing, nothing), "run_")

        # the hash has 5 characters and does not depend on the order
        hash = parameter_hash(params)
        @test occursin(r"^[0-9a-z]{5}$", hash)
        @test hash == parameter_hash(reverse(params))
        @test hash != parameter_hash(Pair{String, Any}["polydeg" => 3,
                                                       "mesh_size" => 0.2])
        @test hash == "dkiue" # the same in all Julia versions

        # a name is used as prefix of the hash
        @test run_label(params, "my run", "elixir.jl") == "my-run_" * hash
        @test run_label(Pair{String, Any}[], "my run", "elixir.jl") == "my-run"

        # long names are cut after a parameter and get the hash of all parameters
        many = Pair{String, Any}["parameter_$i" => i / 8 for i in 1:8]
        label = run_label(many, nothing, "elixir.jl")
        @test label ==
              "parameter_1=0.125__parameter_2=0.25__parameter_3=0.375_" *
              parameter_hash(many)
        @test length(label) <= 66
        many[8] = "parameter_8" => 2.0
        @test run_label(many, nothing, "elixir.jl") != label
    end

    @testset "directory and description" begin
        run_info = @RunInfo(semi; parameters = (; polydeg = 3, cfl = 0.5),
                            output_root = root)
        @test run_info.elixir == "test_run_info"
        @test run_info.dir == joinpath(root, "test_run_info", "polydeg=3__cfl=0.5")
        @test isfile(joinpath(run_info.dir, "test_run_info.jl"))
        @test occursin("restart_*.h5", read(joinpath(run_info.dir, "setup.txt"), String))
        toml = TOML.parsefile(joinpath(run_info.dir, "run.toml"))
        @test toml["format_version"] == 1
        @test toml["run"]["status"] == "created"
        @test toml["parameters"] == Dict("polydeg" => 3, "cfl" => 0.5)
        @test toml["parameter_order"] == ["polydeg", "cfl"]
        @test !haskey(toml["environment"], "hostname")
        @test occursin("RunInfo", sprint(show, MIME"text/plain"(), run_info.callback))

        run_small(semi, run_info)
        toml = TOML.parsefile(joinpath(run_info.dir, "run.toml"))
        @test toml["run"]["status"] == "finished"
        @test toml["result"]["final_time"] ≈ 0.1
        @test toml["result"]["n_elements"] == 16
        @test !haskey(toml, "output")
        @test isfile(joinpath(run_info.dir, toml["files"]["restart"]))
        @test isfile(joinpath(run_info.dir, toml["files"]["mesh"]))
        @test Trixi.load_time(joinpath(run_info.dir, toml["files"]["restart"])) ≈ 0.1
    end

    @testset "find_runs and list_runs" begin
        other = @RunInfo(semi; parameters = (; polydeg = 4, cfl = 0.5),
                         output_root = root)
        # created, but not run: only found when asking for all states
        @test find_runs(root) == [joinpath(root, "test_run_info", "polydeg=3__cfl=0.5")]
        @test length(find_runs(root; status = nothing)) == 2
        run_small(semi, other)
        @test length(find_runs(root)) == 2
        @test find_runs(root; polydeg = 4) == [other.dir]
        @test isempty(find_runs(root; polydeg = 5))
        @test isempty(find_runs(joinpath(root, "does_not_exist")))

        table = sprint(io -> list_runs(root; io))
        @test length(split(strip(table), '\n')) == 3
        @test occursin("polydeg=4, cfl=0.5", table)
        @test occursin("finished", table)
        @test occursin("No runs found",
                       sprint(io -> list_runs(joinpath(root, "nothing"); io)))
    end

    @testset "the same parameters replace a previous run" begin
        dir = joinpath(root, "test_run_info", "polydeg=3__cfl=0.5")
        touch(joinpath(dir, "old_result.txt"))
        run_info = @RunInfo(semi; parameters = (; polydeg = 3, cfl = 0.5),
                            output_root = root)
        @test run_info.dir == dir
        @test !isfile(joinpath(dir, "old_result.txt"))
    end

    @testset "directories not created by RunInfo are not deleted" begin
        dir = joinpath(root, "test_run_info", "mine")
        mkpath(dir)
        touch(joinpath(dir, "important.txt"))
        @test_throws ErrorException @RunInfo(semi; name = "mine", output_root = root)
        @test isfile(joinpath(dir, "important.txt"))
    end

    @testset "solution output and load_run" begin
        dir = mktempdir()
        elixir = joinpath(dir, "elixir_small.jl")
        write(elixir, ELIXIR)
        mod = Module()
        @eval mod OUTPUT_ROOT=$dir
        trixi_include(mod, elixir)
        sol = @eval mod sol
        run_dir = only(find_runs(dir))
        @test run_dir == joinpath(dir, "elixir_small", "polydeg=3__cfl=1.0")

        # the solution is saved at the start, every 0.1, and at the end
        toml = TOML.parsefile(joinpath(run_dir, "run.toml"))
        output = toml["output"]
        @test output["kind"] == "trixi_solution"
        @test output["solution_variables"] == "cons2cons"
        @test output["variables"] == ["scalar"]
        @test [file["time"] for file in output["files"]] ≈ [0.0, 0.1, 0.2, 0.25]
        @test all(isfile(joinpath(run_dir, file["file"])) for file in output["files"])
        @test all(isfile(joinpath(run_dir, file["mesh"])) for file in output["files"])
        @test output["files"][end]["timestep"] == toml["result"]["timesteps"]
        @test occursin("solution_*.h5", read(joinpath(run_dir, "setup.txt"), String))

        # the final state is restored exactly, including the adapted mesh
        stored_run = load_run(run_dir)
        @test stored_run.time ≈ 0.25
        @test stored_run.info["result"]["n_elements"] ==
              Trixi.nelements(stored_run.semi.solver, stored_run.semi.cache) > 16
        @test stored_run.u_ode == sol.u[end]

        # a changed parameter is restored when loading
        trixi_include(mod, elixir, polydeg = 2)
        stored_run = load_run(only(find_runs(dir; polydeg = 2)))
        @test Trixi.polydeg(stored_run.semi.solver) == 2
        @test stored_run.u_ode == (@eval mod sol).u[end]
    end
end

end # module
