# Run information

[`@RunInfo`](@ref) stores the output of each simulation run in its own directory,
together with a description of the run. [`list_runs`](@ref) and [`find_runs`](@ref)
show and select the stored runs, and [`load_run`](@ref) loads the final solution
of a run again.

```@autodocs
Modules = [AeroTrixi]
Pages = ["output/run_info.jl"]
```
