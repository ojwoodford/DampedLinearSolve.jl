using DampedLinearSolve, Static

# A linear system with a right-hand side `b`, a solution `x` and a damping, for tests that solve one problem several
# times: `damp!` sets the damping of the solves that follow, and `solve!(p, linsolver)` solves into `p.x`. Any other
# property is the system's, and the contract's queries take the problem as they take its system.
if !@isdefined(Problem)
    mutable struct Problem{S, V}
        const ls::S
        const b::V
        const x::V
        lambda::Float64
        scaling::Union{Nothing, Vector{Float64}}
    end
    Problem(ls, b = zerovector(ls)) = Problem(ls, b, zero(b), 0.0, nothing)
    Base.getproperty(p::Problem, f::Symbol) = f in (:ls, :b, :x, :lambda, :scaling) ? getfield(p, f) : getproperty(getfield(p, :ls), f)
    hessianproblem(args...; kwargs...) = Problem(makehessiansystem(args...; kwargs...))
    jacobianproblem(args...) = Problem(makejacobiansystem(args...))
    damp!(p::Problem, lambda, scaling = nothing) = (p.lambda = lambda; p.scaling = scaling; p)
    DampedLinearSolve.solve!(p::Problem, s::Symbol) = DampedLinearSolve.solve!(p, static(s))
    DampedLinearSolve.solve!(p::Problem, s::StaticSymbol = static(:auto)) = DampedLinearSolve.solve!(p.x, p.ls, p.b, s, p.lambda, p.scaling)
    for f in (:getA, :max_diag, :isfinitesystem, :systemeltype, :dampingfloor)
        @eval DampedLinearSolve.$f(p::Problem) = DampedLinearSolve.$f(p.ls)
    end
    DampedLinearSolve.zero!(p::Problem) = (DampedLinearSolve.zero!(p.ls); fill!(p.b, 0.0); p)
    DampedLinearSolve.getdiag!(d, p::Problem) = DampedLinearSolve.getdiag!(d, p.ls)
    DampedLinearSolve.quadratic_model_change(p::Problem, dx) = DampedLinearSolve.quadratic_model_change(p.ls, p.b, dx)
    DampedLinearSolve.copy_structure(p::Problem) = Problem(DampedLinearSolve.copy_structure(p.ls))
end
