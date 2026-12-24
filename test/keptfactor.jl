using DampedLinearSolve, StaticArrays, SparseArrays, LinearAlgebra, Static, Test
import DampedLinearSolve: solve!   # Pardiso, which other test files load, exports a `solve!` too

# A dense or sparse system that keeps the factorization of its undamped `A` (`keepfactor`): the same solutions as
# without it, bit for bit. (The static system's is tested in valuesystem.jl.)
@testset "keptfactor.jl" begin
    DLS = DampedLinearSolve
    n = 30
    # Badly scaled, so that the conditioning scale is not 1, and banded with a full last row and column
    band = [abs(i - j) <= 2 || i == n || j == n ? sin(1.3i * j) : 0.0 for i in 1:n, j in 1:n]
    d = [10.0^(3 * sin(i)) for i in 1:n]
    spd = Matrix(Symmetric(d .* (band + band' + 2n * I) .* d'))
    indefinite = Matrix(Symmetric(d .* (band + band' + Diagonal([isodd(i) ? 2.0n : -2.0n for i in 1:n])) .* d'))
    b1, b2, b3 = ([d[i] * cos(k * i) for i in 1:n] for k in 1:3)
    sc = [1.0 + i for i in 1:n]
    prototype(storage, T) = storage === :dense ? zeros(T, n, n) : SparseMatrixCSC{T, Int}(sparse(band .!= 0))
    setA!(ls, H) = (A = getA(ls); A isa Matrix ? copyto!(A, H) : (for j in 1:n, k in nzrange(A, j); nonzeros(A)[k] = H[rowvals(A)[k], j]; end); ls)
    fill_!(ls, H, b) = (zero!(ls); setA!(ls, H); copyto!(getb(ls), b); ls)
    sol(ls, s) = (st = solve!(ls, s); (copy(getx(ls)), st))
    isvalid(ls) = ls.factor.valid
    offered(T, storage, s) = DLS.offers_eltype(T, storage, s)
    resolve_allocs(ls, s) = (solve!(ls, s); @allocated solve!(ls, s))

    for storage in (:dense, :sparse), T in (Float64, Float32), name in (:auto, :cholesky, :ldl), condition in (true, false)
        s = static(name)
        offered(T, storage, s) || continue
        condition || T === Float64 || continue # Too badly scaled for an unconditioned Float32 factorization
        @testset "$storage, $T, :$name, condition = $condition" begin
            new(keep) = DLS.hessiansystem(prototype(storage, T), s, condition, static(keep))
            plain, kept = new(false), new(true)
            @test plain.factor === nothing && kept.factor isa DLS.KeptFactorization
            same() = isequal(sol(kept, s), sol(plain, s))
            both(f) = (f(plain); f(kept))
            ldl = name === :ldl || plain.solver_ws isa DLS.LDLFactorizations.LDLFactorization # a sparse Float32 :auto may be LDLᵀ
            # Several matrices in turn on one system: each fill begins without a factor
            for (H, status) in ((spd, DLS.Success), (2.5 * spd, DLS.Success), (indefinite, ldl ? DLS.Indefinite : DLS.NotPositiveDefinite), (spd, DLS.Success))
                both(ls -> (fill_!(ls, H, b1); dampen!(ls, 0.0)))
                @test !isvalid(kept)
                # A damped solve neither computes a factor nor uses one
                both(ls -> dampen!(ls, 0.5, sc))
                @test same() && !isvalid(kept)
                both(ls -> dampen!(ls, 0.0))
                @test same() && isvalid(kept) == (status != DLS.NotPositiveDefinite)
                @test last(sol(kept, s)) == status
                # A new b alone keeps it, and so do damped solves, which overwrite the system's scratch
                for (b, damping) in ((b2, (0.0,)), (b3, (0.25, sc)), (b1, (0.0,)), (b2, (0.5,)), (b3, (0.0,)))
                    both(ls -> (copyto!(getb(ls), b); dampen!(ls, damping...)))
                    @test same() && isvalid(kept) == (status != DLS.NotPositiveDefinite)
                end
                # A right-hand side that is not finite is a failed solve, and the factor stays
                both(ls -> getb(ls)[3] = NaN)
                @test last(sol(kept, s)) == last(sol(plain, s)) == DLS.NotPositiveDefinite
                both(ls -> copyto!(getb(ls), b1))
                @test same()
            end
            # After a damping so large that the conditioning scale is computed again, an undamped solve with the kept factor
            # is still that of a fresh fill. (Without one it has the later scale, by which `:ldl` may pivot differently.)
            for H in (ldl ? (spd, indefinite) : (spd,))
                fill_!(kept, H, b1); solve!(kept, s)
                dampen!(kept, 1e8, sc); solve!(kept, s)
                dampen!(kept, 0.0); copyto!(getb(kept), b2)
                @test isequal(sol(kept, s), sol(fill_!(new(false), H, b2), s))
            end
            fill_!(kept, spd, b1); solve!(kept, s)
            # It is used: `A` written without `zero!`, against the contract, is not seen by an undamped solve
            before = sol(kept, s)
            setA!(kept, 4 * spd)
            @test isequal(sol(kept, s), before)
            dampen!(kept, 1e-3)
            @test sol(kept, s)[1] != before[1]
            dampen!(kept, 0.0)
            # A `sharex` form shares `A`, so it shares the factor, whichever of the two is filled or solves first
            shared = sharex(kept, new(true))
            @test shared !== kept && shared.factor === kept.factor
            fill_!(shared, spd, b1)
            @test !isvalid(kept)
            fill_!(plain, spd, b1)
            @test isequal(sol(shared, s), sol(plain, s)) && isvalid(kept) && same()
            zero!(kept)
            @test !isvalid(shared)
            # A structure copy has an `A` of its own, and no place for a factor
            copy_ = copy_structure(fill_!(kept, spd, b1))
            @test copy_.factor === nothing && getA(copy_) !== getA(kept)
            solve!(kept, s)
            fill_!(copy_, 2.5 * spd, b2); fill_!(plain, 2.5 * spd, b2)
            @test isequal(sol(copy_, s), sol(plain, s))
            fill_!(plain, spd, b1)
            @test same()
            # Nothing allocates where the solve without a kept factor does not
            if resolve_allocs(plain, s) == 0
                @test resolve_allocs(kept, s) == 0
            end
        end
    end
    # Built by the contract's function; the solvers whose factorization is not kept give a system without one
    for H in (zeros(n, n), n, prototype(:sparse, Float64), Diagonal(ones(n)))
        @test makehessiansystem(H, :auto; keepfactor = static(true)).factor isa DLS.KeptFactorization
        @test makehessiansystem(H, :auto).factor === makehessiansystem(H, :qr; keepfactor = static(true)).factor === nothing
    end
end
