# The fill-reducing ordering of a sparse Cholesky factorization. Julia's CHOLMOD analyses with AMD alone, which is cheap
# and good for a matrix whose factor stays sparse. On a reduced camera system, METIS's nested dissection leaves a quarter
# to a half of AMD's floating-point operations, but takes about as long to find as AMD's whole analysis. The matrix
# decides, each time it is analysed: nothing here is an option, and no caller may rely on which ordering it got.

# METIS is tried when AMD's factorization costs at least this many floating-point operations per stored entry of `A`: the
# ordering's cost is in proportion to the entries. Measured on 15 iterations of bundle adjustment (Apple M1 Pro, 8 threads):
# no slower at 2 600 to 6 000 operations per entry, 1.8 to 2.5 times faster at 20 000. Lower ratios were not measured.
const METIS_MIN_FLOPS_PER_ENTRY = 2500
# ... and when it costs at least this many times the least that any ordering could reach: a factor holds at least the
# entries of `A`, so at least nnz²/n operations. A nearly full matrix is close to that bound (4/3 of it when full). A starting
# value: the systems measured were at 3.6 to 32.
const METIS_MIN_FLOPS_OVER_BOUND = 2

trymetis(flops, entries, n) = flops >= METIS_MIN_FLOPS_PER_ENTRY * entries && flops >= METIS_MIN_FLOPS_OVER_BOUND * entries^2 / n

# METIS's ordering of the symmetric `A`, or `nothing` where SuiteSparse was built without METIS. `LibSuiteSparse` is not
# public (see sparsejacobiansystem.jl); the public `nested_dissection = true` is no substitute, as CHOLMOD then skips METIS
# unless AMD's factor holds five times the entries of `A`, which a reduced camera system's does not.
function metisordering(A::CHOLMOD.Sparse{<:Any, Ti}) where Ti
    perm = Vector{Ti}(undef, size(A, 1))
    try
        cholmodmetis(A, perm)
    catch err
        err isa CHOLMOD.CHOLMODException || rethrow()   # COV_EXCL_LINE: Julia's own builds have METIS
        return nothing                                  # COV_EXCL_LINE
    end
    perm .+= one(Ti)
    return perm
end
cholmodmetis(A::CHOLMOD.Sparse{<:Any, Int64}, perm) = LSS.cholmod_l_metis(pointer(A), C_NULL, 0, 0, perm, CHOLMOD.getcommon(Int64))
cholmodmetis(A::CHOLMOD.Sparse{<:Any, Int32}, perm) = LSS.cholmod_metis(pointer(A), C_NULL, 0, 0, perm, CHOLMOD.getcommon(Int32))

function analyzecholesky(A::CHOLMOD.Sparse{<:Any, Ti}) where Ti
    # The analysis leaves its predictions in CHOLMOD's `Common`: the operations of the factorization, and the entries of a triangle of A
    factor = CHOLMOD.symbolic(A)
    common = CHOLMOD.getcommon(Ti)
    flops = common[].fl
    trymetis(flops, common[].anz, size(A, 1)) || return factor
    perm = metisordering(A)
    isnothing(perm) && return factor
    metisfactor = CHOLMOD.symbolic(A; perm, postorder = true)
    return common[].fl < flops ? metisfactor : factor
end
