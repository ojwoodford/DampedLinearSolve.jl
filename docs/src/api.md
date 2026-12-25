# API Reference

Every exported name, and nothing else.

```@docs
DampedLinearSolve
```

## Systems and their construction

```@docs
AbstractLinearSystem
makehessiansystem
makejacobiansystem
structurekey
analyzecholesky
checkhessian
checkjacobian
check_jacobian_linsolver
jacobian_ncols
jacobian_nrows
checklinsolver
validatelinsolver
```

## Filling

```@docs
getA
zerovector
zero!
getJ
getr
gradient!
markstale!
```

## Solving

```@docs
solve!
factorize!!
SolveStatus
Success
NotPositiveDefinite
Indefinite
```

## Queries on the undamped system

```@docs
max_diag
getdiag!
quadform
quadratic_model_change
dampingfloor
isfinitesystem
systemeltype
```

## The may-mutate forms, and filling by value

```@docs
zero!!
solve!!
getdiag!!
fillsbyvalue
sethessian
```

## The spare system

```@docs
copy_structure
```

## Conformance

```@docs
check_linear_system
conformance_matrix
conformance_fill!
conformance_fillb!
conformance_traits
```
