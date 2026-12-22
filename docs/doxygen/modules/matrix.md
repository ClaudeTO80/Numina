Storage: Dense and Sparse Matrices {#matrix_module}
===================================================

The module `numina::matrix` owns the memory of dense and sparse vectors and
matrices once, in a layout that the numerical backends can read without copying
it. Its headers are in `modules/storage/include/numina/`, and its target is the
`numina` interface library, which every other module links to.

## Dense matrices

matrix::DenseMatrix stores its elements in column-major order, in memory from
the aligned allocator. The leading dimension is rounded up so that every column
starts on a 64-byte boundary: \f$\operatorname{lda}\f$ is the smallest multiple
of \f$L = \texttt{kAlignment}/\texttt{sizeof}(T)\f$ that is at least
\f$\max(m, 1)\f$. Views are `std::mdspan`, and `to_blas()` returns the view
that the BLAS and LAPACKE wrappers take, with no copy.

## Sparse matrices

matrix::CompressedMatrix holds a sparse matrix in compressed row form
(`matrix::SparseMatrixCSR`, `matrix::Major::row`) or compressed column form
(`matrix::SparseMatrixCSC`, `matrix::Major::col`). The sparsity pattern lives in a
shared `Topology`. Matrices built with the same pattern refer to the same
topology through a `TopologyHandle`, and `scale_values` changes the values without
touching the pattern.

## Temporaries

matrix::Arena is a linear allocator with checkpoints. Each block is aligned to
64 bytes. Its purpose is to hold temporary buffers in a loop without allocating
them each time.

## Orderings

`ordering.hpp` gives the permutations used before a sparse factorization:

- symmetric: `reverse_cuthill_mckee`, `minimum_degree_order`,
  `approximate_minimum_degree_order`, applied with `permute_symmetric`;
- column: `colamd_order`, applied with `permute_columns`;
- `elimination_fill` counts the fill-in that a given permutation produces.

## Arithmetic and comparisons

- `dense_arith.hpp`: operators on DenseMatrix. The matrix product calls BLIS
  `gemm` for float and double, so this header needs CBLAS. Shape mismatches are
  reported by exceptions.
- `sparse_arith.hpp`: scalar operators on CompressedMatrix, which keep the
  sparsity pattern shared.
- `where_expr.hpp`: the same `find` and `where` with a text expression in `x`, evaluated by ExprTk (option `NUMINA_EXPRTK`). Only `x` is bound, so the sparse cost rule of `where.hpp` holds. Errors are `Error::expression_error`.
- `where.hpp`: selection by a predicate `bool(T)` on `DenseMatrix` and `CompressedMatrix`. `find` returns the sorted column-major linear indices; `where` returns a 0/1 mask of the same shape. Sparse cost is O(nnz) when the predicate is false on zero, O(rows × cols) otherwise.
- `compare.hpp` and `sparse_compare.hpp`: element-wise comparisons as named
  functions (`compare_three_way`, `less`, `less_equal`, `greater`,
  `greater_equal`, `equal`). They return `std::expected`, so a NaN or a shape
  mismatch is a value, not an exception.

## Input and output

`io/` reads and writes matrices in two standard formats:

- Matrix Market: the `coordinate` format for CompressedMatrix (real, integer and
  pattern, general, symmetric and skew-symmetric), and the `array` format for
  DenseMatrix (`io/matrix_market_dense.hpp`);
- Harwell-Boeing for CompressedMatrix in CSC form (RUA, RSA and RZA), with the
  Fortran fixed-width descriptors. Right-hand sides are not read.

Readers return `std::expected`. A failure carries an `io::IoError` code, and a
syntax error carries an `io::ParseError` with the 1-based line number.

## Source files and tests

`dense_matrix.hpp`, `sparse_matrix.hpp`, `arena.hpp`, `aligned_allocator.hpp`,
`ordering.hpp`, `dense_arith.hpp`, `sparse_arith.hpp`, `compare.hpp`,
`sparse_compare.hpp`, `where.hpp`, `where_expr.hpp`, `error.hpp` and `io/` in `modules/storage/include/numina/`.
Tests in `modules/storage/tests/`, built by the CMake targets `numina_*`.
