# Tests of solve_direct: the Cholesky factorization for a symmetric positive definite matrix, the LU factorization
# otherwise. Every solution is compared with K \ f, which solves the same system with the LU factorization, so the
# two agree to round-off.
using Ferrite
using LinearAlgebra
using SparseArrays
using TopOptEval.FiniteElementAnalysis: solve_direct

"""
    printed(f) -> (value, output)

Runs `f` with its printed output captured.
"""
function printed(f)
    mktemp() do path, io
        value = redirect_stdout(f, io)
        flush(io)
        return value, read(path, String)
    end
end

"""
    box_system(order) -> (K, f, dh, cellvalues, λ, μ, ch)

Box 3 × 1 × 1 of tetrahedra with the interpolation `order`, clamped at x = 0, total force 1 in -z as a uniform
traction on x = 3. The constraints are not applied yet.
"""
function box_system(order)
    grid = generate_grid(Tetrahedron, (6, 2, 2), Vec((0.0, 0.0, 0.0)), Vec((3.0, 1.0, 1.0)))
    return first(printed() do
        λ, μ = create_material_model(1.0, 0.3)
        dh, cellvalues, K, f = setup_problem(grid, order)
        assemble_stiffness_matrix!(K, f, dh, cellvalues, λ, μ)
        fixed = select_nodes_by_plane(grid, [0.0, 0.0, 0.0], [1.0, 0.0, 0.0])
        loaded = select_nodes_by_plane(grid, [3.0, 0.0, 0.0], [1.0, 0.0, 0.0])
        ch = apply_fixed_boundary!(K, f, dh, fixed)
        facets = get_boundary_facets(grid, loaded)
        apply_uniform_surface_traction!(f, dh, grid, facets, [0.0, 0.0, -1.0])
        (K, f, dh, cellvalues, λ, μ, ch)
    end)
end

@testset "Direct solver" begin
    # The stiffness matrix of P1 and P2 tetrahedra with the constraints is symmetric up to round-off and positive
    # definite, so the Cholesky factorization solves it.
    @testset "Stiffness matrix: Cholesky" begin
        for order in (1, 2)
            (K, f, _, _, _, _, ch) = box_system(order)
            apply!(K, f, ch)
            (u, method) = solve_direct(K, f)
            @test method == :cholesky
            @test u ≈ K \ f rtol = 1e-10
        end
    end

    # solve_system prints the factorization and gives the energy 0.5 f·u of the LU factorization. After the call,
    # K and f hold the constraints, so K \ f solves the same system.
    @testset "solve_system uses the Cholesky factorization" begin
        for order in (1, 2)
            (K, f, dh, cellvalues, λ, μ, ch) = box_system(order)
            (result, output) = printed(() -> solve_system(K, f, dh, cellvalues, λ, μ, ch))
            @test occursin("Direct solver: cholesky", output)
            @test result[2] ≈ 0.5 * dot(f, K \ f) rtol = 1e-12
        end
    end

    # Round-off of 1e-15 between K and Kᵀ, as the assembly leaves it, still counts as symmetric.
    @testset "Round-off counts as symmetric" begin
        A = sparse([4.0 1.0 0.0; 1.0 3.0 1.0; 0.0 1.0 2.0])
        A[1, 2] += 1e-15
        b = [1.0, 2.0, 3.0]
        (x, method) = solve_direct(A, b)
        @test method == :cholesky
        @test x ≈ A \ b rtol = 1e-12
    end

    # A matrix that is not symmetric goes to the LU factorization. The upper triangle alone would describe another
    # system.
    @testset "Matrix that is not symmetric: LU" begin
        A = sparse([4.0 1.0 0.0; 0.0 3.0 1.0; 1.0 0.0 2.0])
        b = [1.0, 2.0, 3.0]
        (x, method) = solve_direct(A, b)
        @test method == :lu
        @test A * x ≈ b
    end

    # A symmetric matrix that is not positive definite: the Cholesky factorization fails, the LU factorization solves
    # the system.
    @testset "Symmetric matrix that is not positive definite: LU" begin
        A = sparse([2.0 1.0 0.0; 1.0 -3.0 1.0; 0.0 1.0 2.0])
        b = [1.0, 2.0, 3.0]
        (x, method) = solve_direct(A, b)
        @test method == :lu
        @test A * x ≈ b
    end
end
