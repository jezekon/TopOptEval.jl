module FiniteElementAnalysis

using Ferrite
using LinearAlgebra
using SparseArrays
using StaticArrays
using Preconditioners
using Printf

# Exported functions
export create_material_model,
    setup_problem,
    assemble_stiffness_matrix!,
    get_node_dofs,
    apply_fixed_boundary!,
    apply_sliding_boundary!,
    apply_force!,
    solve_system,
    calculate_stresses,
    create_simp_material_model,
    assemble_stiffness_matrix_simp!,
    calculate_stresses_simp,
    solve_system_simp,
    solve_system_adaptive

# The package does not fix a system of units: energy comes out in force x length.
const ENERGY_UNIT_LABEL = "force·length (mJ for N-mm-MPa, J for N-m-Pa)"

# =============================================================================
# SHARED FACE CONNECTIVITY DEFINITIONS
# =============================================================================
# These definitions match Ferrite's internal face ordering and are used by
# both SelectNodesForBC.jl and SurfaceTraction.jl

"""
    get_face_nodes(cell::Ferrite.AbstractCell)

Returns face node connectivity for a given cell type.
CRITICAL: Node ordering matches Ferrite's internal convention for correct
FacetValues integration.

# Returns
- `Vector{NTuple}`: Array of tuples containing local node indices for each face
"""
function get_face_nodes(cell::Ferrite.Tetrahedron)
    # Ferrite convention: ((1,3,2), (1,2,4), (2,3,4), (1,4,3))
    return [(1, 3, 2), (1, 2, 4), (2, 3, 4), (1, 4, 3)]
end

function get_face_nodes(cell::Ferrite.Hexahedron)
    # Ferrite convention: ((1,4,3,2), (1,2,6,5), (2,3,7,6), (3,4,8,7), (1,5,8,4), (5,6,7,8))
    return [
        (1, 4, 3, 2),  # face 1 - bottom (z=0)
        (1, 2, 6, 5),  # face 2 - front (y=0)
        (2, 3, 7, 6),  # face 3 - right (x=1)
        (3, 4, 8, 7),  # face 4 - back (y=1)
        (1, 5, 8, 4),  # face 5 - left (x=0)
        (5, 6, 7, 8),  # face 6 - top (z=1)
    ]
end

function get_face_nodes(cell::Ferrite.Triangle)
    # Edges for 2D triangle
    return [(1, 2), (2, 3), (3, 1)]
end

function get_face_nodes(cell::Ferrite.Quadrilateral)
    # Edges for 2D quadrilateral
    return [(1, 2), (2, 3), (3, 4), (4, 1)]
end

# Export for use by other modules
export get_face_nodes

# =============================================================================

include("SelectNodesForBC.jl")
export select_nodes_by_plane, select_nodes_by_circle

include("VolumeForce.jl")
export apply_volume_force!,
    apply_gravity!, apply_acceleration!, apply_variable_density_volume_force!

# Include the robust solver module
include("RobustSolver.jl")
export solve_system_robust, solve_system_robust_simp, SolverConfig

include("SurfaceTraction.jl")
export get_boundary_facets,
    apply_surface_traction!, apply_uniform_surface_traction!, compute_boundary_area

"""
    create_material_model(youngs_modulus::Float64, poissons_ratio::Float64)

Creates material constants for a linearly elastic material.

Parameters:

  - `youngs_modulus`: Young's modulus in Pa
  - `poissons_ratio`: Poisson's ratio

Returns:

  - lambda and mu coefficients for Hooke's law
"""
function create_material_model(youngs_modulus::Float64, poissons_ratio::Float64)
    # Lamé coefficients
    λ = youngs_modulus * poissons_ratio / ((1 + poissons_ratio) * (1 - 2 * poissons_ratio))
    μ = youngs_modulus / (2 * (1 + poissons_ratio))

    return λ, μ
end

"""
    constitutive_relation(ε, λ, μ)

Applies linear elastic relationship between strain and stress (Hooke's law).

Parameters:

  - `ε`: strain tensor
  - `λ`: first Lamé coefficient
  - `μ`: second Lamé coefficient (shear modulus)

Returns:

  - stress tensor
"""
function constitutive_relation(ε, λ, μ)
    # Linear elasticity: σ = λ*tr(ε)*I + 2μ*ε
    return λ * tr(ε) * one(ε) + 2μ * ε
end

"""
    setup_problem(grid::Grid, interpolation_order::Int=1)

Sets up the finite element problem for the given grid.
Automatically detects the cell type (tetrahedron or hexahedron) and creates appropriate interpolation.

Parameters:

  - `grid`: Computational mesh (Ferrite Grid)
  - `interpolation_order`: Order of the Lagrange interpolation (default: 1)

Returns:

  - Tuple containing:

      + DofHandler for managing degrees of freedom
      + CellValues for interpolation and integration
      + Global stiffness matrix K
      + Global load vector f  # 3D problem
"""
function setup_problem(grid::Grid, interpolation_order::Int = 1)
    dim = 3  # 3D problem

    # Determine the cell type from the grid
    # We need to find what type of cells are in the grid
    # Get the first cell to determine the type
    cell_type = typeof(getcells(grid, 1))

    # Choose appropriate reference shape based on cell type
    if cell_type <: Ferrite.Hexahedron
        println("Setting up problem with hexahedral elements")
        ip = Lagrange{RefHexahedron,interpolation_order}()^dim  # vector interpolation for hexahedrons
        # Gauss rule with order + 1 points per direction: 2 points leave a Q2 element with
        # spurious zero-energy modes
        qr = QuadratureRule{RefHexahedron}(interpolation_order + 1)
    else  # Default to tetrahedron
        println("Setting up problem with tetrahedral elements")
        ip = Lagrange{RefTetrahedron,interpolation_order}()^dim  # vector interpolation for tetrahedrons
        # Exact for the stiffness of a straight-sided Pk tetrahedron, degree 2(k - 1)
        qr = QuadratureRule{RefTetrahedron}(max(2, 2 * (interpolation_order - 1)))
    end

    # Create cell values
    cellvalues = CellValues(qr, ip)

    # Set up the FE problem
    dh = DofHandler(grid)
    add!(dh, :u, ip)  # add displacement field
    close!(dh)

    # Allocate solution vectors and system matrices
    n_dofs = ndofs(dh)
    println("Number of DOFs: $n_dofs")
    K = allocate_matrix(dh)
    f = zeros(n_dofs)

    return dh, cellvalues, K, f
end

"""
    assemble_stiffness_matrix!(K, f, dh, cellvalues, λ, μ)

Assembles the global stiffness matrix and initializes the load vector.

Parameters:

  - `K`: global stiffness matrix (modified in-place)
  - `f`: global load vector (modified in-place)
  - `dh`: DofHandler
  - `cellvalues`: CellValues for interpolation and integration
  - `λ`, `μ`: material parameters

Returns:

  - nothing (modifies K and f in-place)
"""
function assemble_stiffness_matrix!(K, f, dh, cellvalues, λ, μ)
    # Element stiffness matrix and internal force vector
    n_basefuncs = getnbasefunctions(cellvalues)
    ke = zeros(n_basefuncs, n_basefuncs)
    fe = zeros(n_basefuncs)

    # Create an assembler
    assembler = start_assemble(K, f)

    # Iterate over all cells and assemble global matrices
    for cell in CellIterator(dh)
        reinit!(cellvalues, cell)
        fill!(ke, 0.0)
        fill!(fe, 0.0)

        # Compute element stiffness matrix
        for q_point = 1:getnquadpoints(cellvalues)
            # Get integration weight
            dΩ = getdetJdV(cellvalues, q_point)

            for i = 1:n_basefuncs
                # Gradient of test function
                ∇Ni = shape_gradient(cellvalues, q_point, i)

                for j = 1:n_basefuncs
                    # Symmetric gradient of trial function
                    ∇Nj = shape_gradient(cellvalues, q_point, j)

                    # Compute the small strain tensor
                    εi = symmetric(∇Ni)
                    εj = symmetric(∇Nj)

                    # Apply constitutive law to get stress tensor
                    σ = constitutive_relation(εj, λ, μ)

                    # Compute stiffness contribution using tensor double contraction
                    ke[i, j] += (εi ⊡ σ) * dΩ
                end
            end
        end

        # Assemble element contributions to global system
        assemble!(assembler, celldofs(cell), ke, fe)
    end

    println("Stiffness matrix assembled successfully")
end

"""
    get_node_dofs(dh::DofHandler)

Creates a mapping from mesh nodes (cell vertices) to their DOFs. The edge and interior DOFs
of a higher-order field belong to no mesh node and are not in the mapping.

Parameters:

  - `dh`: DofHandler

Returns:

  - Dictionary mapping node IDs to their DOFs
"""
function get_node_dofs(dh::DofHandler)
    node_to_dofs = Dict{Int,Vector{Int}}()

    # 3D vector field. A cell's DOFs start vertex by vertex, three per vertex, whatever the
    # order of the field; the DOFs of edges and of the interior follow.
    dofs_per_node = 3

    # For each cell, get the mapping of nodes to DOFs
    for cell in CellIterator(dh)
        cell_nodes = cell.nodes
        cell_dofs = celldofs(cell)

        # For each node in the cell
        for (local_node_idx, global_node_idx) in enumerate(cell_nodes)
            # Calculate the range of DOFs for this node within the cell
            start_dof = (local_node_idx - 1) * dofs_per_node + 1
            end_dof = local_node_idx * dofs_per_node
            local_dofs = cell_dofs[start_dof:end_dof]

            # Add DOFs to the dictionary
            if !haskey(node_to_dofs, global_node_idx)
                node_to_dofs[global_node_idx] = local_dofs
            end
        end
    end

    return node_to_dofs
end

"""
    add_node_constraints!(ch, dh, nodes, components)

Adds zero Dirichlet conditions on `nodes` for the given displacement `components`.

A node set reaches only the vertex DOFs. In a higher-order field this would leave the edge
DOFs of a clamped face free, so these fields are constrained on the facets whose vertices all
are in `nodes`, and only the remaining nodes as nodes.

Parameters:

  - `ch`: ConstraintHandler (modified in-place)
  - `dh`: DofHandler
  - `nodes`: Set or Array of node IDs
  - `components`: Displacement components to constrain (1=x, 2=y, 3=z)

Returns:

  - nothing (modifies ch in-place)
"""
function add_node_constraints!(ch, dh, nodes, components)
    grid = dh.grid

    if ndofs_per_cell(dh) == 3 * length(getcells(grid, 1).nodes)
        # Every DOF sits on a mesh node
        for d in components
            add!(ch, Dirichlet(:u, nodes, (x, t) -> 0.0, d))
        end
        return nothing
    end

    node_set = Set{Int}(nodes)
    facets = get_boundary_facets(grid, node_set)

    remaining = copy(node_set)
    for (cell_id, face_id) in facets
        cell = getcells(grid, cell_id)
        for i in get_face_nodes(cell)[face_id]
            delete!(remaining, cell.nodes[i])
        end
    end

    facet_set = Set(FacetIndex(cell_id, face_id) for (cell_id, face_id) in facets)
    for d in components
        isempty(facet_set) || add!(ch, Dirichlet(:u, facet_set, (x, t) -> 0.0, d))
        isempty(remaining) || add!(ch, Dirichlet(:u, remaining, (x, t) -> 0.0, d))
    end
    return nothing
end

"""
    apply_fixed_boundary!(K, f, dh, nodes)

Creates a ConstraintHandler for fixed boundary conditions (all DOFs fixed).

Note: The constraints are NOT applied to K and f here. They will be applied
once in solve_system() to avoid double application.

Parameters:

  - `K`: global stiffness matrix (passed for API consistency, not modified)
  - `f`: global load vector (passed for API consistency, not modified)
  - `dh`: DofHandler
  - `nodes`: Set or Array of node IDs to be fixed

Returns:

  - ConstraintHandler with the defined constraints (ready to be applied)
"""
function apply_fixed_boundary!(K, f, dh, nodes)
    dim = 3  # 3D problem

    # Create constraint handler
    ch = ConstraintHandler(dh)

    # Define Dirichlet boundary conditions for fixed nodes
    # Fix each component individually
    add_node_constraints!(ch, dh, nodes, 1:dim)

    close!(ch)
    update!(ch, 0.0)
    # NOTE: Do NOT apply here - will be applied once in solve_system()

    println("Defined fixed boundary conditions for $(length(nodes)) nodes")
    return ch
end

"""
    apply_sliding_boundary!(K, f, dh, nodes, fixed_dofs)

Creates a ConstraintHandler for sliding boundary conditions,
allowing movement only in certain directions.

Note: The constraints are NOT applied to K and f here. They will be applied
once in solve_system() to avoid double application.

Parameters:

  - `K`: global stiffness matrix (passed for API consistency, not modified)
  - `f`: global load vector (passed for API consistency, not modified)
  - `dh`: DofHandler
  - `nodes`: Set or Array of node IDs for the sliding boundary
  - `fixed_dofs`: Array of direction indices to fix (1=x, 2=y, 3=z)

Returns:

  - ConstraintHandler with the defined constraints (ready to be applied)
"""
function apply_sliding_boundary!(K, f, dh, nodes, fixed_dofs)
    # Create constraint handler
    ch = ConstraintHandler(dh)

    # Define Dirichlet boundary conditions only for specified directions
    add_node_constraints!(ch, dh, nodes, fixed_dofs)

    close!(ch)
    update!(ch, 0.0)
    # NOTE: Do NOT apply here - will be applied once in solve_system()

    println(
        "Defined sliding boundary conditions for $(length(nodes)) nodes, fixing DOFs: $fixed_dofs",
    )
    return ch
end

"""
    apply_force!(f, dh, nodes, force_vector)

Applies a force to the specified nodes.

Parameters:

  - `f`: global load vector (modified in-place)
  - `dh`: DofHandler
  - `nodes`: Array or Set of node IDs where force is applied
  - `force_vector`: Force vector [Fx, Fy, Fz] in Newtons

Returns:

  - nothing (modifies f in-place)
"""
function apply_force!(f, dh, nodes, force_vector)
    if isempty(nodes)
        error("No nodes provided for force application.")
    end

    # Get mapping from nodes to DOFs
    node_to_dofs = get_node_dofs(dh)

    # Calculate force per node
    force_per_node = force_vector ./ length(nodes)

    # Apply force to each node
    for node_id in nodes
        if haskey(node_to_dofs, node_id)
            dofs = node_to_dofs[node_id]

            # Apply force components to respective DOFs
            for (i, component) in enumerate(force_per_node)
                if i <= length(dofs)
                    f[dofs[i]] += component
                end
            end
        end
    end

    println("Applied force $force_vector distributed over $(length(nodes)) nodes")
end

"""
    calculate_stresses(u, dh, cellvalues, λ, μ)

Calculate stress field from displacement solution.

Parameters:

  - `u`: displacement vector
  - `dh`: DofHandler
  - `cellvalues`: CellValues for interpolation and integration
  - `λ`, `μ`: material parameters

Returns:

  - Tuple with:

      + Dictionary mapping cell IDs to stress tensors at quadrature points
      + Maximum von Mises stress value in the model
      + Cell ID where the maximum stress occurs    # Initialize storage for stresses
"""
function calculate_stresses(u, dh, cellvalues, λ, μ)
    # Initialize storage for stresses
    # We'll store stresses at quadrature points for each cell
    stress_field = Dict{Int,Vector{SymmetricTensor{2,3,Float64}}}()

    # Track maximum von Mises stress and its location
    max_von_mises = 0.0
    max_vm_cell_id = 0

    # For each cell, calculate stresses at quadrature points
    for cell in CellIterator(dh)
        cell_id = cellid(cell)
        cell_dofs = celldofs(cell)

        # Get displacements for this cell
        u_cell = u[cell_dofs]

        # Initialize cell values for this cell
        reinit!(cellvalues, cell)

        # Initialize storage for stress at each quadrature point
        n_qpoints = getnquadpoints(cellvalues)
        cell_stresses = Vector{SymmetricTensor{2,3,Float64}}(undef, n_qpoints)

        # Calculate cell's average stress for von Mises calculation
        avg_stress = zero(SymmetricTensor{2,3,Float64})

        # Compute stresses at each quadrature point
        for q_point = 1:n_qpoints
            # Calculate strain from displacement gradients
            # For a vector-valued field, function_gradient returns a tensor
            grad_u = function_gradient(cellvalues, q_point, u_cell)

            # Calculate small strain tensor
            ε = symmetric(grad_u)

            # Calculate stress using constitutive relation
            σ = constitutive_relation(ε, λ, μ)

            # Store stress for this quadrature point
            cell_stresses[q_point] = σ

            # Add to average stress
            avg_stress += σ
        end

        # Compute average stress for the cell
        if n_qpoints > 0
            avg_stress = avg_stress / n_qpoints

            # Calculate von Mises stress for this cell
            # von Mises = sqrt(3/2 * (dev(σ) ⊡ dev(σ)))
            cell_von_mises = sqrt(3/2 * (dev(avg_stress) ⊡ dev(avg_stress)))

            # Update maximum if this is higher
            if cell_von_mises > max_von_mises
                max_von_mises = cell_von_mises
                max_vm_cell_id = cell_id
            end
        end

        # Store stresses for this cell
        stress_field[cell_id] = cell_stresses
    end

    println("Stress calculation complete")
    println("Maximum von Mises stress: $max_von_mises at cell $max_vm_cell_id")

    return stress_field, max_von_mises, max_vm_cell_id
end

# Largest relative difference max|K - Kᵀ| / max|K| for which K counts as symmetric. The assembly and the constraints
# leave about 1e-16, so the bound separates round-off from a matrix that is not symmetric.
const SYMMETRY_TOLERANCE = 1e-10

"""
    solve_direct(K::SparseMatrixCSC, f) -> (u, method)

Solution of K u = f with a direct solver. A stiffness matrix is symmetric, but the assembly leaves round-off between
K and Kᵀ, so `K \\ f` takes the LU factorization. The Cholesky factorization of a symmetric positive definite matrix
stores one triangular factor instead of two, so it needs less memory and time.
1. The relative difference between K and Kᵀ, max|K - Kᵀ| / max|K|.
2. When it is at most SYMMETRY_TOLERANCE: the Cholesky factorization of the upper triangle of K (`Symmetric(K)`).
3. When K is not symmetric, or when the Cholesky factorization fails because K is not positive definite: the LU
   factorization (`K \\ f`).

# Arguments
- `K::SparseMatrixCSC`: system matrix with the constraints applied
- `f`: right-hand side

# Returns
- `u`: solution
- `method`: `:cholesky` or `:lu`
"""
function solve_direct(K::SparseMatrixCSC, f)
    # 1. Relative difference between K and Kᵀ
    largest = maximum(abs, nonzeros(K); init = 0.0)
    difference = maximum(abs, nonzeros(K - copy(transpose(K))); init = 0.0)
    asymmetry = largest > 0 ? difference / largest : 0.0

    # 2. Cholesky factorization of a symmetric matrix
    if asymmetry <= SYMMETRY_TOLERANCE
        factor = cholesky(Symmetric(K); check = false)
        issuccess(factor) && return factor \ f, :cholesky
    end

    # 3. LU factorization
    return K \ f, :lu
end

"""
    solve_system(K, f, dh, cellvalues, λ, μ, constraints...)

Solves the system of linear equations with multiple constraint handlers
and calculates stresses.

Constraints are applied here (single application point) using apply!().

Parameters:

  - `K`: global stiffness matrix
  - `f`: global load vector
  - `dh`: DofHandler
  - `cellvalues`: CellValues for interpolation and integration
  - `λ`, `μ`: material parameters
  - `constraints...`: ConstraintHandlers with boundary conditions

Returns:

  - Tuple with:

      + displacement vector
      + deformation energy
      + stress field dictionary
      + maximum von Mises stress value
      + cell ID where the maximum stress occurs
"""
function solve_system(K, f, dh, cellvalues, λ, μ, constraints...)
    # Apply all constraint handlers to the system (SINGLE APPLICATION POINT)
    for ch in constraints
        apply!(K, f, ch)
    end

    println("Solving linear system...")

    # Solve: the Cholesky factorization for a symmetric positive definite matrix, the LU factorization otherwise
    (u, method) = solve_direct(K, f)
    println("Direct solver: $method")

    # Calculate deformation energy: U = 0.5 * u^T * K * u
    deformation_energy = 0.5 * dot(u, K * u)

    # Calculate stresses
    stress_field, max_von_mises, max_stress_cell =
        calculate_stresses(u, dh, cellvalues, λ, μ)

    println("Analysis complete")
    println("Deformation energy: $deformation_energy $ENERGY_UNIT_LABEL")
    println("Maximum von Mises stress: $max_von_mises at cell $max_stress_cell")

    return u, deformation_energy, stress_field, max_von_mises, max_stress_cell
end

# Add a convenience function that automatically switches between solvers
"""
    solve_system_adaptive(K, f, dh, cellvalues, λ, μ, constraints...)

Adaptive solver that automatically chooses between original and robust solver
based on problem size. If the iterative solver of a large problem does not converge, this is
an error (see `allow_unconverged` of `SolverConfig`).
"""
function solve_system_adaptive(K, f, dh, cellvalues, λ, μ, constraints...)
    n = size(K, 1)

    # Enhanced configuration with better defaults for convergence monitoring
    if n < 50000
        return solve_system(K, f, dh, cellvalues, λ, μ, constraints...)
    else
        # For large problems, use more conservative settings
        config = SolverConfig(
            method = :auto, # gmres, cg, minres, bicgstab
            preconditioner = :diagonal,  # More stable for large problems
            tolerance = 1e-7,            # Slightly relaxed tolerance
            max_iterations = min(max(n ÷ 10, 5000), 50000),  # Adaptive iteration count
            verbose = true,
            restart = 30,
            history = true,
        )
        return solve_system_robust(
            K,
            f,
            dh,
            cellvalues,
            λ,
            μ,
            constraints...;
            config = config,
        )
    end
end

"""
    create_simp_material_model(E0::Float64, nu::Float64, Emin::Float64=1e-9*E0, p::Float64=3.0;
                               rho_lin::Float64=0.0)

Creates a material model using the SIMP (Solid Isotropic Material with Penalization) approach:
E(ρ) = Emin + (E0 - Emin) g(ρ), with g(ρ) = ρ^p, and g(ρ) = rho_lin^(p-1) ρ below `rho_lin`.

Parameters:

  - `E0`: Base material Young's modulus
  - `nu`: Poisson's ratio
  - `Emin`: Minimum Young's modulus (default: 1e-9 * E0)
  - `p`: Penalization power (default: 3.0)
  - `rho_lin`: Below this density the interpolation is linear and continuous at `rho_lin`
    (default: 0, plain SIMP). Used with a body force proportional to the density, where the
    optimization has to be evaluated with the same interpolation (Bruyneel & Duysinx 2005).

Returns:

  - Function mapping density to Lamé parameters (λ, μ)
"""
function create_simp_material_model(
    E0::Float64,
    nu::Float64,
    Emin::Float64 = 1e-9 * E0,
    p::Float64 = 3.0;
    rho_lin::Float64 = 0.0,
)
    function material_for_density(density::Float64)
        # SIMP model: E(ρ) = Emin + (E0 - Emin) * g(ρ)
        g = density < rho_lin ? rho_lin^(p - 1) * density : density^p
        E = Emin + (E0 - Emin) * g

        # Calculate Lamé parameters
        λ = E * nu / ((1 + nu) * (1 - 2 * nu))
        μ = E / (2 * (1 + nu))

        return λ, μ
    end

    return material_for_density
end

"""
    assemble_stiffness_matrix_simp!(K, f, dh, cellvalues, material_model, density_data)

Assembles the global stiffness matrix using variable material properties based on element density.

Parameters:

  - `K`: global stiffness matrix (modified in-place)
  - `f`: global load vector (modified in-place)
  - `dh`: DofHandler
  - `cellvalues`: CellValues for interpolation and integration
  - `material_model`: Function mapping density to material parameters (λ, μ)
  - `density_data`: Vector with density values for each cell

Returns:

  - nothing (modifies K and f in-place)
"""
function assemble_stiffness_matrix_simp!(K, f, dh, cellvalues, material_model, density_data)
    # Element stiffness matrix and internal force vector
    n_basefuncs = getnbasefunctions(cellvalues)
    ke = zeros(n_basefuncs, n_basefuncs)
    fe = zeros(n_basefuncs)

    # Create an assembler
    assembler = start_assemble(K, f)

    # Iterate over all cells and assemble global matrices
    for cell in CellIterator(dh)
        reinit!(cellvalues, cell)
        fill!(ke, 0.0)
        fill!(fe, 0.0)

        # Get cell ID and density
        cell_id = cellid(cell)
        density = density_data[cell_id]

        # Get material parameters for this density
        λ, μ = material_model(density)

        # Compute element stiffness matrix
        for q_point = 1:getnquadpoints(cellvalues)
            # Get integration weight
            dΩ = getdetJdV(cellvalues, q_point)

            for i = 1:n_basefuncs
                # Gradient of test function
                ∇Ni = shape_gradient(cellvalues, q_point, i)

                for j = 1:n_basefuncs
                    # Symmetric gradient of trial function
                    ∇Nj = shape_gradient(cellvalues, q_point, j)

                    # Compute the small strain tensor
                    εi = symmetric(∇Ni)
                    εj = symmetric(∇Nj)

                    # Apply constitutive law to get stress tensor
                    σ = constitutive_relation(εj, λ, μ)

                    # Compute stiffness contribution using tensor double contraction
                    ke[i, j] += (εi ⊡ σ) * dΩ
                end
            end
        end

        # Assemble element contributions to global system
        assemble!(assembler, celldofs(cell), ke, fe)
    end

    println("Stiffness matrix assembled successfully with variable material properties")
end

"""
    calculate_stresses_simp(u, dh, cellvalues, material_model, density_data)

Calculate stress field from displacement solution, using variable material properties.

Parameters:

  - `u`: displacement vector
  - `dh`: DofHandler
  - `cellvalues`: CellValues for interpolation and integration
  - `material_model`: Function mapping density to material parameters (λ, μ)
  - `density_data`: Vector with density values for each cell

Returns:

  - Tuple with:

      + Dictionary mapping cell IDs to stress tensors at quadrature points
      + Maximum von Mises stress value in the model
      + Cell ID where the maximum stress occurs    # Initialize storage for stresses
"""
function calculate_stresses_simp(u, dh, cellvalues, material_model, density_data)
    # Initialize storage for stresses
    stress_field = Dict{Int,Vector{SymmetricTensor{2,3,Float64}}}()

    # Track maximum von Mises stress and its location
    max_von_mises = 0.0
    max_vm_cell_id = 0

    # For each cell, calculate stresses at quadrature points
    for cell in CellIterator(dh)
        cell_id = cellid(cell)
        cell_dofs = celldofs(cell)

        # Get displacements for this cell
        u_cell = u[cell_dofs]

        # Get density and material properties for this cell
        density = density_data[cell_id]
        λ, μ = material_model(density)

        # Initialize cell values for this cell
        reinit!(cellvalues, cell)

        # Initialize storage for stress at each quadrature point
        n_qpoints = getnquadpoints(cellvalues)
        cell_stresses = Vector{SymmetricTensor{2,3,Float64}}(undef, n_qpoints)

        # Calculate cell's average stress for von Mises calculation
        avg_stress = zero(SymmetricTensor{2,3,Float64})

        # Compute stresses at each quadrature point
        for q_point = 1:n_qpoints
            # Calculate strain from displacement gradients
            grad_u = function_gradient(cellvalues, q_point, u_cell)

            # Calculate small strain tensor
            ε = symmetric(grad_u)

            # Calculate stress using constitutive relation
            σ = constitutive_relation(ε, λ, μ)

            # Store stress for this quadrature point
            cell_stresses[q_point] = σ

            # Add to average stress
            avg_stress += σ
        end

        # Compute average stress for the cell
        if n_qpoints > 0
            avg_stress = avg_stress / n_qpoints

            # Calculate von Mises stress for this cell
            # von Mises = sqrt(3/2 * (dev(σ) ⊡ dev(σ)))
            cell_von_mises = sqrt(3/2 * (dev(avg_stress) ⊡ dev(avg_stress)))

            # Update maximum if this is higher
            if cell_von_mises > max_von_mises
                max_von_mises = cell_von_mises
                max_vm_cell_id = cell_id
            end
        end

        # Store stresses for this cell
        stress_field[cell_id] = cell_stresses
    end

    println("Stress calculation complete with variable material properties")
    println("Maximum von Mises stress: $max_von_mises at cell $max_vm_cell_id")

    return stress_field, max_von_mises, max_vm_cell_id
end

"""
    solve_system_simp(K, f, dh, cellvalues, material_model, density_data, constraints...)

Solves the system of linear equations with multiple constraint handlers
and calculates stresses, using variable material properties.

Constraints are applied here (single application point) using apply!().

Parameters:

  - `K`: global stiffness matrix
  - `f`: global load vector
  - `dh`: DofHandler
  - `cellvalues`: CellValues for interpolation and integration
  - `material_model`: Function mapping density to material parameters (λ, μ)
  - `density_data`: Vector with density values for each cell
  - `constraints...`: ConstraintHandlers with boundary conditions

Returns:

  - Tuple with:

      + displacement vector
      + deformation energy
      + stress field dictionary
      + maximum von Mises stress value
      + cell ID where the maximum stress occurs
"""
function solve_system_simp(
    K,
    f,
    dh,
    cellvalues,
    material_model,
    density_data,
    constraints...,
)
    # Apply all constraint handlers to the system (SINGLE APPLICATION POINT)
    for ch in constraints
        apply!(K, f, ch)
    end

    println("Solving linear system...")

    # Solve: the Cholesky factorization for a symmetric positive definite matrix, the LU factorization otherwise
    (u, method) = solve_direct(K, f)
    println("Direct solver: $method")

    # Calculate deformation energy: U = 0.5 * u^T * K * u
    deformation_energy = 0.5 * dot(u, K * u)

    # Calculate stresses
    stress_field, max_von_mises, max_stress_cell =
        calculate_stresses_simp(u, dh, cellvalues, material_model, density_data)

    println("Analysis complete")
    println("Deformation energy: $deformation_energy $ENERGY_UNIT_LABEL")
    println("Maximum von Mises stress: $max_von_mises at cell $max_stress_cell")

    return u, deformation_energy, stress_field, max_von_mises, max_stress_cell
end

end # module
