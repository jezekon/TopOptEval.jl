# TopOptEval

Small Julia package for strain-energy analysis of topology-optimized structures. It is a validation helper of a larger
topology optimization project and is not meant for general use.

## What it does

The package solves linear elasticity on the mesh of a finished geometry with Ferrite.jl. It gives the strain energy,
the displacements and the stresses. The mesh comes from a mesh file (Gmsh or VTU) or from a closed STL surface, which
TetGen meshes inside the package. The material is linear elastic and isotropic. Functions whose names end in `_simp`
scale the stiffness of each element by its density.

## Installation

```julia
pkg> add https://github.com/jezekon/TopOptEval.jl
```

## Requirements

- Julia 1.10 (LTS) or newer

## Usage

### Mesh of an STL surface

`tetrahedralize_stl` meshes the volume inside a closed STL surface with TetGen (TetGen.jl). The result is a Ferrite
grid of linear tetrahedra.

```julia
using TopOptEval

grid = tetrahedralize_stl("geometry.stl")                                  # switches "pYQ"
grid = tetrahedralize_stl("geometry.stl"; switches = "pq1.414a2.6e-6YQ")   # mesh with inner nodes
```

| Keyword | Default | Meaning |
|---|---|---|
| `switches` | `"pYQ"` | Switches of TetGen, as for the program `tetgen`. |
| `hole_points` | none | One point inside each closed cavity, as `Vec{3,Float64}`. Without it, TetGen fills the cavity with tetrahedra. |

The default switches mesh the closed surface (`p`), keep the triangles of the surface as they are (`Y`) and silence
TetGen (`Q`). The surface of the mesh is then the surface of the STL file. Without `Y`, TetGen joins adjacent
triangles that lie nearly in one plane and splits them again along other diagonals. The points stay, but on
iso-surfaces of SIMP results 13 to 23 % of the triangles of the surface change. The volume of the mesh is then 1e-6
to 1e-5 smaller than the volume inside the STL surface. Other switches set a quality bound (`q`) or the largest
volume of a tetrahedron (`a`).

The triangles go to TetGen in the order of the file, as the program `tetgen` reads them. The mesh is then the same,
point by point and tetrahedron by tetrahedron, as the output of the program `tetgen` of the same version with the
same switches. `read_stl_triangles` reads binary and ASCII STL files.

Points inside closed cavities come, for example, from `cavity_points` of
[vtk2stl.jl](https://github.com/jezekon/vtk2stl.jl), a matrix with one point per column:

```julia
using Ferrite: Vec

hole_points = [Vec{3}(Tuple(point)) for point in eachcol(points)]
grid = tetrahedralize_stl("geometry.stl"; hole_points = hole_points)
```

### Strain energy

```julia
using TopOptEval

grid = tetrahedralize_stl("geometry.stl")
(λ, μ) = create_material_model(1.0, 0.3)                 # Young's modulus, Poisson's ratio
(dh, cellvalues, K, f) = setup_problem(grid)              # linear elements, setup_problem(grid, 2) for quadratic
assemble_stiffness_matrix!(K, f, dh, cellvalues, λ, μ)

# Supports: all displacements fixed on the surface nodes in the plane x = 0
fixed_nodes = select_nodes_by_plane(grid, [0.0, 0.0, 0.0], [1.0, 0.0, 0.0])
ch = apply_fixed_boundary!(K, f, dh, fixed_nodes)

# Load: total force 1 in -z, uniform traction on the boundary faces in the plane x = 2
load_nodes = select_nodes_by_plane(grid, [2.0, 0.0, 0.0], [1.0, 0.0, 0.0])
load_faces = get_boundary_facets(grid, load_nodes)
apply_uniform_surface_traction!(f, dh, grid, load_faces, [0.0, 0.0, -1.0])

(u, energy, stress_field, max_von_mises, max_stress_cell) = solve_system(K, f, dh, cellvalues, λ, μ, ch)
export_results(u, dh, "displacements")
```

`apply_sliding_boundary!(K, f, dh, nodes, [1])` fixes only the listed components, here x. `solve_system` applies the
constraint handlers, so each handler goes to it once.

### Direct solver

`solve_system` solves K u = f with a direct solver, `solve_direct`. A stiffness matrix is symmetric, but the assembly
leaves round-off of about 1e-16 between K and Kᵀ, so `K \ f` takes the LU factorization. `solve_direct` takes the
Cholesky factorization of `Symmetric(K)` when max|K − Kᵀ| / max|K| is at most 1e-10 and K is positive definite.
Otherwise it takes the LU factorization. `solve_system_simp` and the direct solutions of `solve_system_robust` use
`solve_direct` too.

The Cholesky factor needs less memory and time than the two LU factors. For a cantilever with 224,000 unknowns on
linear tetrahedra, the factorization and the solution took 7.1 s instead of 22.3 s. The process needed 4.1 GB instead
of 6.1 GB. The energy differed by 1.3e-13 relative.

## Tests

```julia
pkg> test TopOptEval
```

## License

MIT, see [LICENSE](LICENSE).
