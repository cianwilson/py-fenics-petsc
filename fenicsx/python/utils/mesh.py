import dolfinx as df
import numpy as np

def split_mesh_comm(mesh):
    """
    Given a mesh, return a new mesh with identical geometry, topology and distribution 
    but defined on a split MPI communicator, defined based on whether the mesh has cells 
    on a given MPI rank or not.

    Arguments:
      * mesh      - original mesh

    Returns:
      * new_mesh  - mesh with new comm
    """
    raise NotImplementedError("split_mesh_comm broken with dolfinx v0.10.0")
    tdim = mesh.topology.dim

    # create a split comm
    new_comm = mesh.comm.Split(mesh.topology.index_map(tdim).size_local>0)

    # map from the rank on the original comm to the new split comm
    # used to map index map owners to their new ranks
    # this will include undefined negative numbers on ranks with no 
    # corresponding entry on the split comm that should cause failure 
    # if the mesh has ghosts on unexpected ranks
    rank_map = np.asarray(mesh.comm.group.Translate_ranks(None, new_comm.group), dtype=np.int32)

    # create a new topology on the new comm
    c2vconn = mesh.topology.connectivity(tdim, 0)
    cells = [c2vconn.array[c2vconn.offsets[i]:c2vconn.offsets[i+1]].tolist() for i in range(c2vconn.num_nodes)]

    # boundary_vertices = []
    # mesh.topology.create_connectivity(tdim-1, 0)
    # mesh.topology.create_connectivity(tdim-1, tdim)
    # f2vconn = mesh.topology.connectivity(tdim-1, 0)
    # for i in df.mesh.exterior_facet_indices(mesh.topology): boundary_vertices += f2vconn.links(i).tolist()
    # boundary_vertices = list(set(boundary_vertices))
    # boundary_vertices.sort()

    # new_topo = df.cpp.mesh.create_topology(new_comm, [mesh.topology.cell_type], cells, 
    #                                        [], [mesh.topology.index_map(tdim).ghosts.tolist()], boundary_vertices)

    # # create a new topology on the new comm
    # new_topo = df.cpp.mesh.Topology(new_comm, mesh.topology.cell_type)

    new_topo_im_0 = df.common.IndexMap(new_comm, 
                                    mesh.topology.index_map(0).size_local, 
                                    mesh.topology.index_map(0).ghosts, 
                                    rank_map[mesh.topology.index_map(0).owners])
    # new_topo.set_index_map(0, new_topo_im_0)

    new_topo_im_tdim = df.common.IndexMap(new_comm, 
                                    mesh.topology.index_map(tdim).size_local, 
                                    mesh.topology.index_map(tdim).ghosts, 
                                    rank_map[mesh.topology.index_map(tdim).owners])
    # new_topo.set_index_map(tdim, new_topo_im_tdim)

    # new_topo.set_connectivity(mesh.topology.connectivity(0,0), 0, 0)
    # new_topo.set_connectivity(mesh.topology.connectivity(tdim, 0), tdim, 0)

    gdim = mesh.geometry.dim
    new_geom_im = df.common.IndexMap(new_comm,
                                    mesh.geometry.index_map().size_local,
                                    mesh.geometry.index_map().ghosts,
                                    rank_map[mesh.geometry.index_map().owners])
    new_geom = type(mesh.geometry._cpp_object)(new_geom_im, mesh.geometry.dofmap, 
                                    mesh.geometry.cmap._cpp_object, 
                                    mesh.geometry.x[:,:gdim], 
                                    mesh.geometry.input_global_indices)
    
    # set up a new mesh
    new_mesh = df.mesh.Mesh(type(mesh._cpp_object)(
                     new_comm, new_topo, new_geom), mesh.ufl_domain())
    return new_mesh

def create_submesh(mesh, cell_indices, 
                   cell_tags=None, facet_tags=None, ridge_tags=None, split_comm=False):
    """
    Function to return a submesh based on the cell indices provided.

    Arguments:
      * mesh         - original (parent) mesh
      * cell_indices - cell indices of the parent mesh to include in the submesh

    Keyword Arguments:
      * cell_tags    - cell tags on parent mesh that will be mapped and returned relative to submesh (default=None)
      * facet_tags   - facet tags on parent mesh that will be mapped and returned relative to submesh (default=None)
      * ridge_tags.  - ridge tags on parent mesh that will be mapped and returned relative to submesh (default=None)
      * split_comm   - whether to create the submesh on a split comm, excluding ranks with no local cells (default=True)

    Returns:
      * submesh            - submesh of mesh given cell_indices
      * submesh_cell_tags  - cell tags relative to submesh if cell_tags provided (otherwise None)
      * submesh_facet_tags - facet tags relative to submesh if facet_tags provided (otherwise None)
      * submesh_ridge_tags - ridge tags relative to submesh if ridge_tags provided (otherwise None)
      * submesh_cell_map   - map from submesh cells to parent cells
    """
    tdim = mesh.topology.dim
    fdim = tdim-1
    rdim = tdim-2
    submesh, submesh_cell_map, submesh_vertex_map, submesh_geom_map = \
                  df.mesh.create_submesh(mesh, tdim, cell_indices)

    
    if split_comm: submesh = split_mesh_comm(submesh)

    submesh.topology.create_connectivity(fdim, tdim)

    # if cell_tags are provided then map to the submesh
    submesh_cell_tags = None
    if cell_tags is not None:
        submesh_cell_tags_indices = []
        submesh_cell_tags_values  = []
        parentcell2subcell = submesh_cell_map.sub_topology_to_topology(np.arange(mesh.topology.index_map(tdim).size_local), True)
        # loop over the cells, checking if they're included in
        # the parent cell_tags
        for parentind,subind in enumerate(parentcell2subcell):
            if subind>-1:
                submesh_cell_tags_indices.append(subind)
                submesh_cell_tags_values.append(cell_tags.values[parentind])
        submesh_cell_tags_indices = np.asarray(submesh_cell_tags_indices)
        submesh_cell_tags_values  = np.asarray(submesh_cell_tags_values)

        # create a new meshtags object
        # indices should already be sorted by construction
        submesh_cell_tags = df.mesh.meshtags(submesh, tdim, 
                                             submesh_cell_tags_indices, 
                                             submesh_cell_tags_values)
    
    def map_tags(entity_tags, edim):
        # parent ridge to vertices adjacency list
        e2vs = mesh.topology.connectivity(edim, 0)

        # submesh entity to vertices adjaceny list
        submesh.topology.create_connectivity(edim, 0)
        submesh_e2vs = submesh.topology.connectivity(edim, 0)
        # create a map from the parent vertices to the submesh entities
        # (only for the ridges that exist in the submesh)
        submesh_parentvs2sube = dict()
        for i in range(submesh_e2vs.num_nodes):
            submesh_parentvs2sube[tuple(sorted(submesh_vertex_map.sub_topology_to_topology(submesh_e2vs.links(i), False)))] = i

        # loop over the entity_tags and map from the parent entity to the submesh entity
        # via the vertices, copying over the entity_tag values
        submesh_entity_tags_indices = []
        submesh_entity_tags_values  = []
        for i,parentind in enumerate(entity_tags.indices):
            subind = submesh_parentvs2sube.get(tuple(sorted(e2vs.links(parentind))), None)
            if subind is not None:
                submesh_entity_tags_indices.append(subind)
                submesh_entity_tags_values.append(entity_tags.values[i])
        submesh_entity_tags_indices = np.asarray(submesh_entity_tags_indices)
        submesh_entity_tags_values  = np.asarray(submesh_entity_tags_values)

        perm = np.argsort(submesh_entity_tags_indices)
        submesh_entity_tags = df.mesh.meshtags(submesh, edim, 
                                              submesh_entity_tags_indices[perm], 
                                              submesh_entity_tags_values[perm])
        
        return submesh_entity_tags
    
    # if facet_tags are provided then map to the submesh
    submesh_facet_tags = None
    if facet_tags is not None:
        submesh_facet_tags = map_tags(facet_tags, fdim)
    
    # if ridge_tags are provided then map to the submesh
    submesh_ridge_tags = None
    if ridge_tags is not None:
        submesh_ridge_tags = map_tags(ridge_tags, rdim)                    
    
    return submesh, submesh_cell_tags, submesh_facet_tags, submesh_ridge_tags,  submesh_cell_map

def get_cell_collisions(x, mesh):
    """
    Given a list of points and a mesh, return the first cells that each point lies in in the mesh.

    Arguments:
      * x    - coordinates of points
      * mesh - mesh

    Returns:
      * first_cells - a list of cells corresponding to each point in x
    """
    tree = df.geometry.bb_tree(mesh, mesh.geometry.dim)
    xl = x
    if len(x.shape)==1: xl = [x]
    cinds = []
    cells = []
    for i, x0 in enumerate(xl):
        cell_candidates = df.geometry.compute_collisions_points(tree, x0)
        cell = df.geometry.compute_colliding_cells(mesh, cell_candidates, x0).array
        if len(cell) > 0:
            cinds.append(i)
            cells.append(cell[0])
    return cinds, cells

def interpolation_matrix(x, V):
    """
    Return an interpolation matrix from a set of coordinates to a functionspace on an arbitrary mesh.

    Arguments:
      * x - coordinates of points
      * V - target function space
    
    Returns:
      * P - interpolation matrix as np.ndarray (rows correspond to the coordinates x, columns correspond to the dofs of the functionspace V)
    """
    # modified from https://fenicsproject.discourse.group/t/interpolation-matrix-with-non-matching-meshes/12204

    # set up bounding box tree
    bb_tree = df.geometry.bb_tree(V.mesh, V.mesh.topology.dim)
    cell_candidates = df.geometry.compute_collisions_points(bb_tree, x)
    colliding_cells = df.geometry.compute_colliding_cells(V.mesh, cell_candidates, x)
    cinds = []
    cells = []
    x_local = []
    for i, x0 in enumerate(x):
        cell = colliding_cells.links(i)
        if len(cell) > 0:
            cinds.append(i)
            cells.append(cell[0])
            x_local.append(x0)
    cinds = np.asarray(cinds)
    cells = np.asarray(cells)
    x_local = np.asarray(x_local, dtype=np.float64)

    # get the reference coordinates
    gdim = V.mesh.geometry.dim
    x_ref = np.zeros((len(cells), gdim))
    for i in range(0, len(cells)):
        geom_dofs  = V.mesh.geometry.dofmap[cells[i]]
        x_ref[i,:] = V.mesh.geometry.cmap.pull_back(
                                  np.array([x_local[i,:]]), 
                                  V.mesh.geometry.x[geom_dofs])

    # tabulate the basis function of the well problem
    tdim = V.mesh.topology.dim
    element = V.ufl_element().basix_element
    basis_matrix = element.tabulate(0, x_ref[:,:tdim])[0,:,:,0]

    # reorder
    cell_dofs = np.zeros((len(x), len(basis_matrix[0,:])), dtype=np.int32)
    basis_matrix_full = np.zeros((len(x), len(basis_matrix[0,:])))
    for i in range(0, len(cells)):
        cell_dofs[cinds[i], :] = V.dofmap.cell_dofs(cells[i])
        basis_matrix_full[cinds[i],:] = basis_matrix[i,:]

    # assemble the interpolation matrix
    index_map = V.dofmap.index_map
    ndofs = index_map.size_local + index_map.num_ghosts
    P = np.zeros((len(x), ndofs), dtype=np.float64)
    for i in range(0, len(x)):
        for j in range(0, len(basis_matrix[0,:])):
            P[i, cell_dofs[i,j]] = basis_matrix_full[i,j]
    
    return P
