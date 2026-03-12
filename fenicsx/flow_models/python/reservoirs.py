import dolfinx as df
import ufl
import os, sys
import numpy as np
import scipy
from petsc4py import PETSc
basedir = ''
if "__file__" in globals(): basedir = os.path.dirname(__file__)
sys.path.append(os.path.join(basedir, os.path.pardir, os.path.pardir, os.path.pardir, 'python'))
from petsc.problems import Problem, SNESProblemNest
import utils

#####################################################################

class BaseReservoir(Problem):
    @property
    def allowed_input_parameters(self):
        return super().allowed_input_parameters + ('rho', 'k', 'mu', 'kb', 'pp', 'geom',)

    def update(self, **kwargs):
        self.k = None
        self.rho = None
        self.mu = None
        self.kbf = 1.e-6 # permeability background factor
        self.pp = 1
        self.geom = None

        super().update(**kwargs)
        
        # add the geom parameters to self
        for k in self.geom.allowed_input_parameters:
            if k in super().allowed_input_parameters: continue
            if hasattr(self.geom, k):
                if hasattr(self, k) and getattr(self, k) != getattr(self.geom, k):
                    raise Exception("geom.{} = {} but self.{} = {}".format(k, repr(getattr(self.geom, k)), k, repr(getattr(self, k)),))
                setattr(self, k, getattr(self.geom, k))
        self.meshdata = self.geom.meshdata
        
        self.rho_c = df.fem.Constant(self.mesh, df.default_scalar_type(self.rho))
        self.mu_c = df.fem.Constant(self.mesh, df.default_scalar_type(self.mu))
        self.kbf_c = df.fem.Constant(self.mesh, df.default_scalar_type(self.kbf))
        
    @property
    def p_e(self):
        return ("Lagrange", self.pp)
    
    @property
    def respi(self):
        return 0
    
    @property
    def k_f(self):
        if not hasattr(self, '_k_f'):
            self._k_f = df.fem.Function(self.Vs[self.respi])
            self.k_f.name = 'k'
            self._k_f.x.array[:] = self.k
        return self._k_f
    
    @property
    def Vs(self):
        if not hasattr(self, '_Vs'):
            self._Vs = [df.fem.functionspace(self.mesh, self.p_e)]
        return self._Vs
    
    def create_u_i(self, prefix : str=''):
        P_i = df.fem.Function(self.Vs[0])
        P_i.name = prefix +'P'
        P_i.x.array[:] = 0.0
        u_i = [P_i]
        return u_i

#####################################################################

class WellParameters(Problem):
    @property
    def allowed_input_parameters(self):
        return super().allowed_input_parameters + ('rwell', 'reps', 'alpha', 'rid', 'q', 'pwell', 'pbc',)

    def update(self, **kwargs):
        self.reset()
        
        self.rwell = None # well radius
        self.reps = 1.e-6 # radial tolerance
        self.alpha = None # angle fraction
        self.rid = None # ridge id
        self.q = None # well flux
        self.pwell = None # well pressure
        self.pbc = None # pressure bc

        super().update(**kwargs)

#####################################################################

class SteadyFlowDirichletP(SNESProblemNest, BaseReservoir):
    @property
    def allowed_input_parameters(self):
        return super().allowed_input_parameters + ('wells_params',)

    def update(self, **kwargs):
        self.wells_params = []
        super().update(**kwargs)
    
    @property
    def bcs(self):
        if not hasattr(self, '_bcs'):
            tdim = self.mesh.topology.dim
            fdim = tdim - 1
            rdim = tdim - 2
            V = self.Vs[0]

            self._bcs = [[]]
            for well_params in self.wells_params:
                well_dofs = df.fem.locate_dofs_topological(V, rdim, self.ridge_tags.find(well_params.rid))
                self._bcs[0].append(df.fem.dirichletbc(df.fem.Constant(self.mesh, df.default_scalar_type(well_params.pbc)), well_dofs, V))
        return self._bcs

    @property
    def F(self):
        if not hasattr(self, '_F'):
            P_t = self.u_t[0]
            P_i = self.u_i[0]

            FP  = ufl.inner(ufl.grad(P_t), (self.rho_c*self.k_f/self.mu_c)*ufl.grad(P_i))*self.dx(1)
            FP += ufl.inner(ufl.grad(P_t), (self.rho_c*self.kbf_c*self.k_f/self.mu_c)*ufl.grad(P_i))*self.dx(2)
            FP += ufl.inner(ufl.grad(P_t), (self.rho_c*self.kbf_c*self.k_f/self.mu_c)*ufl.grad(P_i))*self.dx(3)
            self._F = [FP]
        return self._F

#####################################################################

class SteadyFlowFluxPS(SNESProblemNest, BaseReservoir):
    @property
    def allowed_input_parameters(self):
        return super().allowed_input_parameters + ('wells_params',)
    
    def update(self, **kwargs):
        self.reset()
        self.wells_params = []
        super().update(**kwargs)
    
    def reset(self):
        super().reset()
        for attr in ['_pointsources']:
            if hasattr(self, attr): delattr(self, attr)
    
    @property
    def ns(self):
        if not hasattr(self, '_ns'):
            null_vec = df.cpp.fem.petsc.create_vector_nest([(V.dofmap.index_map, V.dofmap.index_map_bs) for V in self.Vs])
            null_vecs = null_vec.getNestSubVecs()
            null_vecs[0].set(1.0)
            null_vec.normalize()
            self._ns = PETSc.NullSpace().create(vectors=[null_vec], comm=self.comm)
        return self._ns
    
    @property
    def pointsources(self):
        if not hasattr(self, '_pointsources'):
            tdim = self.mesh.topology.dim
            rdim = tdim - 2
            V = self.Vs[0]

            scale = 1.0
            # this scale should probably be different for the dofs at the top
            # and bottom of the reservoir as they represent half the length of 
            # the "internal" dofs in 3D but as we don't intend to use this 
            # method I'm not fixing it right now
            if self.mesh.geometry.dim == 3: scale = self.hres/float(self.nlayers+1)

            self._pointsources = [[]]
            for well_params in self.wells_params:
                well_dofs = df.fem.locate_dofs_topological(V, rdim, self.ridge_tags.find(well_params.rid))
                self._pointsources[0].append((well_dofs, well_params.alpha*well_params.q*scale/self.hres*np.ones_like(well_dofs)))

        return self._pointsources
    
    def formFunction(self, snes, x, f):
        super().formFunction(snes, x, f)
        for f_sub, pt_sub in zip(f.getNestSubVecs(), self.pointsources):
            for (dofs, vals) in pt_sub:
                f_sub.setValues(dofs, -vals, PETSc.InsertMode.ADD)
            f_sub.assemble()

    @property
    def F(self):
        if not hasattr(self, '_F'):
            P_t = self.u_t[0]
            P_i = self.u_i[0]

            FP  = ufl.inner(ufl.grad(P_t), (self.rho_c*self.k_f/self.mu_c)*ufl.grad(P_i))*self.dx(1)
            FP += ufl.inner(ufl.grad(P_t), (self.rho_c*self.kbf_c*self.k_f/self.mu_c)*ufl.grad(P_i))*self.dx(2)
            FP += ufl.inner(ufl.grad(P_t), (self.rho_c*self.kbf_c*self.k_f/self.mu_c)*ufl.grad(P_i))*self.dx(3)
            self._F = [FP]
        return self._F

#####################################################################

class SteadyFlowFluxDR(SNESProblemNest, BaseReservoir):
    @property
    def allowed_input_parameters(self):
        return super().allowed_input_parameters + ('wells_params',)
    
    def update(self, **kwargs):
        self.wells_params = []
        super().update(**kwargs)
    
    @property
    def ns(self):
        if not hasattr(self, '_ns'):
            null_vec = df.cpp.fem.petsc.create_vector_nest([(V.dofmap.index_map, V.dofmap.index_map_bs) for V in self.Vs])
            null_vecs = null_vec.getNestSubVecs()
            null_vecs[0].set(1.0)
            null_vec.normalize()
            self._ns = PETSc.NullSpace().create(vectors=[null_vec], comm=self.comm)
        return self._ns
    
    @property
    def F(self):
        if not hasattr(self, '_F'):
            P_t = self.u_t[0]
            P_i = self.u_i[0]

            FP  = ufl.inner(ufl.grad(P_t), (self.rho_c*self.k_f/self.mu_c)*ufl.grad(P_i))*self.dx(1)
            FP += ufl.inner(ufl.grad(P_t), (self.rho_c*self.kbf_c*self.k_f/self.mu_c)*ufl.grad(P_i))*self.dx(2)
            FP += ufl.inner(ufl.grad(P_t), (self.rho_c*self.kbf_c*self.k_f/self.mu_c)*ufl.grad(P_i))*self.dx(3)
            for well_params in self.wells_params:
                FP -= P_t*well_params.alpha*well_params.q/self.hres*self.dr(well_params.rid)
            self._F = [FP]
        return self._F

#####################################################################

class Well(Problem):
    @property
    def allowed_input_parameters(self):
        return super().allowed_input_parameters + ('well_flow_problem',)

    def update(self, **kwargs):
        self.well_flow_problem = None
        super().update(**kwargs)
    
    def reset(self):
        super().reset()
        for attr in ['_p_e',]:
            if hasattr(self, attr): delattr(self, attr)
    
    @property
    def meshdata(self):
        if not hasattr(self, '_meshdata'):
            rdim = self.well_flow_problem.ridge_tags.dim
            tdim = self.well_flow_problem.mesh.topology.dim

            well_mesh, well_cell_map, _, _ = df.mesh.create_submesh(self.well_flow_problem.mesh, rdim, self.well_flow_problem.ridge_tags.find(self.well_flow_problem.well_params.rid))

            well_mesh.name = "WellMesh"

            self._meshdata = df.io.gmsh.MeshData(well_mesh, cell_tags=None, facet_tags=None, ridge_tags=None, peak_tags=None, physical_groups=None)

            self._entity_maps = [well_cell_map]
        return self._meshdata
    
    @property
    def p_e(self):
        if not hasattr(self, '_p_e'):
            if self.mesh.topology.dim == 0:
                self._p_e = ('DG', 0)
            else:
                self._p_e = ("Lagrange", max(1, self.well_flow_problem.res_problem.pp))
        return self._p_e
    
    @property
    def Vs(self):
        if not hasattr(self, '_Vs'):
            self._Vs = [df.fem.functionspace(self.mesh, self.p_e)]
        return self._Vs
    
    def create_u_i(self, prefix : str=''):
        P_i = df.fem.Function(self.Vs[0])
        P_i.name = prefix + 'wellP'
        P_i.x.array[:] = 0.0
        u_i = [P_i]
        return u_i

#####################################################################
    
class WellPProjection(Problem):
    """
    A strange class that somewhat abuses the Problem class to represent the parts of a reservoir to well projection problem, only some of which we use.
    """
    @property
    def allowed_input_parameters(self):
        return super().allowed_input_parameters + ('well_flow_problem',)
    
    def update(self, **kwargs):
        self.reset()

        self.well_flow_problem = None  # well model

        super().update(**kwargs)
    
    def reset(self):
        super().reset()
        for attr in ['_p0_f']:
            if hasattr(self, attr): delattr(self, attr)
    
    @property
    def meshdata(self):
        return self.well_flow_problem.meshdata
    
    @property
    def entity_maps(self):
        return self.well_flow_problem.entity_maps

    @property
    def rprob_well_dofs(self):
        return self.well_flow_problem.rprob_well_dofs
    
    @property
    def p_e(self):
        return self.well_flow_problem.p_e
    
    @property
    def Vs(self):
        if not hasattr(self, '_Vs'):
            self._Vs = [df.fem.functionspace(self.mesh, self.p_e)]
            self._Vs.append(self.well_flow_problem.res_problem.Vs[self.well_flow_problem.res_problem.respi])
        return self._Vs
    
    def create_u_i(self, prefix : str = ''):
        u_i = [df.fem.Function(V) for V in self.Vs]
        u_i[0].name = prefix + 'projP'
        u_i[1].name = prefix + 'resP'
        for u in u_i: u.x.array[:] = 0.0
        return u_i
    
    @property
    def well_dofs(self):
        return self.well_flow_problem.well_dofs
    
    @property
    def nonwell_dofs(self):
        return self.well_flow_problem.nonwell_dofs
    
    @property
    def p0_f(self):
        if not hasattr(self, '_p0_f'):
            self._p0_f = df.fem.Function(self.well_flow_problem.well_model.Vs[0])
            self._p0_f.name = 'p0'
            self._p0_f.x.array[:] = 0.0
        return self._p0_f
    
    @property
    def p0(self):
        return self.p0_f.x.array
    
    @p0.setter
    def p0(self, vals):
        self.p0_f.x.array[:] = vals

    @property
    def resp(self):
        return self.well_flow_problem.res_problem.u_i[self.well_flow_problem.res_problem.respi].x.array[self.rprob_well_dofs]
    
    @property
    def F(self):
        """The underlying finite element form - used but not what is assembled into the residual vector."""
        # the basis of the problem but not used in a traditional form way
        if not hasattr(self, '_F'):
            P_t = self.u_t[0]
            P_i = self.u_i[0]
            resp_t = self.u_t[1]
            resp_i = self.u_i[1]
            Fresp = P_t*(P_i - resp_i)*self.dx
            self._F = [Fresp]
        return self._F
    
    @property
    def JF(self):
        """The Jacobian matrix form - used but not exactly what is assembled into the matrix components."""
        if not hasattr(self, '_JF'):
            F = self.F
            self._JF = [[ufl.derivative(F[i], self.u_i[j], self.u_a[j]) for j in range(len(self.u_i))] 
                         for i in range(len(F))]
        return self._JF
    
    @property
    def JFmat(self):
        if not hasattr(self, '_JFmat'):
            F = self.F
            self._JFmat = [[df.fem.assemble_matrix(df.fem.form(self.JF[i][j], entity_maps = self.entity_maps)).to_dense() 
                            for j in range(len(self.u_i))] 
                            for i in range(len(F))]
        return self._JFmat
    
    @property
    def JFmat_p0(self):
        return self.JFmat[0][0]
    
    @property
    def JFmat_p0resp(self):
        # column reordering of this matrix should be handled by the entity_maps passed to the JF form during assembly
        return self.JFmat[0][1][:,self.rprob_well_dofs]
    
    @property
    def Fvec(self):
        return self.JFmat_p0@self.u_i[0].x.array  + self.JFmat_p0resp@self.resp

    def solve_p0(self, **kwargs):
        self.u_i[0].x.array[:] -= scipy.linalg.solve(self.JFmat_p0, self.Fvec)
        self.p0 = self.u_i[0].x.array[self.well_dofs]
        return self.p0

#####################################################################
    
class PeacemanPS(Problem):
    """
    A strange class that somewhat abuses the Problem class to represent a well model where the boundary condition on the finite element problem is the unknown rather than the finite element function itself.
    """
    @property
    def allowed_input_parameters(self):
        return super().allowed_input_parameters + ('well_params', 'res_problem',)
    
    def update(self, **kwargs):
        self.reset()

        self.well_params = None  # well parameters
        self.res_problem = None  # reservoir problem

        super().update(**kwargs)

        self.well_model = Well(well_flow_problem=self)
        if self.well_params.pwell is not None: self.pwell = self.well_params.pwell
        if self.well_params.q is not None: self.q0 = self.well_params.q

        self.rhokonmu = self.res_problem.rho*self.res_problem.k/self.res_problem.mu
        self.rhokonmu_c = df.fem.Constant(self.mesh, df.default_scalar_type(self.rhokonmu))
    
    def reset(self):
        super().reset()
        for attr in ['_rprob_well_dofs', '_well_dofs', '_nonwell_dofs', '_pmwellm_interp_mat', '_pmwdofs_interp_mat', '_pmrprob_interp_mat', '_p0', '_JFmat', '_pwell_f', '_q0_f', '_lnronrw_f']:
            if hasattr(self, attr): delattr(self, attr)
    
    @property
    def rprob_well_cells(self):
        if not hasattr(self, '_rprob_well_cells'):
            rdim = self.res_problem.ridge_tags.dim
            tdim = self.res_problem.mesh.topology.dim

            self.res_problem.mesh.topology.create_connectivity(rdim, 0)
            r2vconn = self.res_problem.mesh.topology.connectivity(rdim, 0)

            well_ridges = self.res_problem.ridge_tags.find(self.well_params.rid) # well ridges
            well_vertices = []
            for ridge in well_ridges:
                # this should be dimension agnostic but is pointless in 2D
                well_vertices += r2vconn.links(ridge).tolist()
            well_vertices = list(set(well_vertices))

            self.res_problem.mesh.topology.create_connectivity(0, tdim)
            v2cconn = self.res_problem.mesh.topology.connectivity(0, tdim)

            reservoir_cells = self.res_problem.cell_tags.find(1) # reservoir cells
            well_cells = []
            for vertex in well_vertices:
                cells = v2cconn.links(vertex).tolist()
                for cell in cells:
                    if cell in reservoir_cells:
                        well_cells.append(cell)
            well_cells = list(set(well_cells))
            well_cells.sort()
            self._rprob_well_cells = np.asarray(well_cells, dtype=np.int32)
        return self._rprob_well_cells

    @property
    def meshdata(self):
        if not hasattr(self, '_meshdata'):
            well_mesh, well_cell_tags, well_facet_tags, well_ridge_tags, well_cell_map = \
            utils.mesh.create_submesh(self.res_problem.mesh, self.rprob_well_cells, 
                                        cell_tags=self.res_problem.cell_tags, facet_tags=self.res_problem.facet_tags, 
                                        ridge_tags=self.res_problem.ridge_tags, split_comm=False)
            
            well_mesh.name = "WellFlowMesh"
            
            # will need this later so initialize it now
            well_mesh.topology.create_connectivity(well_ridge_tags.dim, well_mesh.topology.dim)

            self._meshdata = df.io.gmsh.MeshData(well_mesh, cell_tags=well_cell_tags, facet_tags=well_facet_tags, ridge_tags=well_ridge_tags, peak_tags=None, physical_groups=None)
            self._entity_maps = [well_cell_map]
        return self._meshdata

    @property
    def rprob_well_dofs(self):
        if not hasattr(self, '_rprob_well_dofs'):
            respi = self.res_problem.respi
            if self.res_problem.p_e[0] in ('Lagrange', 'CG'):
                self._rprob_well_dofs = df.fem.locate_dofs_topological(self.res_problem.Vs[respi], self.res_problem.ridge_tags.dim, self.res_problem.ridge_tags.find(self.well_params.rid))
            else:
                self._rprob_well_dofs = df.fem.locate_dofs_topological(self.res_problem.Vs[respi], self.res_problem.cell_tags.dim, self.rprob_well_cells)
        return self._rprob_well_dofs
    
    @property
    def lnronrw_f(self):
        if not hasattr(self, '_lnronrw_f'):

            x_well_dofs = self.well_model.Vs[0].tabulate_dof_coordinates()
            well_x_dofs = self.pmwellm_interp_mat@x_well_dofs

            x_dofs = self.Vs[0].tabulate_dof_coordinates()

            r_dist_dofs = ((x_dofs[:,0] - well_x_dofs[:,0])**2 + (x_dofs[:,1] - well_x_dofs[:,1])**2)**0.5
        
            # x_dofs = self.Vs[0].tabulate_dof_coordinates()
            # well_x_dofs = self.pmwdofs_interp_mat@x_dofs
            # r_dist_dofs = ((x_dofs[:,0] - well_x_dofs[:,0])**2 + (x_dofs[:,1] - well_x_dofs[:,1])**2)**0.5

            self._lnronrw_f = df.fem.Function(self.Vs[0])
            # FIXME: assuming Lagrange
            self._lnronrw_f.x.array[:] = np.log(np.clip(r_dist_dofs, self.well_params.reps, None))
        return self._lnronrw_f

    @property
    def lnronrw(self):
        # NOTE: ordering may differ to p0
        return self.lnronrw_f.x.array

    @property
    def pwell_f(self):
        if not hasattr(self, '_pwell_f'):
            self._pwell_f = df.fem.Function(self.well_model.Vs[0])
            self._pwell_f.name = 'pwell'
            self._pwell_f.x.array[:] = 0.0
        return self._pwell_f
    
    @property
    def pwell(self):
        return self.pwell_f.x.array
    
    @pwell.setter
    def pwell(self, vals):
        self.pwell_f.x.array[:] = vals
    
    @property
    def q0_f(self):
        if not hasattr(self, '_q0_f'):
            self._q0_f = df.fem.Function(self.well_model.Vs[0])
            self._q0_f.name = 'q0'
            self._q0_f.x.array[:] = 0.0
        return self._q0_f
    
    @property
    def q0(self):
        return self.q0_f.x.array
    
    @q0.setter
    def q0(self, vals):
        self.q0_f.x.array[:] = vals
    
    @property
    def p0(self):
        if self.res_problem.p_e[0] in ('Lagrange', 'CG'):
            return self.res_problem.u_i[self.res_problem.respi].x.array[self.rprob_well_dofs]
        else:
            projp = WellPProjection(well_flow_problem=self)
            return projp.solve_p0()
    
    @property
    def p_e(self):
        return ("Lagrange", max(1, self.res_problem.pp))
    
    @property
    def Vs(self):
        if not hasattr(self, '_Vs'):
            self._Vs = [df.fem.functionspace(self.mesh, self.p_e)]
        return self._Vs
    
    def create_u_i(self, prefix : str = ''):
        u_i = [df.fem.Function(V) for V in self.Vs]
        u_i[0].name = prefix + 'wellP'
        for u in u_i: u.x.array[:] = 0.0
        return u_i
    
    @property
    def well_dofs(self):
        if not hasattr(self, '_well_dofs'):
            self._well_dofs = df.fem.locate_dofs_topological(self.Vs[0], self.ridge_tags.dim, self.ridge_tags.find(self.well_params.rid))
        return self._well_dofs
    
    @property
    def nonwell_dofs(self):
        if not hasattr(self, '_nonwell_dofs'):
            index_map = self.Vs[0].dofmap.index_map
            all_dofs = np.arange(index_map.size_local + index_map.num_ghosts, dtype=np.int32)
            self._nonwell_dofs = np.setdiff1d(all_dofs, self.well_dofs)
        return self._nonwell_dofs
    
    @property
    def F(self):
        """The underlying finite element form - used but not what is assembled into the residual vector."""
        # the basis of the problem but not used in a traditional form way
        if not hasattr(self, '_F'):
            P_t = self.u_t[0]
            P_i = self.u_i[0]

            # define a horizontal gradient operator
            gdim = self.mesh.geometry.dim
            gradh = lambda P: ufl.as_vector([P.dx(i) if i < 2 else 0 for i in range(gdim)])

            FP = ufl.inner(ufl.grad(P_t), self.rhokonmu_c*gradh(P_i))*self.dx
            self._F = [FP]
        return self._F
    
    @property
    def JF(self):
        """The Jacobian matrix form - used but not exactly what is assembled into the matrix components."""
        if not hasattr(self, '_JF'):
            F = self.F
            self._JF = [[ufl.derivative(F[i], self.u_i[j], self.u_a[j]) for j in range(len(self.u_i))] 
                         for i in range(len(F))]
        return self._JF
    
    @property
    def JFmat(self):
        if not hasattr(self, '_JFmat'):
            # FIXME: caching this means we assume a fixed Jacobian in the nonlinear iteration 
            # (basically assuming it's a linear problem)
            F = self.F
            self._JFmat = [[df.fem.assemble_matrix(df.fem.form(self.JF[i][j])).to_dense() 
                            for j in range(len(self.u_i))] 
                           for i in range(len(F))]
        return self._JFmat
    
    @property
    def JFmat_p0(self):
        # return self.pmwellm_interp_mat[self.well_dofs,:].transpose()@\
        #        (self.JFmat[0][0][np.ix_(self.well_dofs, self.well_dofs)]@\
        #         self.pmrprob_interp_mat[np.ix_(self.well_dofs, self.rprob_well_dofs)])
        return (self.JFmat[0][0][np.ix_(self.well_dofs, self.well_dofs)]@\
                self.pmrprob_interp_mat[np.ix_(self.well_dofs, self.rprob_well_dofs)])
    
    @property
    def JFp0q0_mat(self):
        scale = 1.0
        # this scale should probably be different for the dofs at the top
        # and bottom of the reservoir as they represent half the length of 
        # the "internal" dofs in 3D but as we don't intend to use this 
        # method I'm not fixing it right now
        if self.mesh.geometry.dim == 3: scale = self.res_problem.hres/float(self.res_problem.nlayers+1)
        JFp0q0_mat = -np.diagflat(np.ones(len(self.well_dofs))*self.well_params.alpha*scale/self.res_problem.hres)@\
                      self.pmwellm_interp_mat[self.well_dofs,:]
        return JFp0q0_mat
    
    @property
    def JFmat_q0(self):
        JFmat_q0 = - ((self.JFmat[0][0][np.ix_(self.well_dofs, self.nonwell_dofs)]@np.diagflat(self.lnronrw[self.nonwell_dofs]) \
                 - self.JFmat[0][0][np.ix_(self.well_dofs, self.nonwell_dofs)]@np.diagflat(np.ones(len(self.nonwell_dofs))*np.log(self.well_params.rwell)))@\
                    self.pmwellm_interp_mat[self.nonwell_dofs,:]) \
                /self.res_problem.hres/self.rhokonmu/2/np.pi \
                + self.JFp0q0_mat
        return JFmat_q0
        # return self.pmwellm_interp_mat[self.well_dofs,:].transpose()@JFmat_q0
    
    @property
    def JFmat_pwell(self):
        return self.JFmat[0][0][np.ix_(self.well_dofs, self.nonwell_dofs)]@\
                    self.pmwellm_interp_mat[self.nonwell_dofs, :]
    
    @property
    def Fvec(self):
        return self.JFmat_q0@self.q0 + self.JFmat_p0@self.p0 + self.JFmat_pwell@self.pwell

    @property
    def rprob_Fq0_vec(self):
        rprobpm_P = self.pmrprob_interp_mat[np.ix_(self.well_dofs, self.rprob_well_dofs)].transpose()
        return rprobpm_P@(self.JFp0q0_mat@self.q0)
    
    @property
    def rprob_JFp0q0_mat(self):
        rprobpm_P = self.pmrprob_interp_mat[np.ix_(self.well_dofs, self.rprob_well_dofs)].transpose()
        return rprobpm_P@self.JFp0q0_mat
    
    def solve_q0(self, **kwargs):
        self.q0 -= scipy.linalg.solve(self.JFmat_q0, self.Fvec)
        return self.q0
    
    def solve_pwell(self, **kwargs):
        self.pwell -= scipy.linalg.solve(self.JFmat_pwell, self.Fvec)
        return self.pwell
    
    @property
    def re(self):
        """Effective radius of well"""
        # scale = 1.0
        # # this scale should probably be different for the dofs at the top
        # # and bottom of the reservoir as they represent half the length of 
        # # the "internal" dofs in 3D but as we don't intend to use this 
        # # method I'm not fixing it right now
        # if self.mesh.geometry.dim == 3: scale = self.res_problem.hres/float(self.res_problem.nlayers+1)
        re = np.exp(scipy.linalg.solve(self.JFmat_pwell, 
                                       (self.JFmat[0][0][np.ix_(self.well_dofs, self.nonwell_dofs)]@self.lnronrw[self.nonwell_dofs]) - \
                                       self.JFp0q0_mat@np.ones(len(self.well_dofs))*self.rhokonmu*2*np.pi*self.res_problem.hres))
        return re
    
    @property
    def pmwellm_interp_mat(self):
        """Peaceman domain (rows) to well mesh dofs (cols)"""
        if not hasattr(self, '_pmwellm_interp_mat'):
            # modified from https://fenicsproject.discourse.group/t/interpolation-matrix-with-non-matching-meshes/12204

            # get z coordinates of dofs of this problem
            z_dofs = self.Vs[0].tabulate_dof_coordinates()[:,2]

            if self.mesh.topology.dim < 3:
                self._pmwellm_interp_mat = np.ones((len(z_dofs), 1), dtype=np.float64)
            else:
                # make coordinates array for collision detection
                x_dofs = np.stack((np.zeros_like(z_dofs), np.zeros_like(z_dofs), z_dofs), axis=1)

                # save a copy of the well mesh geometry coordinates
                x_well = self.well_model.mesh.geometry.x.copy()
                # adjust coordinates so that well is centered at (0,0) in x-y plane
                for d in range(min(2, self.well_model.mesh.geometry.dim)):
                    self.well_model.mesh.geometry.x[:,d] = 0.0

                self._pmwellm_interp_mat = utils.mesh.interpolation_matrix(x_dofs, self.well_model.Vs[0])

                # restore the well mesh geometry coordinates
                self.well_model.mesh.geometry.x[:] = x_well
        return self._pmwellm_interp_mat

    @property
    def pmrprob_interp_mat(self):
        """Peaceman domain (rows) to reservoir problem domain (cols)"""
        if not hasattr(self, '_pmrprob_interp_mat'):
            # modified from https://fenicsproject.discourse.group/t/interpolation-matrix-with-non-matching-meshes/12204

            # get x coordinates of dofs of this problem
            x_dofs = self.Vs[0].tabulate_dof_coordinates()

            self._pmrprob_interp_mat = utils.mesh.interpolation_matrix(x_dofs, self.res_problem.Vs[self.res_problem.respi])
            
        return self._pmrprob_interp_mat

#####################################################################

class PeacemanDR(PeacemanPS):
    """
    A strange class that somewhat abuses the Problem class to represent a well model where the boundary condition on the finite element problem is the unknown rather than the finite element function itself.
    """

    @property
    def Vs(self):
        if not hasattr(self, '_Vs'):
            self._Vs = [df.fem.functionspace(self.mesh, self.p_e),
                        df.fem.functionspace(self.mesh, self.p_e)]
        return self._Vs
    
    def create_u_i(self, prefix : str = ''):
        u_i = [df.fem.Function(V) for V in self.Vs]
        u_i[0].name = prefix + 'wellP'
        # q_i is only used in form F because mixed mesh ridge integrals don't work (yet?)
        u_i[1].name = prefix + 'wellq'
        for u in u_i: u.x.array[:] = 0.0
        return u_i
    
    @property
    def F(self):
        """The underlying finite element form - used but not what is assembled into the residual vector."""
        # the basis of the problem but not used in a traditional form way
        if not hasattr(self, '_F'):
            P_t = self.u_t[0]
            P_i = self.u_i[0]
            q_t = self.u_t[1]
            q_i = self.u_i[1]

            # define a horizontal gradient operator
            gdim = self.mesh.geometry.dim
            gradh = lambda P: ufl.as_vector([P.dx(i) if i < 2 else 0 for i in range(gdim)])

            FP = ufl.inner(ufl.grad(P_t), self.rhokonmu_c*gradh(P_i))*self.dx
            FP -= P_t*self.well_params.alpha*q_i/self.res_problem.hres*self.dr(self.well_params.rid)
            self._F = [FP]
        return self._F
    
    @property
    def JFp0q0_mat(self):
        return self.JFmat[0][1][np.ix_(self.well_dofs, self.well_dofs)]@\
                      self.pmwellm_interp_mat[self.well_dofs,:]

#####################################################################

class SteadyFlowWellP(SNESProblemNest, BaseReservoir):
    @property
    def allowed_input_parameters(self):
        return super().allowed_input_parameters + ('wells_params', 'wellproblemtype')
    
    def update(self, **kwargs):
        self.wellproblemtype = PeacemanDR
        super().update(**kwargs)
        if 'wells_params' in kwargs:
            self.well_flow_problems = [self.wellproblemtype(well_params=well_params, res_problem=self) for well_params in kwargs['wells_params']]
    
    def reset(self):
        super().reset()
        for attr in ['_nresf']:
            if hasattr(self, attr): delattr(self, attr)
    
    @property
    def Vs(self):
        if not hasattr(self, '_Vs'):
            self._Vs = [df.fem.functionspace(self.mesh, ("Lagrange", self.pp))]+\
                       [well_flow_problem.well_model.Vs[0] for well_flow_problem in self.well_flow_problems]
        return self._Vs
    
    def create_u_i(self, prefix : str = ''):
        P_i = df.fem.Function(self.Vs[0])
        P_i.name = prefix + 'P'
        P_i.x.array[:] = 0.0
        u_i = [P_i]
        for w, well_flow_problem in enumerate(self.well_flow_problems):
            q_i = df.fem.Function(well_flow_problem.well_model.Vs[0])
            q_i.name = prefix + 'q'
            if len(self.well_flow_problems) > 1: q_i.name += '%'+repr(w)
            q_i.x.array[:] = 0.0
            u_i.append(q_i)
        return u_i
    
    @property
    def nresf(self):
        if not hasattr(self, '_nresf'):
            self._nresf = len(self.u_i) - len(self.well_flow_problems)
        return self._nresf
    
    @property
    def F(self):
        if not hasattr(self, '_F'):
            P_t = self.u_t[0]
            P_i = self.u_i[0]

            FP  = ufl.inner(ufl.grad(P_t), (self.rho_c*self.k_f/self.mu_c)*ufl.grad(P_i))*self.dx(1)
            FP += ufl.inner(ufl.grad(P_t), (self.rho_c*self.kbf_c*self.k_f/self.mu_c)*ufl.grad(P_i))*self.dx(2)
            FP += ufl.inner(ufl.grad(P_t), (self.rho_c*self.kbf_c*self.k_f/self.mu_c)*ufl.grad(P_i))*self.dx(3)

            # # we don't include the source terms here because mixed mesh ridge integrals
            # # aren't supported (yet?)
            # # instead we will assemble the corresponding blocks of Fvec and JFmat using
            # # the assembly in self.well_flow_problems
            # for well_flow_problem in self.well_flow_problems:
            #     q_i = well_flow_problem.q0_f
            #     FP -= P_t*well_flow_problem.well_params.alpha*q_i/self.hres*self.dr(self.well_params.rid)
            
            self._F = [FP] + [None for well_flow_problem in self.well_flow_problems]
        return self._F
    
    @property
    def JF(self):
        if not hasattr(self, '_JF'):
            if not hasattr(self, '_JF'):
                F = self.F
                # check that we're on the same mesh to avoid mixed mesh ridge integrals
                self._JF = [[ufl.derivative(F[i], self.u_i[j], self.u_a[j]) if F[i] is not None and self.Vs[j].mesh==self.mesh is not None else None for j in range(len(self.u_i))] 
                            for i in range(len(F))]
        return self._JF

    @property
    def JFmat(self):
        if not hasattr(self, '_JFmat'):
            mats = [[df.fem.petsc.create_matrix(df.fem.form(self.JF[i][j])) if self.JF[i][j] is not None else None for j in range(len(self.u_i))] for i in range(len(self.F))]
            pndof = self.Vs[self.respi].dofmap.index_map.size_local+self.Vs[self.respi].dofmap.index_map.num_ghosts
            for w, well_flow_problem in enumerate(self.well_flow_problems):
                qndof = well_flow_problem.well_model.Vs[0].dofmap.index_map.size_local+well_flow_problem.well_model.Vs[0].dofmap.index_map.num_ghosts
                # print('pndof, qndof = ', pndof, qndof, flush=True)
                mats[self.respi][w+self.nresf] = PETSc.Mat().createAIJ(size=(pndof,qndof), nnz=np.count_nonzero(well_flow_problem.JFp0q0_mat), comm=self.comm)
                mats[w+self.nresf][self.respi] = PETSc.Mat().createAIJ(size=(qndof,pndof), nnz=np.count_nonzero(well_flow_problem.JFmat_p0), comm=self.comm)
                mats[w+self.nresf][w+self.nresf] = PETSc.Mat().createAIJ(size=(qndof,qndof), nnz=np.count_nonzero(well_flow_problem.JFmat_q0), comm=self.comm)
            self._JFmat = PETSc.Mat().createNest(mats, comm=self.comm)
        return self._JFmat
    
    def formFunction(self, snes, x, f):
        print("in formFunction", flush=True)
        self.Vec2Function(x, self.u_i)
        for w, well_flow_problem in enumerate(self.well_flow_problems):
            well_flow_problem.q0 = self.u_i[w+self.nresf].x.array
        
        for i, x_sub in enumerate(x.getNestSubVecs()):
            print('x[{}].norm = {}'.format(i, x_sub.norm()), flush=True)
        
        for i, f_sub in enumerate(f.getNestSubVecs()):
            with f_sub.localForm() as f_sub_loc: f_sub_loc.set(0.0)
            if i < self.nresf:
                f_sub = df.fem.petsc.assemble_vector(f_sub, df.fem.form(self.F[0]))
            else:
                well_flow_problem = self.well_flow_problems[i-self.nresf]
                f_sub.setArray(well_flow_problem.Fvec)
            f_sub.ghostUpdate(addv=PETSc.InsertMode.ADD, mode=PETSc.ScatterMode.REVERSE)
            f_sub.assemble()
        df.fem.petsc.set_bc(f, self.bcs, alpha=0.0)

        f_sub = f.getNestSubVecs()[self.respi]
        for well_flow_problem in self.well_flow_problems:
            f_sub.setValues(well_flow_problem.rprob_well_dofs, well_flow_problem.rprob_Fq0_vec, PETSc.InsertMode.ADD)
        f_sub.assemble()

        for i, f_sub in enumerate(f.getNestSubVecs()):
            print('f[{}].norm = {}'.format(i, f_sub.norm()), flush=True)

    def formJacobian(self, snes, x, A, B):
        print("in formJacobian", flush=True)
        self.Vec2Function(x, self.u_i)
        for w, well_flow_problem in enumerate(self.well_flow_problems):
            well_flow_problem.q0 = self.u_i[w+self.nresf].x.array

        def print_A_norms():
            for i in range(self.nresf):
                for j in range(self.nresf):
                    print('A[{}, {}].norm = {}'.format(i, j, A.getNestSubMatrix(i, j).norm()), flush=True)
            for w in range(len(self.well_flow_problems)):
                print('A[{}, {}].norm = {}'.format(self.respi, w+self.nresf, A.getNestSubMatrix(self.respi, w+self.nresf).norm()), flush=True)
                print('A[{}, {}].norm = {}'.format(w+self.nresf, self.respi, A.getNestSubMatrix(w+self.nresf, self.respi).norm()), flush=True)
                print('A[{}, {}].norm = {}'.format(w+self.nresf, w+self.nresf, A.getNestSubMatrix(w+self.nresf, w+self.nresf).norm()), flush=True)

        A.zeroEntries()
        for i in range(self.nresf):
            for j in range(self.nresf):
                if self.JF[i][i] is not None:
                    Aii = A.getNestSubMatrix(i, i)
                    Aii = df.fem.petsc.assemble_matrix(Aii, df.fem.form(self.JF[i][i]), bcs=self.bcs[i])
        
        def add_mat_values(sub_mat, np_mat, rmap=None, cmap=None):
            rinds, cinds = np.nonzero(np_mat)
            rinds = rinds.astype(np.int32)
            cinds = cinds.astype(np.int32)
            _rinds = rinds
            if rmap is not None: _rinds = rmap[rinds]
            _cinds = cinds
            if cmap is not None: _cinds = cmap[cinds]
            # print(rinds, cinds, _rinds, _cinds, np_mat[rinds, cinds], flush=True)
            for r, c, _r, _c in zip(rinds, cinds, _rinds, _cinds):
                sub_mat.setValue(_r, _c, np_mat[r, c], addv=PETSc.InsertMode.ADD)    
            # sub_mat.setValues(_rinds, _cinds, np_mat[rinds, cinds], addv=PETSc.InsertMode.ADD)

        # no additions to pressure matrix because Fp = F[0] is 
        # assumed here not to depend nonlinearly on q 
        # (which could not be represented in the form 
        # because q is only defined on the well mesh)
        for w, well_flow_problem in enumerate(self.well_flow_problems):
            add_mat_values(A.getNestSubMatrix(self.respi,w+self.nresf), 
                           well_flow_problem.rprob_JFp0q0_mat, 
                           rmap=well_flow_problem.rprob_well_dofs)
            add_mat_values(A.getNestSubMatrix(w+self.nresf,self.respi), 
                           well_flow_problem.JFmat_p0, 
                           cmap=well_flow_problem.rprob_well_dofs)
            add_mat_values(A.getNestSubMatrix(w+self.nresf,w+self.nresf), 
                           well_flow_problem.JFmat_q0)
        A.assemble()

        print_A_norms()
        return True # same non-zero pattern
    
    def solve(self, petsc_options, monitor=False):
        for w, well_flow_problem in enumerate(self.well_flow_problems):
            well_flow_problem.solve_q0()
            self.u_i[self.nresf+w].x.array[:] = well_flow_problem.q0
        
        super().solve(petsc_options, monitor=monitor)
