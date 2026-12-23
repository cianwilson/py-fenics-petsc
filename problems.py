import dolfinx as df
import dolfinx.fem.petsc
from mpi4py import MPI
import ufl
from petsc4py import PETSc
import time as _time

def read_checkpoint_function(filename, 
                             name : str, 
                             element, 
                             comm : MPI.Intracomm=MPI.COMM_WORLD, 
                             time : float=None):
    """
    Read the function name, written by Problem.write_checkpoint to the checkpoint file filename, along with its mesh, using adios4dolfinx.

    Arguments:
      * filename - checkpoint file (e.g. <output_basepath>[_<meshname>]_checkpoint.bp)
      * name     - name of the function
      * element  - element of the function space the function was written in (e.g. ("Lagrange", 2))
      * comm     - MPI communicator to read the mesh on (default=MPI.COMM_WORLD)
      * time     - time to read the function at (default=None, the last time written)

    Returns:
      * u        - the function (on a new mesh read from the checkpoint file)
    """
    import adios4dolfinx
    mesh = adios4dolfinx.read_mesh(filename, comm)
    u = df.fem.Function(df.fem.functionspace(mesh, element))
    u.name = name
    if time is None: time = adios4dolfinx.read_timestamps(filename, comm, name)[-1]
    adios4dolfinx.read_function(filename, u, time=time, name=name)
    return u

def parse_petsc_options(tokens):
    """
    Parse a list of command line tokens in PETSc form (-name [value]) into a dictionary of PETSc 
    options (with None for options without a value), suitable for passing as petsc_options to 
    the solve methods.  Raises a ValueError for any other tokens (including --name options).

    Negative numbers are interpreted as values rather than options.  This is useful, e.g., for 
    passing PETSc options through argparse's parse_known_args.
    """
    def is_option(token):
        if not token.startswith('-') or token.startswith('--'): return False
        try:
            float(token)  # a negative number is a value not an option
            return False
        except ValueError:
            return True
    options = {}
    i = 0
    while i < len(tokens):
        if not is_option(tokens[i]):
            raise ValueError(f"unrecognized argument: {tokens[i]}")
        name = tokens[i][1:]
        value = None
        if i+1 < len(tokens) and not is_option(tokens[i+1]) and not tokens[i+1].startswith('--'):
            value = tokens[i+1]
            i += 1
        options[name] = value
        i += 1
    return options

class Problem:
    """A base problem class"""
    def __init__(self, **kwargs):
        """Initialize the problem, setting any allowed input parameters given as kwargs (see update)."""
        self.update(**kwargs)
    
    def __del__(self):
        """
        Close any open visualization writers and diagnostics file.

        Note that closing writers is collective but problems are usually in reference cycles (e.g. 
        through solver callbacks) so may be garbage collected at different times on different 
        processes.  In parallel, call reset before discarding a problem that has written output.
        """
        if hasattr(self, '_vtxs'): self.close_vtxs(self._vtxs)
        self.close_diagnostics()

    @staticmethod
    def close_vtxs(vtxs : dict):
        """Close the visualization writers in the dictionary vtxs (skipping any that are None)."""
        for vtx in vtxs.values():
            if vtx is not None: vtx.close()
    
    @property
    def allowed_input_parameters(self):
        """
        Input parameters allowed by this class:
          - output_basepath:   base path of output files (default None, no output)
          - comm:              MPI communicator (default MPI.COMM_WORLD)
          - vis_e:             element used to interpolate the solution for visualization output
                               (default ('Lagrange', 1))
          - checkpoint_output: whether to write checkpoints of the solution (default False, requires
                               output_basepath)
        """
        return ('output_basepath', 'comm', 'vis_e', 'checkpoint_output')

    def update(self, **kwargs):
        """
        Update the problem parameters, resetting any derived attributes (see reset), setting the
        defaults and then any allowed input parameters (see allowed_input_parameters) given as kwargs.

        Derived classes should set their own defaults before calling this.
        """
        self.reset()

        self.output_basepath = None
        self.comm = MPI.COMM_WORLD
        self.vis_e = ('Lagrange', 1)
        self.checkpoint_output = False

        for k, v in kwargs.items():
            if k in self.allowed_input_parameters and hasattr(self, k):
                setattr(self, k, v)

    def reset(self):
        """
        Delete cached attributes (e.g. mesh data, function spaces, functions, forms and output 
        writers) so that they are recreated when next accessed, closing any open output files.

        Registered diagnostics are not cleared.  Derived classes caching their own attributes 
        should extend this.  This is collective (closing output writers and destroying solvers) so 
        should be called before discarding a problem that has written output in parallel (see 
        __del__).
        """
        if hasattr(self, '_vtxs'): self.close_vtxs(self._vtxs)
        self.close_diagnostics()
        for attr in [
                    '_meshdata', '_entity_maps', '_Vs', '_x',
                    '_u_i', '_u_a', '_u_t', '_bcs', '_ns', 
                    '_F', '_JF', '_Fvec', '_JFmat', 
                    '_ds', '_dS', '_dx', '_dr', '_dP',
                    '_u_vis', '_vtxs', '_checkpoint_filenames'
                    ]:
            if hasattr(self, attr): delattr(self, attr)

    @property
    def meshdata(self):
        """The mesh data (mesh and tags) of the problem (must be implemented by derived classes)."""
        if not hasattr(self, '_meshdata'):
            raise NotImplementedError("meshdata not implemented")
        return self._meshdata
    
    @property
    def entity_maps(self):
        """Entity maps between meshes used when assembling forms involving functions on multiple meshes (None if not set by meshdata)."""
        if not hasattr(self, '_entity_maps') or self._entity_maps is None:
            _ = self.meshdata
            if not hasattr(self, '_entity_maps'): self._entity_maps = None
        return self._entity_maps

    @meshdata.setter
    def meshdata(self, i):
        """Set the mesh data of the problem."""
        self._meshdata = i
    
    @property
    def mesh(self):
        """The mesh of the problem."""
        return self.meshdata.mesh
    
    @property
    def cell_tags(self):
        """The cell tags of the mesh."""
        return self.meshdata.cell_tags
    
    @property
    def facet_tags(self):
        """The facet tags of the mesh."""
        return self.meshdata.facet_tags
    
    @property
    def ridge_tags(self):
        """The ridge tags of the mesh."""
        return self.meshdata.ridge_tags
    
    @property
    def peak_tags(self):
        """The peak tags of the mesh."""
        return self.meshdata.peak_tags
    
    @property
    def Vs(self):
        """List of the function spaces of the solution fields (must be implemented by derived classes, None for non-function fields)."""
        if not hasattr(self, '_Vs'):
            raise NotImplementedError("Vs not implemented")
        return self._Vs
    
    @property
    def u_i(self):
        """List of the solution (iterate) functions, one per function space in Vs."""
        if not hasattr(self, '_u_i'): self._u_i = self.create_u_i()
        return self._u_i
    
    def create_u_i(self, prefix : str=''):
        """Create a list of zero-initialized functions, one per function space in Vs, named <prefix>u%<i>."""
        u_i = [df.fem.Function(V) if V is not None else 0.0 for V in self.Vs]
        for i, u in enumerate(u_i):
            if hasattr(u, 'x'): u.x.array[:] = 0.0
            if hasattr(u, 'name'): u.name = prefix + 'u%'+repr(i)
        return u_i
    
    @property
    def u_a(self):
        """List of the trial functions, one per function space in Vs (None for non-function fields)."""
        if not hasattr(self, '_u_a'):
            self._u_a = [ufl.TrialFunction(V) if V is not None else None for V in self.Vs]
        return self._u_a
    
    @property
    def u_t(self):
        """List of the test functions, one per function space in Vs (None for non-function fields)."""
        if not hasattr(self, '_u_t'):
            self._u_t = [ufl.TestFunction(V) if V is not None else None for V in self.Vs]
        return self._u_t
    
    @property
    def bcs(self):
        """List (per solution field) of lists of Dirichlet boundary conditions (default none)."""
        if not hasattr(self, '_bcs'):
            self._bcs = [[]]
        return self._bcs
    
    def apply_bcs(self):
        """Set the Dirichlet boundary condition values in the solution functions (u_i)."""
        for u, bcs in zip(self.u_i, self.bcs):
            for bc in bcs:
                bc.set(u.x.array)
    
    @property
    def ns(self):
        """The nullspace of the Jacobian (default None)."""
        if not hasattr(self, '_ns'):
            self._ns = None
        return self._ns

    @property
    def F(self):
        """List of the residual forms, one per solution field (must be implemented by derived classes)."""
        if not hasattr(self, '_F'):
            raise NotImplementedError("F not implemented")
        return self._F
    
    @property
    def JF(self):
        """Nested list of the Jacobian forms of the residuals (must be implemented by derived classes)."""
        if not hasattr(self, '_JF'):
            raise NotImplementedError("JF not implemented")
        return self._JF
    
    @property
    def Fvec(self):
        """The residual vector (must be implemented by derived classes)."""
        if not hasattr(self, '_Fvec'):
            raise NotImplementedError("Fvec not implemented")
        return self._Fvec
    
    @property
    def JFmat(self):
        """The Jacobian matrix (must be implemented by derived classes)."""
        if not hasattr(self, '_JFmat'):
            raise NotImplementedError("JFmat not implemented")
        return self._JFmat
    
    def formFunction(self, *args):
        """Callback assembling the residual (must be implemented by derived classes)."""
        raise NotImplementedError("formFunction not implemented")
    
    def formJacobian(self, *args):
        """Callback assembling the Jacobian (must be implemented by derived classes)."""
        raise NotImplementedError("formJacobian not implemented")
    
    def solve(self, **kwargs):
        """Solve the problem (must be implemented by derived classes)."""
        raise NotImplementedError("solve not implemented")

    @property
    def ds(self):
        """Exterior facet integration measure using the facet tags as subdomain data."""
        if not hasattr(self, '_ds'):
            self._ds = ufl.Measure('ds', domain=self.mesh, subdomain_data=self.facet_tags)
        return self._ds
    
    @property
    def dS(self):
        """Interior facet integration measure using the facet tags as subdomain data."""
        if not hasattr(self, '_dS'):
            self._dS = ufl.Measure('dS', domain=self.mesh, subdomain_data=self.facet_tags)
        return self._dS
    
    @property
    def dx(self):
        """Cell integration measure using the cell tags as subdomain data."""
        if not hasattr(self, '_dx'):
            self._dx = ufl.Measure('dx', domain=self.mesh, subdomain_data=self.cell_tags)
        return self._dx
    
    @property
    def dr(self):
        """Ridge integration measure using the ridge tags as subdomain data."""
        if not hasattr(self, '_dr'):
            self._dr = ufl.Measure('dr', domain=self.mesh, subdomain_data=self.ridge_tags)
        return self._dr
    
    @property
    def dP(self):
        """Point (peak) integration measure using the peak tags as subdomain data."""
        if not hasattr(self, '_dP'):
            self._dP = ufl.Measure('dP', domain=self.mesh, subdomain_data=self.peak_tags)
        return self._dP
    
    @property
    def u_vis(self):
        """List of the functions the solution (u_i) is interpolated into for visualization output (see create_u_vis)."""
        if not hasattr(self, '_u_vis'): self._u_vis = self.create_u_vis()
        return self._u_vis
    
    def create_u_vis(self, u_i : list=None, prefix : str=''):
        """
        Create a list of functions in the visualization element (vis_e, or DG0 on 0-dimensional meshes)
        on the same meshes and with the same value shapes as the functions in u_i (or those supplied),
        named <prefix><name of u>.
        """
        lu_i = self.u_i if u_i is None else u_i
        u_vis = []
        for i, u in enumerate(lu_i):
            if hasattr(u, 'function_space'):
                V = u.function_space
                mesh = V.mesh
                shape = V.value_shape
            else:
                mesh = self.mesh
                shape = ()
            if mesh.topology.dim == 0:
                _u_vis = df.fem.Function(df.fem.functionspace(mesh, ('DG', 0)+(shape,)))
            else:
                _u_vis = df.fem.Function(df.fem.functionspace(mesh, self.vis_e+(shape,)))
            if hasattr(u, 'name'):
                _u_vis.name = prefix + u.name
            else:
                _u_vis.name = prefix + 'u%'+repr(i)
            u_vis.append(_u_vis)
        return u_vis
    
    @property
    def vtxs(self):
        """Dictionary of the visualization output writers for each mesh of u_vis (see create_vtxs)."""
        if not hasattr(self, '_vtxs'): self._vtxs = self.create_vtxs()
        return self._vtxs
    
    def output_filenames(self, 
                         functions : list[df.fem.Function], 
                         suffix : str=''):
        """
        Return a dictionary of output filenames (without extension) for each unique mesh of the 
        given functions, based on output_basepath with the given suffix, and including the mesh 
        name if there is more than one mesh.  The dictionary is empty if output_basepath is None.
        """
        # unique meshes in order of first appearance (not a set, whose order can differ between
        # processes, causing collective file creation to mix up files in parallel)
        meshes = list(dict.fromkeys([u.function_space.mesh for u in functions]))
        meshnames = [mesh.name for mesh in meshes]
        filenames = {}
        if hasattr(self, 'output_basepath') and self.output_basepath is not None:
            filename = str(self.output_basepath) + suffix
            for m, mesh in enumerate(meshes):
                if len(meshes) > 1:
                    meshname = mesh.name
                    if meshnames.count(meshname) > 1:
                        meshname = meshname + '%' + repr(meshnames[:m].count(meshname))
                    filename = str(self.output_basepath) + '_' + meshname + suffix
                filenames[mesh] = filename
        return filenames

    def create_vtxs(self, 
                    u_vis : list[df.fem.Function]=None, 
                    suffix : str=''):
        """
        Create a dictionary of VTXWriters, one per unique mesh of the visualization functions (u_vis, or
        those supplied), writing to <output_basepath>[_<meshname>]<suffix>.bp (None if output_basepath is
        None).
        """
        lu_vis = self.u_vis if u_vis is None else u_vis
        vtxs = {mesh:None for mesh in dict.fromkeys([u.function_space.mesh for u in lu_vis])}
        for mesh, filename in self.output_filenames(lu_vis, suffix=suffix).items():
            u_vis_mesh = [u for u in lu_vis if u.function_space.mesh == mesh]
            if len(u_vis_mesh) > 0: vtxs[mesh] = df.io.VTXWriter(self.comm, filename+'.bp', u_vis_mesh)
        return vtxs

    def output(self, 
               vtxs : df.io.VTXWriter | dict[df.mesh.Mesh, df.io.VTXWriter]=None, 
               u_i : list=None, 
               u_vis : list[df.fem.Function]=None, 
               t : float=0.0):
        """
        Interpolate the solution functions (u_i, or those supplied) into the visualization functions
        (u_vis, or those supplied) and write them at time t using the visualization writers (vtxs, or
        those supplied).
        """
        lvtxs = self.vtxs if vtxs is None else vtxs
        if not isinstance(lvtxs, dict): lvtxs = {self.mesh : vtxs}

        lu_vis = self.u_vis if u_vis is None else u_vis
        lu_i = self.u_i if u_i is None else u_i

        for u, v in zip(lu_i, lu_vis):
            if hasattr(u, 'function_space'): 
                v.interpolate(u)
            else:
                v.x.array[:] = u[0]
        
        for mesh, vtx in lvtxs.items():
            if vtx is not None:
                vtx.write(t)

    def check_output_parameters(self):
        """
        Raise a ValueError if output has been requested that can't be written because 
        output_basepath is None.
        """
        if self.checkpoint_output and self.output_basepath is None:
            raise ValueError("checkpoint_output requested but output_basepath is None")

    @property
    def checkpoint_filenames(self):
        """
        Dictionary of the checkpoint filenames (<output_basepath>[_<meshname>]_checkpoint.bp) for 
        each mesh of the solution functions (u_i).  On first access the meshes are written to these 
        files (overwriting any existing files).
        """
        if not hasattr(self, '_checkpoint_filenames'):
            import adios4dolfinx
            functions = [u for u in self.u_i if hasattr(u, 'function_space')]
            self._checkpoint_filenames = {mesh: filename+'.bp' for mesh, filename in 
                                          self.output_filenames(functions, suffix='_checkpoint').items()}
            for mesh, filename in self._checkpoint_filenames.items():
                adios4dolfinx.write_mesh(filename, mesh)
        return self._checkpoint_filenames

    def write_checkpoint(self, 
                         u_i : list=None, 
                         t : float=0.0):
        """
        Write the solution functions (u_i, or those supplied) to the checkpoint files at time t 
        using adios4dolfinx (raises a ValueError if output_basepath is None).

        The functions are written in their native function spaces under their names so may be 
        read back using read_checkpoint_function.
        """
        lu_i = self.u_i if u_i is None else u_i
        if self.output_basepath is None:
            raise ValueError("cannot write checkpoint as output_basepath is None")
        import adios4dolfinx
        for u in lu_i:
            if hasattr(u, 'function_space'):
                adios4dolfinx.write_function(self.checkpoint_filenames[u.function_space.mesh], u, 
                                             time=t, name=u.name)

    # columns written to the diagnostics file before the registered diagnostics
    diagnostics_columns = ('time', 'wall_time', 'timestep', 'dt')

    @property
    def diagnostics(self):
        """
        Dictionary of registered diagnostic functions (see register_diagnostic), keyed by name.

        This is not cleared by update or reset.
        """
        if not hasattr(self, '_diagnostics'): self._diagnostics = {}
        return self._diagnostics

    def register_diagnostic(self, name : str, function):
        """
        Register a diagnostic function, which takes no arguments and returns a scalar, to be 
        evaluated during solves and written to the diagnostics file under the column name.  Diagnostics are only evaluated 
        and output if output_basepath is set.

        Functions are called on every process (so may perform collective operations, e.g. 
        assembling a form) and the value returned on rank 0 is written.  They are called after the 
        solution functions (u_i) have been updated.

        e.g. problem.register_diagnostic('u_max', lambda: problem.comm.allreduce(problem.u_i[0].x.array.max(), op=MPI.MAX))
        """
        if name in self.diagnostics_columns:
            raise ValueError(f"diagnostic name {name} is reserved for one of the columns {self.diagnostics_columns}")
        if not callable(function):
            raise TypeError(f"diagnostic {name} is not callable")
        self.diagnostics[name] = function

    def unregister_diagnostic(self, name : str):
        """Remove the diagnostic name."""
        del self.diagnostics[name]

    def evaluate_diagnostics(self):
        """Evaluate the registered diagnostics (on every process), returning a dictionary of their values."""
        values = {}
        for name, function in self.diagnostics.items():
            value = function()
            try:
                values[name] = float(value)
            except (TypeError, ValueError):
                raise TypeError(f"diagnostic {name} returned a non-scalar value: {value!r}")
        return values

    @property
    def diagnostics_active(self):
        """Whether diagnostics will be output (i.e. any are registered and output_basepath is set)."""
        return len(self.diagnostics) > 0 and self.output_basepath is not None

    @property
    def diagnostics_filename(self):
        """The diagnostics filename (<output_basepath>_diagnostics.csv) or None if output_basepath is None."""
        if self.output_basepath is None: return None
        return str(self.output_basepath) + '_diagnostics.csv'

    def open_diagnostics(self):
        """
        Open the diagnostics file (overwriting any existing file) and write its header, if 
        diagnostics are active, and start the wall clock.
        """
        self.close_diagnostics()
        self._diagnostics_wall_start = _time.perf_counter()
        if not self.diagnostics_active: return
        if self.comm.rank == 0:
            self._diagnostics_file = open(self.diagnostics_filename, 'w')
            self._diagnostics_file.write(','.join(self.diagnostics_columns + tuple(self.diagnostics.keys())) + '\n')
            self._diagnostics_file.flush()

    def write_diagnostics(self, t : float, timestep : int, dt : float=None):
        """
        Evaluate the registered diagnostics (on every process) and write a row to the diagnostics 
        file (on rank 0) at time t and the given timestep (and dt), flushing it so that it can be 
        read while the solve is running.  Does nothing if diagnostics aren't active (none are 
        registered or output_basepath is None).
        """
        if not self.diagnostics_active: return
        values = self.evaluate_diagnostics()
        if self.comm.rank == 0:
            if getattr(self, '_diagnostics_file', None) is None: self.open_diagnostics()
            wall_time = _time.perf_counter() - self._diagnostics_wall_start
            row = [repr(float(t)), repr(wall_time), str(timestep), '' if dt is None else repr(float(dt))]
            row += [repr(v) for v in values.values()]
            self._diagnostics_file.write(','.join(row) + '\n')
            self._diagnostics_file.flush()

    def close_diagnostics(self):
        """Close the diagnostics file, if open."""
        if getattr(self, '_diagnostics_file', None) is not None:
            self._diagnostics_file.close()
        self._diagnostics_file = None
    
#####################################################

class ProblemNest(Problem):
    """A base problem class assuming nested matrices and vectors"""
    @property
    def Fvec(self):
        """The nested residual vector, with a block per function space in Vs."""
        if not hasattr(self, '_Fvec'):
            self._Fvec = df.cpp.fem.petsc.create_vector_nest([(V.dofmap.index_map, V.dofmap.index_map_bs) for V in self.Vs])
        return self._Fvec
    
    @property
    def JFmat(self):
        """The nested Jacobian matrix, created from the Jacobian forms (JF)."""
        if not hasattr(self, '_JFmat'):
            self._JFmat = df.fem.petsc.create_matrix(df.fem.form(self.JF, entity_maps=self.entity_maps), kind=PETSc.Mat.Type.NEST)
        return self._JFmat
    
    @property
    def x(self):
        """The nested solution vector, wrapping the solution functions (u_i)."""
        if not hasattr(self, '_x'):
            self._x = PETSc.Vec().createNest([df.la.petsc.create_vector_wrap(u.x) for u in self.u_i], 
                                             comm=self.comm)
        return self._x
    
    def Vec2Function(self, x, u_i):
        """Copy the blocks of the nested vector x into the functions u_i (or the first entry of non-function fields)."""
        xs = x.getNestSubVecs()
        for i, x_sub in enumerate(xs):
            if hasattr(u_i[i], 'x'):
                x_sub.copy(u_i[i].x.petsc_vec)
                u_i[i].x.petsc_vec.ghostUpdate(addv=PETSc.InsertMode.INSERT, mode=PETSc.ScatterMode.FORWARD)
            else:
                u_i[i][0] = x_sub.getValue(0) # assume scalar
        
#####################################################

class SNESProblemNest(ProblemNest):
    """A problem class for solving nonlinear problems with SNES assuming nested matrices and vectors."""
    def reset(self):
        """Delete cached attributes, including the SNES solver (destroyed) and its monitor output (closed)."""
        self.reset_snes()
        if hasattr(self, '_snes_vtxs'): self.close_vtxs(self._snes_vtxs)
        super().reset()
        for attr in [
                    '_snes', '_snes_vtxs', '_snes_vtx_i', '_snes_u_vis',
                    ]:
            if hasattr(self, attr): delattr(self, attr)

    def __del__(self):
        """Close any open writers, including those of the SNES monitor."""
        super().__del__()
        if hasattr(self, '_snes_vtxs'): self.close_vtxs(self._snes_vtxs)

    @property
    def JF(self):
        """Nested list of the Jacobian forms, the derivatives of the residuals (F) with respect to the solution fields."""
        if not hasattr(self, '_JF'):
            F = self.F
            self._JF = [[ufl.derivative(F[i], self.u_i[j], self.u_a[j]) if F[i] is not None and self.u_a[j] is not None else None for j in range(len(self.u_i))] 
                         for i in range(len(F))]
        return self._JF

    def formFunction(self, snes, x, f):
        """SNES callback assembling the nested residual f at the solution x (applying the boundary conditions)."""
        self.Vec2Function(x, self.u_i)

        for f_sub in f.getNestSubVecs():
            with f_sub.localForm() as f_sub_loc: f_sub_loc.set(0.0)
        f = df.fem.petsc.assemble_vector(f, df.fem.form(self.F, entity_maps=self.entity_maps))
        for f_sub in f.getNestSubVecs():
            f_sub.ghostUpdate(addv=PETSc.InsertMode.ADD, mode=PETSc.ScatterMode.REVERSE)
        df.fem.petsc.set_bc(f, self.bcs, alpha=0.0)

    def formJacobian(self, snes, x, A, B):
        """SNES callback assembling the nested Jacobian A at the solution x (applying the boundary conditions and nullspace)."""
        self.Vec2Function(x, self.u_i)

        A.zeroEntries()
        A = df.fem.petsc.assemble_matrix(A, df.fem.form(self.JF, entity_maps=self.entity_maps), bcs=[bc for bcs in self.bcs for bc in bcs])
        A.assemble()

        if self.ns is not None:
            assert(self.ns.test(A))
            A.setNullSpace(self.ns)

        return True # same non-zero pattern
    
    @property
    def snes_u_vis(self):
        """List of the visualization functions used by the SNES monitor (iterated solutions, updates and residuals)."""
        if not hasattr(self, '_snes_u_vis'): 
            self._snes_u_vis = []
            # the order of prefixes here has to match snesMonitor
            for prefix in ['iterated_', 'update_', 'residual_']:
                self._snes_u_vis += self.create_u_vis(prefix=prefix)
        return self._snes_u_vis
    
    @property
    def snes_vtxs(self):
        """Dictionary of the visualization writers used by the SNES monitor (with suffix _snes)."""
        if not hasattr(self, '_snes_vtxs'): 
            self._snes_vtxs = self.create_vtxs(u_vis=self.snes_u_vis, suffix='_snes')
        return self._snes_vtxs
    
    @property
    def snes_vtx_i(self):
        """Index of the SNES monitor output."""
        if not hasattr(self, '_snes_vtx_i'): self._snes_vtx_i = 0
        return self._snes_vtx_i
    
    @snes_vtx_i.setter
    def snes_vtx_i(self, i):
        """Set the index of the SNES monitor output."""
        self._snes_vtx_i = i
    
    @property
    def snes(self):
        """
        The SNES solver (Newton line search with a direct MUMPS LU solve by default), configured with
        the residual and Jacobian callbacks and from the PETSc options database.
        """
        if not hasattr(self, '_snes'):
            self._snes = PETSc.SNES().create(comm=self.comm)
            self._snes.setFunction(self.formFunction, self.Fvec)
            self._snes.setJacobian(self.formJacobian, self.JFmat)

            self._snes.setType(self._snes.Type.NEWTONLS)

            ksp = self._snes.getKSP()
            ksp.setType(ksp.Type.PREONLY)
            pc = ksp.getPC()
            pc.setType(pc.Type.LU)
            pc.setFactorSolverType(PETSc.Mat.SolverType.MUMPS)

            self._snes.setFromOptions()
        return self._snes
    
    def snesMonitor(self, snes, iter, fnorm):
        """SNES monitor callback writing the iterated solution, update and residual at each iteration to the SNES visualization output."""
        print('in snesMonitor')
        # import ipdb; ipdb.set_trace()
        u_i = self.create_u_i(prefix='iterated_')
        self.Vec2Function(snes.getSolution(), u_i)
        du_i = self.create_u_i(prefix='update_')
        self.Vec2Function(snes.getSolutionUpdate(), du_i)
        r_i = self.create_u_i(prefix='residual_')
        self.Vec2Function(snes.getFunction()[0], r_i)

        self.output(self.snes_vtxs, u_i+du_i+r_i, self.snes_u_vis, iter)
        self.snes_vtx_i += 1
    
    def reset_snes(self):
        """Destroy the SNES solver so that it is recreated (e.g. with new options) when next accessed."""
        if hasattr(self, '_snes'):
            self._snes.destroy()
            delattr(self, '_snes')

    def solve(self, petsc_options={}, monitor : bool=False):
        """
        Solve the nonlinear problem using SNES.

        Arguments:
          * petsc_options - dictionary of PETSc options (without the leading -) to set before solving
          * monitor       - whether to write visualization output of each SNES iteration (default False)

        Visualization output is written before (t=0) and after (t=1) the solve and, if requested, a
        checkpoint and a row of diagnostics are written after it.
        """
        self.check_output_parameters()
        self.reset_snes()

        opts = PETSc.Options()
        for k,v in petsc_options.items(): opts[k] = v

        self.apply_bcs()

        if monitor: self.snes.setMonitor(self.snesMonitor)

        if hasattr(self, '_checkpoint_filenames'): delattr(self, '_checkpoint_filenames')

        self.open_diagnostics()
        self.output(t=0.0)
        self.snes.solve(x=self.x)
        self.output(t=1.0)
        if self.checkpoint_output: self.write_checkpoint(t=1.0)
        self.write_diagnostics(t=1.0, timestep=0)
        self.close_diagnostics()
    
#####################################################

class TSProblemNest(SNESProblemNest):
    """A problem class for solving time-dependent nonlinear problems with TS assuming nested matrices and vectors."""
    
    @property
    def allowed_input_parameters(self):
        """
        Input parameters allowed by this class (in addition to those of the base classes):
          - vis_output_period_timesteps:        number of timesteps between visualization outputs
                                                (default 1), used if vis_output_period is None
          - vis_output_period:                  time between visualization outputs (default None)
          - checkpoint_output_period_timesteps: number of timesteps between checkpoints, used if
                                                checkpoint_output_period is None (default None, only
                                                checkpoint at the end)
          - checkpoint_output_period:           time between checkpoints (default None)
          - diagnostics_period_timesteps:       number of timesteps between diagnostics outputs
                                                (default 1), used if diagnostics_period is None
          - diagnostics_period:                 time between diagnostics outputs (default None)
        """
        return super().allowed_input_parameters + ('vis_output_period_timesteps', 'vis_output_period', 
                                                   'checkpoint_output_period_timesteps', 'checkpoint_output_period',
                                                   'diagnostics_period_timesteps', 'diagnostics_period')
    
    def update(self, **kwargs):
        """Update the problem parameters, setting the defaults of the output periods (see allowed_input_parameters)."""
        self.vis_output_period_timesteps = 1
        self.vis_output_period = None
        self.last_vis_output_time = 0.0
        # if checkpoint_output is True, checkpoints are written every checkpoint_output_period (time)
        # if set, otherwise every checkpoint_output_period_timesteps if set, and always at the end
        self.checkpoint_output_period_timesteps = None
        self.checkpoint_output_period = None
        self.last_checkpoint_output_time = 0.0
        # if any diagnostics are registered, they're written every diagnostics_period (time) if set,
        # otherwise every diagnostics_period_timesteps, and always at the start and end
        self.diagnostics_period_timesteps = 1
        self.diagnostics_period = None
        self.last_diagnostics_time = 0.0
        super().update(**kwargs)

    def check_output_parameters(self):
        """
        Raise a ValueError if output has been requested that can't be written because 
        output_basepath is None (including non-default visualization output periods).
        """
        super().check_output_parameters()
        if self.output_basepath is None and \
           (self.vis_output_period is not None or self.vis_output_period_timesteps != 1):
            raise ValueError("visualization output period set but output_basepath is None")
        if self.output_basepath is None and \
           (self.diagnostics_period is not None or self.diagnostics_period_timesteps != 1):
            raise ValueError("diagnostics period set but output_basepath is None")

    def reset(self):
        """Delete cached attributes, including the TS solver (destroyed) and time derivative functions."""
        # destroy the TS (and drop its SNES) before the base class reset tries to destroy the SNES
        self.reset_ts()
        super().reset()
        for attr in [
                    '_u_dot',
                    '_a_c',
                    '_ts',
                    '_ts_step_stage_i',
                    ]:
            if hasattr(self, attr): delattr(self, attr)

    @property
    def a_c(self):
        """Constant holding the shift (a) of the implicit Jacobian, d(F)/d(u) + a*d(F)/d(u_dot), set by the TS."""
        if not hasattr(self, '_a_c'):
            self._a_c = df.fem.Constant(self.mesh, df.default_scalar_type(-666.0))
        return self._a_c
    
    @property
    def u_dot(self):
        """List of the time derivative functions, one per function space in Vs."""
        if not hasattr(self, '_u_dot'): self._u_dot = self.create_u_i(prefix='dot_')
        return self._u_dot
    
    @property
    def JF(self):
        """Nested list of the implicit Jacobian forms, a*d(F)/d(u_dot) + d(F)/d(u), with respect to the solution fields."""
        if not hasattr(self, '_JF'):
            F = self.F
            self._JF = [[self.a_c*ufl.derivative(F[i], self.u_dot[j], self.u_a[j]) + ufl.derivative(F[i], self.u_i[j], self.u_a[j]) if F[i] is not None and self.u_a[j] is not None else None for j in range(len(self.u_i))] 
                       for i in range(len(F))]
        return self._JF

    def formFunction(self, snes, x, f):
        """Not used by TS problems (see formIFunction)."""
        raise NotImplementedError("formFunction not implemented")
    
    def formJacobian(self, snes, x, A, B):
        """Not used by TS problems (see formIJacobian)."""
        raise NotImplementedError("formJacobian not implemented")

    def formIFunction(self, ts, t, x, xdot, f):
        """TS callback assembling the nested implicit residual f at the solution x and its time derivative xdot."""
        self.Vec2Function(x, self.u_i)
        self.Vec2Function(xdot, self.u_dot)

        for f_sub in f.getNestSubVecs():
            with f_sub.localForm() as f_sub_loc: f_sub_loc.set(0.0)
        f = df.fem.petsc.assemble_vector(f, df.fem.form(self.F, entity_maps=self.entity_maps))
        for f_sub in f.getNestSubVecs():
            f_sub.ghostUpdate(addv=PETSc.InsertMode.ADD, mode=PETSc.ScatterMode.REVERSE)
        df.fem.petsc.set_bc(f, self.bcs, alpha=0.0)

    def formIJacobian(self, ts, t, x, xdot, a, A, B):
        """TS callback assembling the nested implicit Jacobian A at x and xdot with shift a."""
        self.Vec2Function(x, self.u_i)
        self.Vec2Function(xdot, self.u_dot)

        self.a_c.value = a

        A.zeroEntries()
        A = df.fem.petsc.assemble_matrix(A, df.fem.form(self.JF, entity_maps=self.entity_maps), bcs=[bc for bcs in self.bcs for bc in bcs])
        A.assemble()

        if self.ns is not None:
            assert(self.ns.test(A))
            A.setNullSpace(self.ns)
        
        return True # same non-zero pattern
    
    @property
    def ts_step_stage_i(self):
        """Index of the stage within the current timestep (used for SNES monitor output)."""
        if not hasattr(self, '_ts_step_stage_i'): self._ts_step_stage_i = 0
        return self._ts_step_stage_i
    
    @ts_step_stage_i.setter
    def ts_step_stage_i(self, i):
        """Set the index of the stage within the current timestep."""
        self._ts_step_stage_i = i

    def tsPreStep(self, ts):
        """TS pre-step callback, setting up the SNES monitor output of the timestep if requested."""
        #print('in tsPreStep', flush=True)
        self.ts_step_stage_i = -1
        self.snes_vtx_i = 0
        # FIXME: the following should happen in a prestage callback but
        # petsc4py doesn't seem to expose that so here we assume a single
        # stage method and do the setup in the prestep
        # this renders ts_step_stage_i unnecessary but it's been left it for
        # a future fix
        if hasattr(self, 'snes_monitor') and self.snes_monitor:
            ti = ts.getStepNumber()
            self.ts_step_stage_i += 1
            # setup the _snes_vtxs attribute so that the file exists with the right filename
            if hasattr(self, '_snes_vtxs'): self.close_vtxs(self._snes_vtxs)
            self._snes_vtxs = self.create_vtxs(u_vis=self.snes_u_vis, 
                                               suffix='_ts_{:d}_{:d}_snes'.format(ti, self.ts_step_stage_i))

    def perform_action(self, period, last, period_dt, default=False):
        """Helper function to determine whether to perform an action based on a time or timestep period."""
        perform = default
        if period is not None:
            t = self.ts.getTime()
            perform = t-last >= period
        else:
            ti = self.ts.getStepNumber()
            perform = ti%period_dt == 0
        return perform

    def advance_last(self, period, last):
        """
        Helper function to advance the time of the last action by a whole number of periods 
        (in case the timestep spanned several, otherwise every subsequent timestep would 
        perform the action until last caught up).
        """
        t = self.ts.getTime()
        return last + period*((t - last)//period)

    def tsPostStep(self, ts):
        """
        TS post-step callback, updating the solution functions (u_i) and writing visualization output,
        checkpoints and diagnostics if due according to their periods.
        """
        vis = self.perform_action(self.vis_output_period, 
                                  self.last_vis_output_time, 
                                  self.vis_output_period_timesteps)
        checkpoint = self.checkpoint_output and \
                     (self.checkpoint_output_period is not None or self.checkpoint_output_period_timesteps is not None) and \
                     self.perform_action(self.checkpoint_output_period, 
                                         self.last_checkpoint_output_time, 
                                         self.checkpoint_output_period_timesteps)
        diagnostics = self.diagnostics_active and \
                      self.perform_action(self.diagnostics_period, 
                                          self.last_diagnostics_time, 
                                          self.diagnostics_period_timesteps)
        if not (vis or checkpoint or diagnostics): return

        x = ts.getSolution()
        # it appears to be necessary to copy the output 
        # of getSolution in order to avoid some strange 
        # TS resetting when using nested vectors
        # (found by trial and error, no explanation yet)
        self.Vec2Function(x.copy(), self.u_i)
        t = ts.getTime()
        ti = ts.getStepNumber()

        if vis:
            self.output(t=t)
            self.last_vis_output_step = ti
            if self.vis_output_period is not None:
                self.last_vis_output_time = self.advance_last(self.vis_output_period, self.last_vis_output_time)
        if checkpoint:
            self.write_checkpoint(t=t)
            self.last_checkpoint_output_step = ti
            if self.checkpoint_output_period is not None:
                self.last_checkpoint_output_time = self.advance_last(self.checkpoint_output_period, self.last_checkpoint_output_time)
        if diagnostics:
            self.write_diagnostics(t=t, timestep=ti, dt=t-ts.getPrevTime())
            self.last_diagnostics_step = ti
            if self.diagnostics_period is not None:
                self.last_diagnostics_time = self.advance_last(self.diagnostics_period, self.last_diagnostics_time)

    @property
    def ts(self):
        """
        The TS solver (BDF with a direct MUMPS LU solve by default), configured with the implicit
        residual and Jacobian callbacks, pre- and post-step callbacks and from the PETSc options database.
        """
        if not hasattr(self, '_ts'):
            self._ts = PETSc.TS().create(comm=self.comm)
            self._ts.setIFunction(self.formIFunction, self.Fvec)
            self._ts.setIJacobian(self.formIJacobian, self.JFmat)
            self._ts.setPreStep(self.tsPreStep)
            # self._ts.setPreStage(self.tsPreStage) # not available in petsc4py
            self._ts.setPostStep(self.tsPostStep)

            self._ts.setType(self._ts.Type.BDF)

            self._ts.setTime(0.0)
            self._ts.setTimeStep(1.e-4)
            self._ts.setMaxTime(1)
            self._ts.setExactFinalTime(PETSc.TS.ExactFinalTime.MATCHSTEP)
            self._ts.setMaxSNESFailures(-1)

            snes = self._ts.getSNES()
            snes.setTolerances(max_it=10)
            ksp = snes.getKSP()
            ksp.setType(ksp.Type.PREONLY)
            pc = ksp.getPC()
            pc.setType(pc.Type.LU)
            pc.setFactorSolverType(PETSc.Mat.SolverType.MUMPS)

            self._ts.setFromOptions()
        return self._ts
    
    @property
    def snes(self):
        """The SNES solver of the TS."""
        if not hasattr(self, '_snes'):
            self._snes = self.ts.getSNES()
        return self._snes

    def reset_ts(self):
        """Destroy the TS solver so that it is recreated (e.g. with new options) when next accessed."""
        if hasattr(self, '_ts'):
            if hasattr(self, '_snes'): delattr(self, '_snes')
            self._ts.destroy()
            delattr(self, '_ts')
    
    def solve(self, petsc_options={}, snes_monitor : bool=False,
              vis_output_period_timesteps : int=None, 
              vis_output_period : float=None,
              checkpoint_output : bool=None,
              checkpoint_output_period_timesteps : int=None, 
              checkpoint_output_period : float=None,
              diagnostics_period_timesteps : int=None,
              diagnostics_period : float=None):
        """
        Integrate the time-dependent problem using TS from the current solution (u_i) at t=0.

        Arguments:
          * petsc_options - dictionary of PETSc options (without the leading -) to set before solving
                            (e.g. ts_max_time and ts_dt)
          * snes_monitor  - whether to write visualization output of each SNES iteration (default False)
          * the remaining arguments override the corresponding input parameters if not None (see
            allowed_input_parameters and Problem.allowed_input_parameters)

        Visualization output and diagnostics are written at the start, periodically and at the end, and
        checkpoints (if checkpoint_output) periodically (including the start) if a checkpoint period is
        set and always at the end.  On return u_i holds the final solution.
        """
        self.reset_ts()
        self.snes_monitor = snes_monitor

        # only set these options if they've been set by the user to avoid overwriting any options that may have been set as attributes
        if vis_output_period_timesteps is not None: self.vis_output_period_timesteps = vis_output_period_timesteps
        if vis_output_period is not None: self.vis_output_period = vis_output_period
        if checkpoint_output is not None: self.checkpoint_output = checkpoint_output
        if checkpoint_output_period_timesteps is not None: self.checkpoint_output_period_timesteps = checkpoint_output_period_timesteps
        if checkpoint_output_period is not None: self.checkpoint_output_period = checkpoint_output_period
        if diagnostics_period_timesteps is not None: self.diagnostics_period_timesteps = diagnostics_period_timesteps
        if diagnostics_period is not None: self.diagnostics_period = diagnostics_period
        self.check_output_parameters()
        # start new checkpoint files for each solve
        if hasattr(self, '_checkpoint_filenames'): delattr(self, '_checkpoint_filenames')

        opts = PETSc.Options()
        for k,v in petsc_options.items(): opts[k] = v

        self.apply_bcs()
        
        if self.snes_monitor: self.snes.setMonitor(self.snesMonitor)

        self.output(t=0.0)
        self.last_vis_output_time = 0.0
        self.last_vis_output_step = 0
        self.last_checkpoint_output_time = 0.0
        self.last_checkpoint_output_step = None
        # checkpoint the initial condition if checkpointing periodically (like visualization output)
        if self.checkpoint_output and \
           (self.checkpoint_output_period is not None or self.checkpoint_output_period_timesteps is not None):
            self.write_checkpoint(t=0.0)
            self.last_checkpoint_output_step = 0
        # diagnostics of the initial condition
        self.open_diagnostics()
        self.last_diagnostics_time = 0.0
        self.write_diagnostics(t=0.0, timestep=0)
        self.last_diagnostics_step = 0
        self.ts.solve(self.x)

        # u_i is only updated when output is performed in tsPostStep so make sure it holds the final 
        # solution, and output that if it wasn't already
        x = self.ts.getSolution()
        self.Vec2Function(x.copy(), self.u_i)
        if self.ts.getStepNumber() != self.last_vis_output_step:
            self.output(t=self.ts.getTime())
            self.last_vis_output_step = self.ts.getStepNumber()
        # always checkpoint at the end (if checkpointing and not already done)
        if self.checkpoint_output and self.ts.getStepNumber() != self.last_checkpoint_output_step:
            self.write_checkpoint(t=self.ts.getTime())
            self.last_checkpoint_output_step = self.ts.getStepNumber()
        # always write diagnostics at the end (if not already done)
        if self.ts.getStepNumber() != self.last_diagnostics_step:
            self.write_diagnostics(t=self.ts.getTime(), timestep=self.ts.getStepNumber(), 
                                   dt=self.ts.getTime()-self.ts.getPrevTime())
            self.last_diagnostics_step = self.ts.getStepNumber()
        self.close_diagnostics()
