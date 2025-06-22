import dolfinx as df
import dolfinx.fem.petsc
from mpi4py import MPI
import ufl
from petsc4py import PETSc

class TSProblemNest:
    def __init__(self, **kwargs):
        self.comm = kwargs.get('comm', MPI.COMM_WORLD)
        self.setup_mesh(**kwargs)
        self.setup_functions(**kwargs)
        self.setup_bcs(**kwargs)
        self.setup_coefficients(**kwargs)
        self._a_c = df.fem.Constant(self.mesh, df.default_scalar_type(-666.0))
        self.setup_output(**kwargs)
        self.update(**kwargs)

    def __del__(self):
        if self.vtx is not None: self.vtx.close()

    def setup_mesh(self, **kwargs):
        raise NotImplementedError("setup_mesh not implemented")
    
    def setup_functions(self, **kwargs):
        self.Vs = []
        self.u_i = []
        self.u_dot = []
        self.u_a = []
        self.u_t = []
        raise NotImplementedError("setup_functions not implemented")
    
    def setup_bcs(self, **kwargs):
        self.bcs = []
        raise NotImplementedError("setup_bcs not implemented")
    
    def setup_coefficients(self, **kwargs):
        pass

    def setup_output(self, **kwargs):
        self.vtx = None
        self.vis_e = kwargs.get('vis_e', ('Lagrange', 1))
        self.output_basepath = kwargs.get('output_basepath', None)
        if self.output_basepath is not None:
            self.u_vis = [df.fem.Function(df.fem.functionspace(self.mesh, self.vis_e+(u.function_space.value_shape,))) for u in self.u_i]
            for u, v in zip(self.u_i, self.u_vis):
                v.name = u.name
                v.interpolate(u)
            filename = str(self.output_basepath) + '.bp'
            self.vtx = df.io.VTXWriter(self.comm, filename, self.u_vis)

    def update(self, **kwargs):
        pass

    @property
    def F(self):
        raise NotImplementedError("F not implemented")

    @property
    def JF(self):
        if not hasattr(self, '_JF'):
            F = self.F
            self._JF = [[self._a_c*ufl.derivative(F[i], self.u_dot[j], self.u_a[j]) + ufl.derivative(F[i], self.u_i[j], self.u_a[j]) for j in range(len(self.u_i))] 
                       for i in range(len(F))]
        return self._JF

    @property
    def JFmat(self):
        if not hasattr(self, '_JFmat'):
            self._JFmat = df.fem.petsc.create_matrix_nest(df.fem.form(self.JF))
        return self._JFmat
    
    @property
    def Fvec(self):
        if not hasattr(self, '_Fvec'):
            self._Fvec = df.fem.petsc.create_vector_nest(df.fem.form(self.F))
        return self._Fvec
    
    def formIFunction(self, ts, t, x, xdot, f):
        for x_sub, u in zip(x.getNestSubVecs(), self.u_i):
            x_sub.copy(u.x.petsc_vec)
            u.x.petsc_vec.ghostUpdate(addv=PETSc.InsertMode.INSERT, mode=PETSc.ScatterMode.FORWARD)
        for x_sub, u in zip(xdot.getNestSubVecs(), self.u_dot):
            x_sub.copy(u.x.petsc_vec)
            u.x.petsc_vec.ghostUpdate(addv=PETSc.InsertMode.INSERT, mode=PETSc.ScatterMode.FORWARD)

        for f_sub in f.getNestSubVecs():
            with f_sub.localForm() as f_sub_loc: f_sub_loc.set(0.0)
        f = df.fem.petsc.assemble_vector_nest(f, df.fem.form(self.F))
        for f_sub in f.getNestSubVecs():
            f_sub.ghostUpdate(addv=PETSc.InsertMode.ADD, mode=PETSc.ScatterMode.REVERSE)
        df.fem.petsc.set_bc_nest(f, self.bcs, alpha=0.0)

    def formIJacobian(self, ts, t, x, xdot, a, A, B):
        for x_sub, u in zip(x.getNestSubVecs(), self.u_i):
            x_sub.copy(u.x.petsc_vec)
            u.x.petsc_vec.ghostUpdate(addv=PETSc.InsertMode.INSERT, mode=PETSc.ScatterMode.FORWARD)
        for x_sub, u in zip(xdot.getNestSubVecs(), self.u_dot):
            x_sub.copy(u.x.petsc_vec)
            u.x.petsc_vec.ghostUpdate(addv=PETSc.InsertMode.INSERT, mode=PETSc.ScatterMode.FORWARD)

        self._a_c.value = a

        A.zeroEntries()
        A = df.fem.petsc.assemble_matrix_nest(A, df.fem.form(self.JF), bcs=[bc for bcs in self.bcs for bc in bcs])
        A.assemble()

        return True # same non-zero pattern

    def output(self, t : float):
        if self.vtx is not None:
            for u, v in zip(self.u_i, self.u_vis): v.interpolate(u)
            self.vtx.write(t)
        
    def tsCustomPostStep(self, ts):
        t = ts.getTime()
        x = ts.getSolution()
        for x_sub, u in zip(x.getNestSubVecs(), self.u_i):
            x_sub.copy(u.x.petsc_vec)
            u.x.petsc_vec.ghostUpdate(addv=PETSc.InsertMode.INSERT, mode=PETSc.ScatterMode.FORWARD)
        self.output(t)

    def setup_ts(self, **kwargs):
        opts = PETSc.Options()
        for k,v in kwargs.items(): opts[k] = v

        ts = PETSc.TS().create(comm=self.comm)
        ts.setIFunction(self.formIFunction, self.Fvec)
        ts.setIJacobian(self.formIJacobian, self.JFmat)
        ts.setPostStep(self.tsCustomPostStep)

        ts.setType(ts.Type.BDF)

        ts.setTime(0.0)
        ts.setTimeStep(1.e-4)
        ts.setMaxTime(1)
        ts.setExactFinalTime(PETSc.TS.ExactFinalTime.MATCHSTEP)
        ts.setMaxSNESFailures(-1)

        snes = ts.getSNES()
        snes.setTolerances(max_it=10)
        ksp = snes.getKSP()
        ksp.setType(ksp.Type.PREONLY)
        pc = ksp.getPC()
        pc.setType(pc.Type.LU)
        pc.setFactorSolverType(PETSc.Mat.SolverType.MUMPS)

        ts.setFromOptions()

        return ts

    def solve(self, petsc_options={}):

        ts = self.setup_ts(**petsc_options)

        self.output(0.0)
        x = PETSc.Vec().createNest([u.x.petsc_vec for u in self.u_i], 
                                    comm=self.comm)
        ts.solve(x)
        
        ts.destroy()