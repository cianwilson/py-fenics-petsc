import dolfinx as df
import os, sys
import gmsh
basedir = ''
if "__file__" in globals(): basedir = os.path.dirname(__file__)
sys.path.append(os.path.join(basedir, os.path.pardir, os.path.pardir, os.path.pardir, 'python'))
from petsc.problems import Problem

class ReservoirGeometry2D(Problem):
    @property
    def allowed_input_parameters(self):
        return super().allowed_input_parameters + ('ne', 'x0', 'x1', 'hres',)

    def update(self, **kwargs):
        self.ne = None
        self.x0 = None
        self.x1 = None
        self.hres = None # not used here but included for consistency with 3D
        self.nlayers = 1 # not used here but included for consistency with 3D

        super().update(**kwargs)

    @property
    def meshdata(self):
        if not hasattr(self, '_meshdata'):
            if not gmsh.is_initialized(): gmsh.initialize()

            gmsh.model.add("square")
            # make gmsh quieter
            gmsh.option.setNumber('General.Verbosity', 3)

            lx0 = min(self.x0[0], self.x1[0])
            ly0 = min(self.x0[1], self.x1[1])
            lx1 = max(self.x0[0], self.x1[0])
            ly1 = max(self.x0[1], self.x1[1])
            lc = max(lx1-lx0, ly1-ly0)/self.ne
            # define the corners of the domain
            gmsh.model.geo.addPoint(lx0, ly0, 0, lc, 1)
            gmsh.model.geo.addPoint(lx1, ly0, 0, lc, 2)
            gmsh.model.geo.addPoint(lx1, ly1, 0, lc, 3)
            gmsh.model.geo.addPoint(lx0, ly1, 0, lc, 4)
            # define the sides of the domain
            gmsh.model.geo.addLine(1, 4, 1)
            gmsh.model.geo.addLine(2, 3, 2)
            gmsh.model.geo.addLine(1, 2, 3)
            gmsh.model.geo.addLine(4, 3, 4)
            # define the domain
            gmsh.model.geo.addCurveLoop([3, 2, -4, -1], 1)
            gmsh.model.geo.addPlaneSurface([1], 1)

            gmsh.model.geo.synchronize()

            # specify some IDs (not used currently)
            gmsh.model.addPhysicalGroup(0, [1], 1)
            gmsh.model.addPhysicalGroup(0, [3], 2)
            gmsh.model.addPhysicalGroup(1, [1], 1)
            gmsh.model.addPhysicalGroup(1, [2], 2)
            gmsh.model.addPhysicalGroup(1, [3], 3)
            gmsh.model.addPhysicalGroup(1, [4], 4)
            gmsh.model.addPhysicalGroup(2, [1], 1)

            # generate the mesh on the first process
            if self.comm.rank == 0:
                gmsh.model.mesh.generate(2)
            
            # distribute and build the global mesh
            self._meshdata = df.io.gmsh.model_to_mesh(gmsh.model, self.comm, 0, gdim=2)

            self._meshdata.mesh.name = "ReservoirMesh"

            gmsh.finalize()
        return self._meshdata
            
class ReservoirGeometry3D(Problem):
    @property
    def allowed_input_parameters(self):
        return super().allowed_input_parameters + ('ne', 'x0', 'x1', 'hres', 'htop', 'hbot', 'nlayers', 'z0')

    def update(self, **kwargs):
        self.ne = None
        self.x0 = None
        self.x1 = None
        self.hres = None
        self.htop = 0
        self.hbot = 0
        self.nlayers = 1
        self.z0 = 0

        super().update(**kwargs)

    @property
    def meshdata(self):
        if not hasattr(self, '_meshdata'):
            if not gmsh.is_initialized(): gmsh.initialize()

            # make gmsh quieter
            gmsh.option.setNumber('General.Verbosity', 3)

            gmsh.clear()
            gmsh.model.add("cuboid")

            lx0 = min(self.x0[0], self.x1[0])
            ly0 = min(self.x0[1], self.x1[1])
            lx1 = max(self.x0[0], self.x1[0])
            ly1 = max(self.x0[1], self.x1[1])

            lc = max(lx1-lx0, ly1-ly0)/self.ne

            def horizontal_surface(z):
                pids = []
                pids.append((0, gmsh.model.geo.addPoint(lx0, ly0, z, lc)))
                pids.append((0, gmsh.model.geo.addPoint(lx1, ly0, z, lc)))
                pids.append((0, gmsh.model.geo.addPoint(lx1, ly1, z, lc)))
                pids.append((0, gmsh.model.geo.addPoint(lx0, ly1, z, lc)))
                lids = []
                lids.append((1, gmsh.model.geo.addLine(pids[0][1], pids[1][1])))
                lids.append((1, gmsh.model.geo.addLine(pids[1][1], pids[2][1])))
                lids.append((1, gmsh.model.geo.addLine(pids[2][1], pids[3][1])))
                lids.append((1, gmsh.model.geo.addLine(pids[3][1], pids[0][1])))
                clid = gmsh.model.geo.addCurveLoop([lid[1] for lid in lids])
                sid = (2, gmsh.model.geo.addPlaneSurface([clid]))
                return pids, lids, sid
            
            pids_base, hlids_base, hsid_base = horizontal_surface(self.z0)
            
            if self.hbot > 0: hsid_bot, vid_bot, *vsids_bot = gmsh.model.geo.extrude([hsid_base], 0, 0, self.hbot)
            hsid_res, vid_res, *vsids_res = gmsh.model.geo.extrude([hsid_bot if self.hbot > 0 else hsid_base], 0, 0, self.hres, [1]*self.nlayers)
            if self.htop > 0: hsid_top, vid_top, *vsids_top = gmsh.model.geo.extrude([hsid_res], 0, 0, self.htop)

            gmsh.model.geo.synchronize()

            for id, (i, j) in enumerate([(3,0), (1,2)]):
                _, lids_i = gmsh.model.get_adjacencies(*vsids_res[i])
                _, lids_j = gmsh.model.get_adjacencies(*vsids_res[j])
                vlid_res = list(set(lids_i) & set(lids_j))
                gmsh.model.addPhysicalGroup(1, vlid_res, id+1)

            for id, i in enumerate([3, 1, 0, 2]):
                sids = []
                if self.hbot > 0: sids += [vsids_bot[i][1]]
                sids += [vsids_res[i][1]]
                if self.htop > 0: sids += [vsids_top[i][1]]
                gmsh.model.addPhysicalGroup(2, sids, id+1)

            gmsh.model.addPhysicalGroup(2, [hsid_base[1]], 5)
            gmsh.model.addPhysicalGroup(2, [hsid_top[1] if self.htop > 0 else hsid_res[1]], 6)
            gmsh.model.addPhysicalGroup(3, [vid_res[1]], 1)
            if self.hbot > 0: gmsh.model.addPhysicalGroup(3, [vid_bot[1]], 2)
            if self.htop > 0: gmsh.model.addPhysicalGroup(3, [vid_top[1]], 3)

            # generate the mesh on the first process
            if self.comm.rank == 0:
                gmsh.model.mesh.generate(3)

            # gmsh.write(str(output_folder / "reservoir.msh"))
            
            # distribute and build the global mesh
            self._meshdata = df.io.gmsh.model_to_mesh(gmsh.model, self.comm, 0, gdim=3)

            self._meshdata.mesh.name = "ReservoirMesh"

            gmsh.finalize()
        return self._meshdata