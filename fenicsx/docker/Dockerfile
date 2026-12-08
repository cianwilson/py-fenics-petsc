# Base image for end-user images
ARG BASEIMAGE=ghcr.io/straboeng/fenicsx:dolfinx-v0.10.0.post4-fenicsx

FROM ${BASEIMAGE}

ENV DEB_PYTHON_INSTALL_LAYOUT=deb_system
ENV HDF5_MPI="ON"
ENV HDF5_DIR="/usr/local"

WORKDIR /root/

RUN pip install --no-cache-dir jupyter==1.1.1 jupyterlab==4.5.0

WORKDIR /tmp/
# Requirements for pyvista (gl1 and render1) and jupyterlab (nodejs and curl)
RUN apt-get update && \
    apt-get install -y libgl1-mesa-dev mesa-utils libxrender1 xvfb curl vim ack zip gh && \
    apt-get clean && \
    rm -rf /var/lib/apt/lists/* /tmp/* /var/tmp/*

# Install pyvista from PyPI. pyvista depends on (py)vtk), but vtk wheels are not
# available on pypi for linux/arm64, so we use a custom build wheel.
# matplotlib improves plotting quality with better color maps and
# properly rendering colorbars.
# trame is the preferred backend for pyvista.
# vtk>=9.5.0 required as minimal version for aarch64 wheels support.
RUN pip install matplotlib==3.10.7; \
    pip install --no-cache-dir vtk==9.5.2 pyvista[jupyter]==0.46.4 ; \
    pip cache purge

ADD pyproject.toml /tmp/pyproject.toml
RUN pip install --no-cache-dir --no-binary=h5py==3.15.1 -v .
RUN pip cache purge

ENV PYVISTA_OFF_SCREEN="false"
ENV PYVISTA_JUPYTER_BACKEND="static"
ENV LIBGL_ALWAYS_SOFTWARE=1

ENV OMP_NUM_THREADS=1
ENV DEBIAN_FRONTEND=noninteractive
ENV XDG_RUNTIME_DIR='/tmp'

# Jupyter Notebook kernel specification for complex build DOLFINx
COPY complex-kernel.json /usr/local/share/jupyter/kernels/python3-complex/kernel.json

EXPOSE 8888/tcp
ENV SHELL=/bin/bash

ENTRYPOINT ["jupyter", "lab", "--ip", "0.0.0.0", "--no-browser", "--allow-root"]
