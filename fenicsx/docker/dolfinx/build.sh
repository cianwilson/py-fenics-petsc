# Script to build (and push) docker images for fenicsx-v0.10.0.

# This uses a copy of the end-user and test-env Dockerfiles from fenicsx.  These were copied (and slightly modified) from v0.10.0.post4 of dolfinx.

# Note that this assumes that an appropriate multiplatform docker builder is available.
# i.e. it may be necessary to run:
# > docker buildx create --use
# first.

usage() {
    echo "Usage:" 1>&2
    echo "bash $0 [-h] [-t tag<string>] [-p platform<string>,platform<string>] [-d]" 1>&2
    echo "  -h: print this help message and exit" 1>&2
    echo "  -t: specify a base tag (defaults to ghcr.io/straboeng/fenicsx:dolfinx-v0.10.0.post4," 1>&2
    echo "                          which is then suffixed by <target>[-debug][-<current platform>] if no platforms are specified)" 1>&2
    echo "  -p: comma separated list of platforms (defaults to native platform and appends default tag name)" 1>&2
    echo "  -d: enable debugging (if tag name is default, suffixes name with -debug)" 1>&2
}

error() {
    usage
    exit 1
}

# realpath not available by default on macs so define it here
realpath() {
    [[ $1 = /* ]] && echo "$1" || echo "$PWD/${1#./}"
}

full_path=$(realpath $0)
script_path=$(dirname $full_path)

# parse the arguments
TAG=''
BUILD='Release'
PETSCBUILD='-O3 -march=native'
PETSCDEBUG='no'
REMOVE_SRC='TRUE'
TARGET='dolfinx'
PYTHON='python3'
PLATFORMS=''
BUILDER='buildx'

while getopts "t:p:dh" opt; do
    case $opt in
        h )
           usage
           exit 0
           ;;
        t )
           TAG=${OPTARG}
           ;;
        p )
           PLATFORMS="--platform ${OPTARG}"
           ;;
        d )
           BUILD='Debug'
           PETSCBUILD='-O0 -g -march=native'
           PETSCDEBUG='yes'
           REMOVE_SRC='FALSE'
           TARGET='intermediate'  # leaves the fenics source in place
           PYTHON='python3-dbg'
           ;;
        * )
           echo "ERROR: unknown option -${OPTARG}." 1>&2
           error
           ;;
    esac
done

PTAG=''
if [ -z "$PLATFORMS" ]; then
    PROC=`uname -m`
    if [ "$PROC" == "x86_64" ]; then
        PTAG="-amd64"
    elif [ "$PROC" == "arm64" ]; then
        PTAG="-arm64"
    fi
fi

# if no tag is specify default
if [ -z "$TAG" ]; then
    TAG="ghcr.io/straboeng/fenicsx:dolfinx-v0.10.0.post4-"
fi

DEVENVTAG="${TAG}dev-env"
FENICSTAG="${TAG}fenicsx"

if [ "$BUILD" == 'Debug' ]; then
    DEVENVTAG="${DEVENVTAG}-debug"
    FENICSTAG="${FENICSTAG}-debug"
fi

DEVENVTAG="${DEVENVTAG}${PTAG}"
FENICSTAG="${FENICSTAG}${PTAG}"

docker $BUILDER build --target dev-env --file Dockerfile.test-env \
                   --build-arg PETSC_SLEPC_OPTFLAGS="$PETSCBUILD" \
                   --build-arg PETSC_SLEPC_DEBUGGING="$PETSCDEBUG" \
                   --build-arg REMOVE_SRC="$REMOVE_SRC" \
                   --build-arg PYTHON="$PYTHON" \
                   --tag "$DEVENVTAG" $PLATFORMS --push .

mkdir -p _build
cd _build
# these get cloned and copied into the docker build
git clone -q --single-branch -b 2025.2.0.post0 https://github.com/fenics/ufl.git
git clone -q --single-branch -b v0.10.0.post0 https://github.com/fenics/basix.git
git clone -q --single-branch -b v0.10.1.post0 https://github.com/fenics/ffcx.git
git clone -q --single-branch -b v0.10.0.post4 https://github.com/fenics/dolfinx.git
# build docker image
docker $BUILDER build --target $TARGET --file ../Dockerfile.end-user \
                   --build-arg BASEIMAGE="$DEVENVTAG" \
                   --build-arg DOLFINX_CMAKE_BUILD_TYPE=$BUILD \
                   --tag "$FENICSTAG" $PLATFORMS --push .

cd ..
rm -rf _build

