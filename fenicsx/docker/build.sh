# Script to build (and push) docker images.

# Note that this assumes that an appropriate multiplatform docker builder is available.
# i.e. it may be necessary to run:
# > docker buildx create --use
# first.

usage() {
    echo "Usage:" 1>&2
    echo "bash $0 [-h] [-t tag<string>] [-p platform<string>,platform<string>]" 1>&2
    echo "  -h: print this help message and exit" 1>&2
    echo "  -t: specify a base tag (defaults to ghcr.io/straboeng/fenicsx:latest," 1>&2
    echo "                          which is then *always* suffixed by <target>[-debug][-<current platform>] if no platforms are specified)" 1>&2
    echo "  -b: base image to build on (defaults to ghcr.io/straboeng/fenicsx:dolfinx-v0.10.0.post4-fenicsx[-debug][-<current platform>])" 1>&2
    echo "  -p: comma separated list of platforms (defaults to current platform)" 1>&2
    echo "  -d: build with debugging enabled and add -debug suffix to the default tag and base names (defaults to false)" 1>&2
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
PLATFORMS=''
BASEIMAGE=''
DEBUG="0"
BUILDER=''

while getopts ":t:p:b:dh" opt; do
    case $opt in
        h )
           usage
           exit 0
           ;;
        t )
           TAG=${OPTARG}
           ;;
        b )
           BASEIMAGE=${OPTARG}
           ;;
        p )
           PLATFORMS="--platform ${OPTARG}"
           ;;
        d )
           DEBUG="1"
           ;;
        : )
           echo "ERROR: -${OPTARG} requires an argument." 1>&2
           error
           ;;
        * )
           echo "ERROR: unknown option -${OPTARG}." 1>&2
           error
           ;;
    esac
done

shift $((OPTIND - 1))

PTAG=''
if [ -z "$PLATFORMS" ]; then
    PROC=`uname -m`
    if [ "$PROC" == "x86_64" ]; then
        PTAG="amd64"
    elif [ "$PROC" == "arm64" ]; then
        PTAG="arm64"
    fi
else
    BUILDER='buildx'
fi

# if no tag is specified default to latest
if [ -z "$TAG" ]; then
    TAG="ghcr.io/straboeng/fenicsx:latest"
fi
if [ "$DEBUG" == "1" ]; then
    TAG="${TAG}-debug"
fi
if [ "$PTAG" ]; then
    TAG="${TAG}-${PTAG}"
fi

if [ -z "$BASEIMAGE" ]; then
    BASEIMAGE='ghcr.io/straboeng/fenicsx:dolfinx-v0.10.0.post4-fenicsx'
    if [ "$DEBUG" == "1" ]; then
        BASEIMAGE="${BASEIMAGE}-debug"
    fi
    if [ "$PTAG" ]; then
        BASEIMAGE="${BASEIMAGE}-${PTAG}"
    fi
fi

echo "Building:"
echo "  Dockerfile on baseimage $BASEIMAGE"
echo "  with tag $TAG"
if [ "$PLATFORMS" ]; then
  echo "  using $PLATFORMS"
fi

cd $script_path
docker $BUILDER build --file Dockerfile \
                      --build-arg BASEIMAGE="$BASEIMAGE" \
                      --tag $TAG $PLATFORMS --push .

