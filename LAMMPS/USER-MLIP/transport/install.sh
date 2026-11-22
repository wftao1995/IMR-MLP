#!/bin/sh
set -eu

usage()
{
  echo "Usage: $0 [--with-omp] LAMMPS_SRC" >&2
  echo "       $0 --uninstall LAMMPS_SRC" >&2
  exit 2
}

mode=install
with_omp=no
case "${1-}" in
  --with-omp) with_omp=yes; shift ;;
  --uninstall) mode=uninstall; shift ;;
esac
[ "$#" -eq 1 ] || usage

package_dir=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
target=$1
[ -f "$target/atom.h" ] && [ -f "$target/pair.h" ] || {
  echo "ERROR: '$target' is not a LAMMPS src directory" >&2
  exit 1
}
target=$(CDPATH= cd -- "$target" && pwd)
manifest="$target/.mlip_transport_manifest"

base_files="
mlip_pair_metadata.h
mtp_metadata.h
picojson.h
gpm_container.h
gpm_mtp.h
mlip_transport_model.cpp
mlip_transport_cpu.cpp
mlip_transport_radial.cpp
mlip_transport_provider.h
mlip_transport_tally.h
radial_basis_transport.h
pair_mlip_transport.h
pair_mlip_transport.cpp
pair_mlip_transport_spline.h
pair_mlip_transport_spline.cpp
compute_mlip_heat_flux.h
compute_mlip_heat_flux.cpp
compute_mlip_heat_current.h
compute_mlip_heat_current.cpp"
omp_files="pair_mlip_transport_omp.h pair_mlip_transport_omp.cpp"

# Keep the shared sources in their original relative layout. Only the three
# top-level translation units are picked up by LAMMPS's source glob.
runtime_files="mlip_model_mpi.h
opt/mlip_opt_virial.h
mlip-core/mlip.h mlip-core/mlip.cpp
mlip-core/radial_basis.h mlip-core/radial_basis_setup.cpp mlip-core/radial_cache.h
mlip-core/cpu/mtp_cpu.h mlip-core/cpu/mtp_cpu.cpp mlip-core/cpu/dense_head.h
mlip-core/gpu-direct/radial_gpu_math.h mlip-core/gpu-direct/mtp_gpu_direct.h
mlip-core/gpu-direct/gpu_backend.h mlip-core/gpu-direct/sog_gpu.h
mlip-core/gpu-direct/gpu_cache.h"
for file in $runtime_files; do
  base_files="$base_files mlip_transport_runtime/$file"
done
# Eigen is used only for host-side radial initialization, with no external
# library or GPU toolkit dependency. Include its license files as well.
vendor_files=$(cd "$package_dir/.." && find standalone/vendor/eigen3 -type f | LC_ALL=C sort)
for file in $vendor_files; do
  base_files="$base_files mlip_transport_runtime/$file"
done

source_file()
{
  case "$1" in
    mlip_pair_metadata.h) printf '%s\n' "$package_dir/../$1" ;;
    mtp_metadata.h|picojson.h|gpm_container.h|gpm_mtp.h) printf '%s\n' "$package_dir/../../../tools/$1" ;;
    mlip_transport_runtime/mlip-core/*) printf '%s\n' "$package_dir/../../../runtime/mtp/${1#mlip_transport_runtime/mlip-core/}" ;;
    mlip_transport_runtime/*) printf '%s\n' "$package_dir/../${1#mlip_transport_runtime/}" ;;
    *) printf '%s\n' "$package_dir/$1" ;;
  esac
}

hash_file()
{
  if command -v sha256sum >/dev/null 2>&1; then
    sha256sum "$1" | awk '{print $1}'
  else
    shasum -a 256 "$1" | awk '{print $1}'
  fi
}

if [ "$mode" = uninstall ]; then
  [ -f "$manifest" ] || {
    echo "ERROR: no transport manifest in '$target'" >&2
    exit 1
  }
  while read -r expected file; do
    [ -n "$file" ] || continue
    case "$file" in
      /*|.*|*/../*|*/./*|*/..|*/.|*//*|*[!a-zA-Z0-9_./+-]*)
        echo "ERROR: unsafe manifest entry '$file'" >&2; exit 1;;
      mlip_transport_runtime/*) ;;
      */*) echo "ERROR: unsafe manifest entry '$file'" >&2; exit 1;;
    esac
    # Never follow a substituted directory symlink during uninstall.
    parent=$(dirname -- "$file")
    while [ "$parent" != . ]; do
      [ ! -L "$target/$parent" ] || { echo "ERROR: symlink '$parent'" >&2; exit 1; }
      parent=$(dirname -- "$parent")
    done
    [ ! -L "$target/$file" ] || { echo "ERROR: symlink '$file'" >&2; exit 1; }
    [ -f "$target/$file" ] || {
      echo "ERROR: installed file '$file' is missing; refusing partial uninstall" >&2
      exit 1
    }
    actual=$(hash_file "$target/$file")
    [ "$actual" = "$expected" ] || {
      echo "ERROR: '$file' was modified; refusing to remove it" >&2
      exit 1
    }
  done < "$manifest"
  while read -r expected file; do
    [ -n "$file" ] && rm -f -- "$target/$file"
  done < "$manifest"
  if [ -d "$target/mlip_transport_runtime" ]; then
    find "$target/mlip_transport_runtime" -depth -type d -exec rmdir {} \; 2>/dev/null || :
  fi
  rm -f -- "$manifest"
  echo "Removed the MTP transport interface from $target"
  exit 0
fi

[ ! -e "$manifest" ] || {
  echo "ERROR: transport interface is already installed in '$target'" >&2
  exit 1
}
[ ! -e "$target/mlip_transport_runtime" ] && [ ! -L "$target/mlip_transport_runtime" ] || {
  echo "ERROR: transport runtime directory already exists; nothing was overwritten" >&2
  exit 1
}
if [ "$with_omp" = yes ] &&
   [ ! -f "$target/thr_omp.h" ] && [ ! -f "$target/OPENMP/thr_omp.h" ]; then
  echo "ERROR: --with-omp requires the LAMMPS OPENMP package sources" >&2
  exit 1
fi

files=$base_files
[ "$with_omp" = no ] || files="$files $omp_files"
for file in $files; do
  [ -f "$(source_file "$file")" ] || {
    echo "ERROR: package file '$file' is missing" >&2
    exit 1
  }
  [ ! -e "$target/$file" ] && [ ! -L "$target/$file" ] || {
    echo "ERROR: '$target/$file' already exists; nothing was overwritten" >&2
    exit 1
  }
done

: > "$manifest"
for file in $files; do
  mkdir -p -- "$(dirname -- "$target/$file")"
  cp -- "$(source_file "$file")" "$target/$file"
  printf '%s %s\n' "$(hash_file "$target/$file")" "$file" >> "$manifest"
done

echo "Installed the MTP transport interface in $target"
if [ "$with_omp" = yes ]; then
  echo "Included pair_style mlip/transport/omp (build LAMMPS with PKG_OPENMP=on)."
fi
echo "Reconfigure/rebuild LAMMPS so its source glob and style registries are regenerated."
