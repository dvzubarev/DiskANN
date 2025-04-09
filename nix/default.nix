{
  src,
  lib,
  stdenv,
  cmake,
  libaio,
  boost,
  mkl,
  gperftools,
  faiss-git,
  llvmPackages,
  llvm-env?false,
  debug?false,
}:
stdenv.mkDerivation {
  pname = "diskann";
  version = "0.1.3";
  inherit src;

  hardeningDisable = [ "all" ];

  nativeBuildInputs = [cmake];
  buildInputs=
    [libaio boost mkl gperftools faiss-git] ++
    lib.optionals llvm-env [llvmPackages.openmp];
  cmakeFlags = [
    "-DOMP_PATH=${mkl}/lib"
    "-DMKL_PATH=${mkl}/lib"
    "-DMKL_INCLUDE_PATH=${mkl}/include"
  ];
  cmakeBuildType = if debug then "Debug" else "Release";

  enableParallelBuilding=true;
}
