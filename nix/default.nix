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
  aws-cpp-s3,
  llvmPackages,
  llvm-env?false,
  debug?false,
}:
stdenv.mkDerivation {
  pname = "diskann";
  version = "0.1.7";
  inherit src;

  hardeningDisable = [ "all" ];

  nativeBuildInputs = [cmake];
  buildInputs=
    [libaio boost mkl gperftools faiss-git aws-cpp-s3.dev] ++
    lib.optionals llvm-env [llvmPackages.openmp];
  cmakeFlags = [
    "-DOMP_PATH=${mkl}/lib"
    "-DMKL_PATH=${mkl}/lib"
    "-DMKL_INCLUDE_PATH=${mkl}/include"
  ];
  cmakeBuildType = if debug then "Debug" else "Release";

  enableParallelBuilding=true;
}
