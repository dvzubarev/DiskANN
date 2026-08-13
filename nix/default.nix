{
  src,
  lib,
  stdenv,
  cmake,
  pkg-config,
  libaio,
  liburing,
  boost,
  mkl,
  gperftools,
  faiss-git,
  aws-cpp-s3,
  minio,
  curl,
  llvmPackages,
  llvm-env?false,
  debug?false,
}:
stdenv.mkDerivation {
  pname = "diskann";
  version = "0.1.8";
  inherit src;

  hardeningDisable = [ "all" ];

  nativeBuildInputs = [cmake pkg-config];
  buildInputs=
    [libaio liburing.dev boost mkl gperftools faiss-git aws-cpp-s3.dev] ++
    lib.optionals llvm-env [llvmPackages.openmp];
  cmakeFlags = [
    "-DOMP_PATH=${mkl}/lib"
    "-DMKL_PATH=${mkl}/lib"
    "-DMKL_INCLUDE_PATH=${mkl}/include"
    "-DUNIT_TEST=on"
  ];
  cmakeBuildType = if debug then "Debug" else "Release";

  doCheck=true;
  checkPhase=''ctest -R diskann_unit_tests --verbose --output-on-failure'';
  checkInputs=[minio curl];

  enableParallelBuilding=true;
}
