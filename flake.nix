{
  description = "DiskAnn";

  inputs = {
    faiss.url = "github:dvzubarev/faiss";
    nixpkgs.url = "nixpkgs/78a847885e0163e17b1a620882d91bd2dfb05d54";
  };

  outputs = { self, nixpkgs, faiss }:
    let pkgs-config = {
          allowUnfree = true;
          permittedInsecurePackages = [
            "minio-2025-10-15T17-29-55Z"
          ];
        };
        pkgs = import nixpkgs {
          system = "x86_64-linux";
          overlays = [ self.overlays.default faiss.overlays.default ];
          config = pkgs-config;
        };
    in {
      overlays.default = final: prev: {
        aws-cpp-s3 = prev.aws-sdk-cpp.override{apis=["s3" "transfer"];};
        diskann = final.callPackage ./nix {src=self;};
        diskann_debug = final.callPackage ./nix {src=self; debug=true;};
        diskann_clang = final.callPackage ./nix {
          src=self;
          stdenv = pkgs.llvmPackages.stdenv;
          faiss-git=pkgs.faiss-clang-git;
          llvmPackages=pkgs.llvmPackages;
        };
      };

      packages.x86_64-linux = {
        inherit (pkgs)
          faiss-git
          diskann;
        default = pkgs.diskann;
      };
      passthru = {
        inherit pkgs-config;
      };

      devShells.x86_64-linux = {
        #dev env with clang compiler
        default = pkgs.mkShell.override {  } {

          inputsFrom = [ (pkgs.callPackage ./nix {src=self; llvm-env=true;}) ];
          buildInputs = [
            pkgs.time
            pkgs.ccls
            #for llvm-symbolizer
            pkgs.llvmPackages.libllvm
            pkgs.gdb
            pkgs.cudaPackages.cuda_sanitizer_api
            pkgs.perf

            #temp
            pkgs.nodejs_22
            pkgs.typescript-language-server
            pkgs.typescript
          ];

          shellHook = ''
          export OMP_PATH=${pkgs.mkl}/lib
          export MKL_PREFIX=${pkgs.mkl}
          export PATH=$(pwd)/build/apps:$(pwd)/build/apps/utils:$PATH
          export LD_LIBRARY_PATH=/usr/lib/x86_64-linux-gnu/nvidia/current/:/nix/var/nix/nvidia/current:$LD_LIBRARY_PATH
          export PYTHONPATH=$(pwd):$PYTHONPATH

          echo "%compile_commands.json" > .ccls
          echo "--gcc-toolchain=${pkgs.stdenv.cc.cc.outPath}" >> .ccls
          '';
        };
      };
    };

}
