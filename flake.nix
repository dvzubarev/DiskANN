{
  description = "DiskAnn";

  inputs = {
    nixpkgs.url = "nixpkgs/99eada0c920f5639d6b64d40592ff28cadcf381a";
    faiss.url = "github:dvzubarev/faiss";
  };

  outputs = { self, nixpkgs, faiss }:
    let pkgs = import nixpkgs {
          system = "x86_64-linux";
          overlays = [ self.overlays.default faiss.overlays.default ];
          config = {
            allowUnfree = true;
          };
        };
    in {
      overlays.default = final: prev: {
        diskann = final.callPackage ./nix {src=self;};
        diskann_debug = final.callPackage ./nix {src=self; debug=true;};
        diskann_cu11 = final.callPackage ./nix { src=self; faiss-git=final.faiss-cu11-git; };
        diskann_cu11_debug = final.callPackage ./nix { src=self; faiss-git=final.faiss-cu11-git; debug=true; };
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
          diskann
          diskann_cu11;
        default = pkgs.diskann;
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
          ];

          shellHook = ''
          export OMP_PATH=${pkgs.mkl}/lib
          export MKL_PREFIX=${pkgs.mkl}
          export PATH=$(pwd)/build/apps:$(pwd)/build/apps/utils:$PATH
          export LD_LIBRARY_PATH=/usr/lib/x86_64-linux-gnu/nvidia/current/:$LD_LIBRARY_PATH
          export PYTHONPATH=$(pwd):$PYTHONPATH

          echo "%compile_commands.json" > .ccls
          echo "--gcc-toolchain=${pkgs.stdenv.cc.cc.outPath}" >> .ccls
          '';
        };
      };
    };

}
