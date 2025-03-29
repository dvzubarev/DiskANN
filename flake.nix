{
  description = "DiskAnn";

  inputs = {
    nixpkgs.url = "nixpkgs/bd3bac8bfb542dbde7ffffb6987a1a1f9d41699f";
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
        diskann_clang = final.callPackage ./nix {
          src=self;
          stdenv = pkgs.llvmPackages.stdenv;
          faiss-git=pkgs.faiss-clang-git;
          llvmPackages=pkgs.llvmPackages;
        };
        # ccls_18 = prev.ccls.override({llvmPackages=final.llvmPackages_18;});
      };

      packages.x86_64-linux = {
        inherit (pkgs)
          faiss-git
          diskann;
        default = pkgs.diskann;
      };

      devShells.x86_64-linux = {
        #dev env with clang compiler
        default = pkgs.mkShell.override { stdenv = pkgs.llvmPackages.stdenv; } {

          inputsFrom = [ pkgs.diskann_clang ];
          buildInputs = [
            pkgs.time
            pkgs.ccls
            #for llvm-symbolizer
            pkgs.llvmPackages.libllvm
            pkgs.gdb
          ];

          shellHook = ''
          export OMP_PATH=${pkgs.mkl}/lib
          export MKL_PREFIX=${pkgs.mkl}
          export CXXFLAGS="-DLIBCUDACXX_ENABLE_EXPERIMENTAL_MEMORY_RESOURCE"
          export PATH=$(pwd)/build/apps:$(pwd)/build/apps/utils:$PATH
          export LD_LIBRARY_PATH=/usr/lib/x86_64-linux-gnu/nvidia/current/:$LD_LIBRARY_PATH
          export PYTHONPATH=$(pwd):$PYTHONPATH
          '';
        };
      };
    };

}
