{
  description = "DiskAnn";

  inputs = {
    nixpkgs.url = "nixpkgs/c19d62ad2265b16e2199c5feb4650fe459ca1c46";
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
          stdenv = pkgs.llvmPackages_18.stdenv;
          faiss-git=pkgs.faiss-clang-git;
          llvmPackages=pkgs.llvmPackages_18;
        };
        ccls_18 = prev.ccls.override({llvmPackages=final.llvmPackages_18;});
      };

      packages.x86_64-linux = {
        inherit (pkgs)
          faiss-git
          diskann;
        default = pkgs.diskann;
      };

      devShells.x86_64-linux = {
        #dev env with clang compiler
        default = pkgs.mkShell.override { stdenv = pkgs.llvmPackages_18.stdenv; } {

          inputsFrom = [ pkgs.diskann_clang ];
          buildInputs = [
            pkgs.time
            pkgs.ccls_18
            #for llvm-symbolizer
            pkgs.llvmPackages_18.libllvm
            pkgs.gdb
          ];

          shellHook = ''
          export OMP_PATH=${pkgs.mkl}/lib
          export MKL_PREFIX=${pkgs.mkl}
          export PATH=$(pwd)/build/apps:$(pwd)/build/apps/utils:$PATH
          export LD_LIBRARY_PATH=/usr/lib/x86_64-linux-gnu/nvidia/current/:$LD_LIBRARY_PATH
          export PYTHONPATH=$(pwd):$PYTHONPATH
          '';
        };
      };
    };

}
