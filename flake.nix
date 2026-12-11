{
  description = "kisim: run KiCad schematics or plain ngspice netlists from Python";

  inputs.nixpkgs.url = "github:NixOS/nixpkgs/nixos-unstable";

  outputs = { self, nixpkgs }:
    let
      systems = [ "x86_64-linux" "aarch64-linux" "x86_64-darwin" "aarch64-darwin" ];
      forAll = f: nixpkgs.lib.genAttrs systems (system:
        f (import nixpkgs { inherit system; overlays = [ self.overlays.default ]; }));

      # Python package set extension: kisim, spicelib and clipin (nixpkgs versions take
      # precedence).
      pyExt = pfinal: pprev: {
        clipin = pprev.clipin or (pfinal.buildPythonPackage rec {
          pname = "clipin";
          version = "1.0.0";
          pyproject = true;
          src = pfinal.fetchPypi { inherit pname version; hash = "sha256-+CBM/rWNuG1Y4ZeHtopPoTY9m8Gw0wclQIGZZzhQ5Pk="; };
          build-system = [ pfinal.poetry-core ];
          doCheck = false;
        });
        spicelib = pprev.spicelib or (pfinal.buildPythonPackage rec {
          pname = "spicelib";
          version = "1.6.4";
          pyproject = true;
          src = pfinal.fetchPypi { inherit pname version; hash = "sha256-mVZ5u6xB2cCUFSXdEvCKADymZEQXUifCxyowxkba4fc="; };
          build-system = [ pfinal.poetry-core ];
          dependencies = with pfinal; [ clipin matplotlib numpy psutil scipy ];
          pythonRelaxDeps = true;
          doCheck = false;
        });
        kisim = pfinal.buildPythonPackage {
          pname = "kisim";
          version = "0.2.0";
          pyproject = true;
          src = self;
          build-system = [ pfinal.setuptools ];
          dependencies = with pfinal; [ numpy matplotlib spicelib ];
          optional-dependencies = with pfinal; { control = [ control ]; debug = [ ptpython ]; };
          pythonImportsCheck = [ "kisim" ];
        };
      };

      shell = pkgs: withKicad: pkgs.mkShell {
        packages = [
          (pkgs.python3.withPackages (ps: with ps; [ kisim scipy control ptpython ]))
          pkgs.ngspice
        ] ++ pkgs.lib.optional withKicad pkgs.kicad-small;   # provides kicad-cli
      };
    in {
      overlays.default = final: prev: {
        pythonPackagesExtensions = prev.pythonPackagesExtensions ++ [ pyExt ];
      };

      packages = forAll (pkgs: {
        default = pkgs.python3.pkgs.kisim;
        kisim = pkgs.python3.pkgs.kisim;
      });

      devShells = forAll (pkgs: {
        default = shell pkgs true;    # .kicad_sch and netlists
        netlist = shell pkgs false;   # plain netlists only: skips the large KiCad download
      });
    };
}
