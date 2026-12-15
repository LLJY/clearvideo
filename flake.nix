{
  description = "ClearVideo webcam enhancer (NixOS/Intel adaptation)";

  inputs.nixpkgs.url = "github:NixOS/nixpkgs/nixos-unstable";

  outputs =
    { self, nixpkgs }:
    let
      systems = [ "x86_64-linux" ];
      forAllSystems = f: nixpkgs.lib.genAttrs systems (system: f nixpkgs.legacyPackages.${system});
      mkPackage =
        pkgs:
        let
          lib = pkgs.lib;
          pyTray = pkgs.python3.withPackages (ps: [
            ps.pygobject3
            ps.pillow
          ]);
          giPath = lib.makeSearchPath "lib/girepository-1.0" [
            pkgs.gtk3
            pkgs.libayatana-appindicator
            pkgs.gdk-pixbuf
            pkgs.pango.out
            pkgs.atk.out
            pkgs.gobject-introspection
            pkgs.at-spi2-core
            pkgs.harfbuzz
            pkgs.graphene
          ];
          trayLibs = lib.makeLibraryPath [
            pkgs.gtk3
            pkgs.libayatana-appindicator
          ];
          engineLibs = lib.makeLibraryPath [
            pkgs.vulkan-loader
            pkgs.libva
          ];
        in
        pkgs.rustPlatform.buildRustPackage {
          pname = "clearvideo";
          version = "1.1.0";

          src = lib.fileset.toSource {
            root = ./.;
            fileset = lib.fileset.unions [
              ./engine/Cargo.toml
              ./engine/Cargo.lock
              ./engine/crates
              ./engine/setup
              ./tray/clearvideo-tray.py
              ./tray/cvbg.py
              ./tray/clearvideo-tray.desktop
              ./LICENSE
              ./NOTICE
            ];
          };

          cargoLock.lockFile = ./engine/Cargo.lock;
          cargoRoot = "engine";
          buildAndTestSubdir = "engine";

          nativeBuildInputs = [
            pkgs.pkg-config
            pkgs.shaderc
            pkgs.makeWrapper
            pkgs.fontconfig
            (pkgs.python3.withPackages (ps: [ ps.pillow ]))
          ];
          buildInputs = [
            pkgs.libva
            pkgs.vulkan-loader
          ];

          GLSLC = "${pkgs.shaderc.bin}/bin/glslc";
          doCheck = false;

          preBuild = ''
            export FONTCONFIG_FILE=${pkgs.makeFontsConf { fontDirectories = [ pkgs.noto-fonts-color-emoji ]; }}
            python3 ${./engine/setup/emoji_atlas.py} reactions.atlas
          '';

          installPhase = ''
            runHook preInstall
            bin="$(find . -type f -path '*/release/clearvideo' -print -quit)"
            install -Dm755 "$bin" $out/bin/clearvideo
            install -Dm644 reactions.atlas $out/share/clearvideo/reactions.atlas
            install -Dm644 ${./engine/setup/clearvideo.service} $out/lib/systemd/user/clearvideo.service
            install -Dm755 ${./engine/setup/loopback/install.sh} $out/bin/clearvideo-setup-camera
            install -Dm755 ${./tray/clearvideo-tray.py} $out/bin/clearvideo-tray
            substituteInPlace $out/bin/clearvideo-tray \
              --replace-fail '#!/usr/bin/python3' '#!${pyTray}/bin/python3'
            install -Dm644 ${./tray/cvbg.py} $out/lib/clearvideo/cvbg.py
            install -Dm644 ${./tray/clearvideo-tray.desktop} $out/share/applications/clearvideo-tray.desktop
            install -Dm644 ${./tray/clearvideo-tray.desktop} $out/etc/xdg/autostart/clearvideo-tray.desktop
            runHook postInstall
          '';

          postFixup = ''
            wrapProgram $out/bin/clearvideo \
              --set CLEARVIDEO_REACTIONS_ATLAS $out/share/clearvideo/reactions.atlas \
              --prefix LD_LIBRARY_PATH : "${engineLibs}:/run/opengl-driver/lib"
            wrapProgram $out/bin/clearvideo-tray \
              --prefix GI_TYPELIB_PATH : "${giPath}" \
              --prefix LD_LIBRARY_PATH : "${trayLibs}"
          '';

          meta = {
            description = "Webcam enhancer and virtual camera";
            homepage = "https://github.com/LLJY/clearvideo";
            license = lib.licenses.gpl3Plus;
            mainProgram = "clearvideo";
            platforms = lib.platforms.linux;
          };
        };
    in
    {
      packages = forAllSystems (pkgs: {
        clearvideo = mkPackage pkgs;
        default = mkPackage pkgs;
      });

      nixosModules.default = import ./nix/module.nix { inherit self; };

      devShells = forAllSystems (pkgs: {
        default = pkgs.mkShell {
          nativeBuildInputs = [
            pkgs.cargo
            pkgs.rustc
            pkgs.rustfmt
            pkgs.clippy
            pkgs.pkg-config
            pkgs.shaderc
            pkgs.python3
          ];
          buildInputs = [
            pkgs.libva
            pkgs.vulkan-loader
            pkgs.mesa
            pkgs.python3Packages.pytest
            pkgs.python3Packages.pillow
          ];
          shellHook = ''
            export GLSLC="${pkgs.shaderc.bin}/bin/glslc"
            export LD_LIBRARY_PATH="${pkgs.vulkan-loader}/lib:/run/opengl-driver/lib''${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
            export LIBRARY_PATH="${pkgs.libva}/lib''${LIBRARY_PATH:+:$LIBRARY_PATH}"
          '';
        };
      });
    };
}
