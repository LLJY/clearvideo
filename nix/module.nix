{ self }:
{
  config,
  lib,
  pkgs,
  ...
}:
let
  cfg = config.services.clearvideo;
  system = pkgs.stdenv.hostPlatform.system;
in
{
  options.services.clearvideo = {
    enable = lib.mkEnableOption "ClearVideo webcam enhancer and virtual camera";
    package = lib.mkOption {
      type = lib.types.package;
      default = self.packages.${system}.default;
      description = "ClearVideo package to use.";
    };
    user = lib.mkOption {
      type = lib.types.nullOr lib.types.str;
      default = null;
      example = "dev";
      description = "User to add to the video group so the engine can open the camera and loopback at login.";
    };
  };

  config = lib.mkIf cfg.enable {
    environment.systemPackages = [ cfg.package ];

    # v4l2loopback: /dev/video42 labelled "ClearVideo", exclusive_caps so apps see a camera only while the engine is attached.
    boot.kernelModules = [ "v4l2loopback" ];
    boot.extraModulePackages = [ config.boot.kernelPackages.v4l2loopback ];
    boot.extraModprobeConfig = ''
      options v4l2loopback devices=1 video_nr=42 card_label="ClearVideo" exclusive_caps=1 max_buffers=2
    '';
    services.udev.extraRules = ''
      SUBSYSTEM=="video4linux", KERNEL=="video42", ATTR{name}=="ClearVideo", GROUP="video", MODE="0660"
    '';
    users.users = lib.optionalAttrs (cfg.user != null) {
      ${cfg.user}.extraGroups = [ "video" ];
    };

    # The engine runs in the user's systemd manager, started at login before WirePlumber (the same order as the
    # Arch package's user unit).
    systemd.user.services.clearvideo = {
      description = "ClearVideo webcam enhancer (virtual camera \"ClearVideo\")";
      documentation = [ "https://github.com/LLJY/clearvideo" ];
      wantedBy = [ "default.target" ];
      unitConfig = {
        Before = "wireplumber.service";
        NotifyAccess = "main";
      };
      serviceConfig = {
        Type = "notify";
        ExecStart = "${cfg.package}/bin/clearvideo run";
        ExecReload = "${pkgs.coreutils}/bin/kill -HUP $MAINPID";
        Restart = "on-failure";
        RestartForceExitStatus = "SIGHUP";
        RestartSec = 5;
        TimeoutStartSec = 15;
      };
      environment.CLEARVIDEO_REACTIONS_ATLAS = "${cfg.package}/share/clearvideo/reactions.atlas";
    };

    environment.etc."xdg/autostart/clearvideo-tray.desktop".source =
      "${cfg.package}/etc/xdg/autostart/clearvideo-tray.desktop";
  };
}
