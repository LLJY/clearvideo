//! `~/.config/clearvideo/config.toml`.

use anyhow::{Context, Result, bail};
use serde::Deserialize;
use std::path::{Path, PathBuf};

#[derive(Debug, Clone, PartialEq, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct Config {
    /// V4L2 device of the physical camera.
    pub camera: PathBuf,
    /// Card label of the v4l2loopback device the result is published on.
    pub loopback_label: String,
    /// Run the enhancement chain (needs the NPU build: the package's, or a user's from `./build-npu.sh`). `false` is
    /// a bypass: decode, convert to YUYV, publish.
    pub enhance: bool,
    /// Steer the camera's auto exposure to the detected face (UVC ROI). Needs `enhance`; ignored in bypass.
    pub face_roi: bool,
}

impl Default for Config {
    fn default() -> Config {
        Config {
            camera: PathBuf::from("/dev/video0"),
            loopback_label: "ClearVideo".into(),
            enhance: true,
            face_roi: true,
        }
    }
}

impl Config {
    /// `$XDG_CONFIG_HOME/clearvideo/config.toml`, else `~/.config/clearvideo/config.toml`.
    pub fn default_path() -> Result<PathBuf> {
        match xdg_dir("XDG_CONFIG_HOME", ".config") {
            Some(base) => Ok(base.join("clearvideo/config.toml")),
            None => bail!("neither XDG_CONFIG_HOME nor HOME is set; pass --config"),
        }
    }

    /// Loads `path`. An explicit path must exist; the default path may be missing (defaults apply).
    pub fn load(path: Option<&Path>) -> Result<Config> {
        let (path, explicit) = match path {
            Some(p) => (p.to_path_buf(), true),
            None => (Config::default_path()?, false),
        };
        match std::fs::read_to_string(&path) {
            Ok(text) => toml::from_str(&text).with_context(|| format!("parsing {}", path.display())),
            Err(e) if e.kind() == std::io::ErrorKind::NotFound && !explicit => Ok(Config::default()),
            Err(e) => Err(e).with_context(|| format!("reading {}", path.display())),
        }
    }
}

/// Where `run --record` puts a bare file name: `$XDG_DATA_HOME/clearvideo/clips`, else
/// `~/.local/share/clearvideo/clips`.
pub fn clips_dir() -> Result<PathBuf> {
    match xdg_dir("XDG_DATA_HOME", ".local/share") {
        Some(base) => Ok(base.join("clearvideo/clips")),
        None => bail!("neither XDG_DATA_HOME nor HOME is set; give --record a path with a directory"),
    }
}

/// `$var` if set and not empty, else `$HOME/<home_relative>`.
pub(crate) fn xdg_dir(var: &str, home_relative: &str) -> Option<PathBuf> {
    match std::env::var_os(var).filter(|v| !v.is_empty()) {
        Some(x) => Some(PathBuf::from(x)),
        None => std::env::var_os("HOME").filter(|v| !v.is_empty()).map(|h| PathBuf::from(h).join(home_relative)),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn partial_file_keeps_defaults_for_the_rest() {
        let c: Config = toml::from_str("enhance = false\nloopback_label = \"Cam\"\n").unwrap();
        assert!(!c.enhance);
        assert_eq!(c.loopback_label, "Cam");
        assert_eq!(c.camera, Config::default().camera);
        assert!(c.face_roi);
    }

    #[test]
    fn a_misspelt_key_is_an_error() {
        assert!(toml::from_str::<Config>("enhanse = true\n").is_err());
    }
}
