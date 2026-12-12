#![cfg_attr(not(debug_assertions), windows_subsystem = "windows")]

use std::net::{SocketAddr, TcpStream};
use std::path::PathBuf;
use std::process::{Child, Command};
use std::sync::Mutex;
use std::time::{Duration, Instant};
use tauri::Manager;

struct BackendChild(Mutex<Option<Child>>);

fn is_backend_ready() -> bool {
    let addr: SocketAddr = "127.0.0.1:8000".parse().unwrap();
    TcpStream::connect_timeout(&addr, Duration::from_millis(120)).is_ok()
}

fn find_backend_exe() -> Option<PathBuf> {
    let mut candidates: Vec<PathBuf> = Vec::new();

    if let Ok(cur_exe) = std::env::current_exe() {
        if let Some(dir) = cur_exe.parent() {
            // Portable release layout: PitchVisionStudio.exe sits next to pitchvision-best.exe
            candidates.push(dir.join("pitchvision-best.exe"));
            candidates.push(dir.join("backend").join("build").join("pitchvision-best.exe"));
            // Dev cargo target/release layout
            if let Some(up3) = dir.parent().and_then(|p| p.parent()).and_then(|p| p.parent()) {
                candidates.push(up3.join("backend").join("build").join("pitchvision-best.exe"));
            }
            if let Some(up4) = dir
                .parent()
                .and_then(|p| p.parent())
                .and_then(|p| p.parent())
                .and_then(|p| p.parent())
            {
                candidates.push(up4.join("backend").join("build").join("pitchvision-best.exe"));
            }
        }
    }

    if let Ok(cwd) = std::env::current_dir() {
        candidates.push(cwd.join("pitchvision-best.exe"));
        candidates.push(cwd.join("backend").join("build").join("pitchvision-best.exe"));
    }

    candidates.push(PathBuf::from(
        r"c:\Users\hp\Documents\pitchvision-studio\backend\build\pitchvision-best.exe",
    ));

    candidates.into_iter().find(|p| p.is_file())
}

fn main() {
    let mut child_opt: Option<Child> = None;

    if !is_backend_ready() {
        if let Some(exe) = find_backend_exe() {
            let mut cmd = Command::new(&exe);
            if let Some(dir) = exe.parent() {
                cmd.current_dir(dir);
            }
            #[cfg(windows)]
            {
                use std::os::windows::process::CommandExt;
                const CREATE_NO_WINDOW: u32 = 0x08000000;
                cmd.creation_flags(CREATE_NO_WINDOW);
            }
            if let Ok(ch) = cmd.spawn() {
                child_opt = Some(ch);
                // Wait until 127.0.0.1:8000 actually accepts connections (up to 6s)
                let deadline = Instant::now() + Duration::from_secs(6);
                while Instant::now() < deadline {
                    if is_backend_ready() {
                        break;
                    }
                    std::thread::sleep(Duration::from_millis(100));
                }
            }
        }
    }

    let app = tauri::Builder::default()
        .manage(BackendChild(Mutex::new(child_opt)))
        .build(tauri::generate_context!())
        .expect("error while building PitchVision Tauri app");

    app.run(|app_handle, event| {
        if let tauri::RunEvent::Exit = event {
            if let Some(state) = app_handle.try_state::<BackendChild>() {
                if let Ok(mut guard) = state.0.lock() {
                    if let Some(mut ch) = guard.take() {
                        let _ = ch.kill();
                        let _ = ch.wait();
                    }
                }
            }
        }
    });
}
