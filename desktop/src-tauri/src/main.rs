#![cfg_attr(not(debug_assertions), windows_subsystem = "windows")]

use std::path::PathBuf;
use std::process::{Child, Command};
use std::sync::Mutex;
use std::time::Duration;
use tauri::Manager;

struct BackendChild(Mutex<Option<Child>>);

fn find_backend_exe() -> Option<PathBuf> {
    let candidates = [
        PathBuf::from(r"c:\Users\hp\Documents\pitchvision-studio\backend\build\pitchvision-best.exe"),
        PathBuf::from(r"c:\Users\hp\Documents\pitchvision-studio\best_pitchvision\backend\build\pitchvision-best.exe"),
        PathBuf::from("pitchvision-best.exe"),
    ];
    for p in candidates {
        if p.exists() {
            return Some(p);
        }
    }
    None
}

fn main() {
    let mut child_opt: Option<Child> = None;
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
            // Brief grace period so port 8000 binds before WebView2 fetches /api/models
            std::thread::sleep(Duration::from_millis(600));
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
