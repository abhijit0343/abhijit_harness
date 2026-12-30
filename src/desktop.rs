//! Native desktop shell for Yantra, implemented with GTK4 and WebKitGTK 6.
//!
//! The shell embeds the same local Axum server and UI used in browser mode, and
//! exposes the `window.yantraDesktop` bridge expected by `public/app.js`.

use gtk4 as gtk;
use gtk::gdk;
use gtk::{gio, Application, ApplicationWindow};
use serde_json::Value;
use std::collections::HashMap;
use std::path::{Path, PathBuf};
use webkit6::prelude::*;
use webkit6::{
    NavigationPolicyDecision, PolicyDecisionType, Settings, UserContentInjectedFrames,
    UserContentManager, UserScript, UserScriptInjectionTime, WebView,
};

const BRIDGE_SCRIPT: &str = r#"
(() => {
  if (window.yantraDesktop) return;
  let nextId = 1;
  const pending = new Map();
  let maximized = false;
  let maximizedCb = null;

  const post = (payload) => {
    try {
      window.webkit.messageHandlers.yantra.postMessage(JSON.stringify(payload));
    } catch (_) {}
  };

  window.__yantraDesktopResolvePick = (id, picked) => {
    const resolve = pending.get(id);
    if (resolve) {
      pending.delete(id);
      resolve(picked);
    }
  };

  window.__yantraMaximizedChanged = (value) => {
    maximized = Boolean(value);
    if (maximizedCb) {
      try { maximizedCb(maximized); } catch (_) {}
    }
  };

  window.yantraDesktop = {
    isDesktop: true,
    pickFolder: (startPath) => new Promise((resolve) => {
      const id = nextId++;
      pending.set(id, resolve);
      post({
        action: 'pick-folder',
        id,
        startPath: typeof startPath === 'string' ? startPath : '',
      });
    }),
    minimize: () => post({ action: 'minimize' }),
    toggleMaximize: () => post({ action: 'toggle-maximize' }),
    close: () => post({ action: 'close' }),
    isMaximized: () => maximized,
    onMaximizedChange: (callback) => {
      maximizedCb = typeof callback === 'function' ? callback : null;
    },
  };

  // WebKitGTK does not implement Electron's -webkit-app-region CSS property,
  // so emulate the draggable title bar with a small movement threshold. That
  // keeps clicks on buttons and double-clicks to maximize working normally.
  const wireTitlebarDrag = () => {
    const bar = document.querySelector('.topbar');
    if (!bar || bar.dataset.yantraDragWired) return;
    bar.dataset.yantraDragWired = '1';
    let start = null;
    const interactive = (target) =>
      target instanceof Element &&
      Boolean(target.closest('button, input, select, textarea, a, .window-controls, .conn'));

    bar.addEventListener('mousedown', (event) => {
      if (event.button !== 0 || event.detail > 1 || interactive(event.target)) return;
      start = { x: event.screenX, y: event.screenY };
    });
    bar.addEventListener('mousemove', (event) => {
      if (!start) return;
      if ((event.buttons & 1) === 0) {
        start = null;
        return;
      }
      if (Math.abs(event.screenX - start.x) < 4 && Math.abs(event.screenY - start.y) < 4) return;
      start = null;
      post({ action: 'drag-window' });
    });
    const stop = () => { start = null; };
    bar.addEventListener('mouseup', stop);
    bar.addEventListener('mouseleave', stop);
  };

  if (document.readyState === 'loading') {
    document.addEventListener('DOMContentLoaded', wireTitlebarDrag);
  } else {
    wireTitlebarDrag();
  }
})();
"#;

fn env_flag(env: &HashMap<String, String>, key: &str) -> bool {
    env.get(key)
        .map(|value| {
            let lowered = value.trim().to_ascii_lowercase();
            !(lowered.is_empty() || lowered == "0" || lowered == "false" || lowered == "no")
        })
        .unwrap_or(false)
}

fn expand_start_path(start: &str, env: &HashMap<String, String>) -> Option<PathBuf> {
    let trimmed = start.trim();
    if trimmed.is_empty() {
        return None;
    }
    let expanded = crate::config::expand_home(trimmed);
    let candidate = if expanded.is_absolute() {
        expanded
    } else {
        let _ = env;
        expanded
    };
    if candidate.is_dir() {
        return Some(candidate);
    }
    candidate.parent().filter(|p| p.is_dir()).map(Path::to_path_buf)
}

fn evaluate(webview: &WebView, script: &str) {
    webview.evaluate_javascript(script, None, None, None::<&gio::Cancellable>, |_| {});
}

fn send_maximized(webview: &WebView, maximized: bool) {
    evaluate(
        webview,
        &format!("window.__yantraMaximizedChanged && window.__yantraMaximizedChanged({maximized});"),
    );
}

fn resolve_pick(webview: &WebView, id: u64, path: Option<&Path>) {
    let value = match path {
        Some(path) => Value::String(path.to_string_lossy().to_string()),
        None => Value::Null,
    };
    evaluate(
        webview,
        &format!(
            "window.__yantraDesktopResolvePick && window.__yantraDesktopResolvePick({id}, {});",
            value
        ),
    );
}

fn open_external_if_web(target: &str) {
    if target.starts_with("https://") || target.starts_with("http://") {
        let _ = gio::AppInfo::launch_default_for_uri(target, None::<&gio::AppLaunchContext>);
    }
}

fn begin_window_drag(window: &ApplicationWindow) {
    let Some(surface) = window.surface() else {
        return;
    };
    let Some(toplevel) = surface.downcast_ref::<gdk::Toplevel>() else {
        return;
    };
    let Some(display) = gdk::Display::default() else {
        return;
    };
    let Some(seat) = display.default_seat() else {
        return;
    };
    let Some(pointer) = seat.pointer() else {
        return;
    };
    let (x, y) = surface
        .device_position(&pointer)
        .map(|(x, y, _)| (x, y))
        .unwrap_or((0.0, 0.0));
    toplevel.begin_move(&pointer, 1, x, y, gdk::CURRENT_TIME);
}

fn run_folder_picker(
    window: &ApplicationWindow,
    webview: &WebView,
    id: u64,
    start_path: &str,
    env: &HashMap<String, String>,
) {
    let dialog = gtk::FileDialog::builder()
        .title("Choose a folder for Yantra")
        .modal(true)
        .build();
    dialog.set_accept_label(Some("Open folder"));
    if let Some(initial) = expand_start_path(start_path, env) {
        let file = gio::File::for_path(initial);
        dialog.set_initial_folder(Some(&file));
    }
    let webview = webview.clone();
    dialog.select_folder(Some(window), None::<&gio::Cancellable>, move |result| {
        let picked = result.ok().and_then(|file| file.path());
        resolve_pick(&webview, id, picked.as_deref());
    });
}

fn handle_bridge_message(
    raw: &str,
    window: &ApplicationWindow,
    webview: &WebView,
    env: &HashMap<String, String>,
) {
    let Ok(message) = serde_json::from_str::<Value>(raw) else {
        return;
    };
    let Some(action) = message.get("action").and_then(|value| value.as_str()) else {
        return;
    };
    match action {
        "minimize" => window.minimize(),
        "toggle-maximize" => {
            if window.is_maximized() {
                window.unmaximize();
            } else {
                window.maximize();
            }
        }
        "close" => window.close(),
        "drag-window" => begin_window_drag(window),
        "pick-folder" => {
            let id = message.get("id").and_then(|value| value.as_u64()).unwrap_or(0);
            let start = message
                .get("startPath")
                .and_then(|value| value.as_str())
                .unwrap_or("");
            run_folder_picker(window, webview, id, start, env);
        }
        _ => {}
    }
}

fn create_window(
    app: &Application,
    url: &str,
    env: HashMap<String, String>,
) -> ApplicationWindow {
    let dev = env_flag(&env, "YANTRA_DEVTOOLS") || env_flag(&env, "ABHI_DEVTOOLS");
    let dark = gtk::Settings::default()
        .map(|settings| settings.is_gtk_application_prefer_dark_theme())
        .unwrap_or(false);

    let user_content = UserContentManager::new();
    user_content.register_script_message_handler("yantra", None);
    let script = UserScript::new(
        BRIDGE_SCRIPT,
        UserContentInjectedFrames::TopFrame,
        UserScriptInjectionTime::Start,
        &[],
        &[],
    );
    user_content.add_script(&script);

    let settings = Settings::new();
    settings.set_enable_media(true);
    settings.set_enable_media_stream(true);
    settings.set_enable_media_capabilities(true);
    settings.set_enable_javascript(true);
    settings.set_enable_developer_extras(dev);

    let webview = WebView::builder()
        .user_content_manager(&user_content)
        .settings(&settings)
        .build();

    let window = ApplicationWindow::builder()
        .application(app)
        .title("Yantra")
        .default_width(1380)
        .default_height(880)
        .decorated(false)
        .build();
    window.set_size_request(940, 620);
    window.set_child(Some(&webview));

    // Paint the native window backdrop with the same light/dark tone as the UI
    // so there is no white flash before the webview finishes its first paint.
    let provider = gtk::CssProvider::new();
    provider.load_from_string(if dark {
        "window { background-color: #121210; }"
    } else {
        "window { background-color: #f3f2ee; }"
    });
    gtk::style_context_add_provider_for_display(
        &gtk::prelude::WidgetExt::display(&window),
        &provider,
        gtk::STYLE_PROVIDER_PRIORITY_APPLICATION,
    );

    {
        let window = window.clone();
        let webview = webview.clone();
        user_content.connect_script_message_received(Some("yantra"), move |_manager, value| {
            let raw = value.to_str().to_string();
            handle_bridge_message(&raw, &window, &webview, &env);
        });
    }

    {
        let webview = webview.clone();
        window.connect_maximized_notify(move |window| {
            send_maximized(&webview, window.is_maximized());
        });
    }

    {
        webview.connect_permission_request(move |_webview, request| {
            if let Some(media) = request.downcast_ref::<webkit6::UserMediaPermissionRequest>() {
                if media.is_for_audio_device() && !media.is_for_video_device() {
                    request.allow();
                    return true;
                }
            }
            request.deny();
            true
        });
    }

    {
        let base = url.to_string();
        webview.connect_decide_policy(move |_webview, decision, decision_type| {
            if decision_type != PolicyDecisionType::NavigationAction {
                return false;
            }
            let Some(nav) = decision.downcast_ref::<NavigationPolicyDecision>() else {
                return false;
            };
            let target = nav
                .navigation_action()
                .and_then(|action| action.request())
                .and_then(|request| request.uri())
                .map(|uri| uri.to_string())
                .unwrap_or_default();
            let is_local = target == base
                || target.starts_with(&format!("{base}/"))
                || target.starts_with(&format!("{base}?"))
                || target.starts_with(&format!("{base}#"));
            if is_local
                || target.starts_with("about:")
                || target.starts_with("blob:")
                || target.starts_with("data:")
            {
                return false;
            }
            open_external_if_web(&target);
            decision.ignore();
            true
        });
    }

    {
        webview.connect_create(move |_webview, action| {
            if let Some(target) = action
                .request()
                .and_then(|request| request.uri())
                .map(|uri| uri.to_string())
            {
                open_external_if_web(&target);
            }
            None
        });
    }

    webview.load_uri(url);
    window.present();
    window
}

/// Start the native GTK4 + WebKitGTK desktop application.
///
/// This function must be called on the main thread. `url` is the local
/// `http://127.0.0.1:<port>` address of the embedded Axum server.
pub fn run(url: String, env: HashMap<String, String>) {
    let app = Application::new(Some("com.abhijit.Yantra"), gio::ApplicationFlags::empty());
    app.connect_activate(move |app| {
        if let Some(window) = app.active_window() {
            window.present();
            return;
        }
        let _ = create_window(app, &url, env.clone());
    });
    // Our CLI already parsed the process arguments; keep GTK from tripping
    // over flags such as `--desktop` that it does not know about.
    let _ = app.run_with_args::<&str>(&["yantra"]);
}
