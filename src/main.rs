use std::collections::HashMap;
#[cfg(feature = "desktop")]
use std::net::SocketAddr;
use std::process::exit;

use yantra::app::{build_router, ServerOptions, YantraApp};

fn print_help() {
    println!(
        "Yantra {}\n\nUsage: yantra [OPTIONS]\n\nOptions:\n  --desktop        Open the native desktop window\n  --server         Run the local web server only (default)\n  --port <PORT>    Port for server mode (default 4173)\n  --version        Print the version\n  -h, --help       Show this help\n\nEnvironment:\n  YANTRA_PORT      Port for server mode\n  YANTRA_DESKTOP   Set to 1 to default to desktop mode\n  YANTRA_HOME      Config, backups and drafts directory\n  YANTRA_OLLAMA_URL / OLLAMA_HOST  Ollama endpoint",
        yantra::config::APP_VERSION
    );
}

fn main() {
    let env: HashMap<String, String> = std::env::vars().collect();
    let mut desktop = env
        .get("YANTRA_DESKTOP")
        .map(|value| {
            let lowered = value.trim().to_ascii_lowercase();
            !(lowered.is_empty() || lowered == "0" || lowered == "false" || lowered == "no")
        })
        .unwrap_or(false);
    let mut port_raw = env
        .get("YANTRA_PORT")
        .filter(|s| !s.is_empty())
        .or_else(|| env.get("ABHI_PORT").filter(|s| !s.is_empty()))
        .cloned()
        .unwrap_or_else(|| "4173".to_string());

    let mut args = std::env::args().skip(1).peekable();
    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--desktop" | "desktop" => desktop = true,
            "--server" | "--web" | "server" => desktop = false,
            "--port" | "-p" => {
                match args.next() {
                    Some(value) => port_raw = value,
                    None => {
                        eprintln!("[yantra] missing value for --port");
                        exit(1);
                    }
                }
            }
            "--version" | "-V" => {
                println!("yantra {}", yantra::config::APP_VERSION);
                return;
            }
            "--help" | "-h" => {
                print_help();
                return;
            }
            other => {
                if let Some(value) = other.strip_prefix("--port=") {
                    port_raw = value.to_string();
                } else {
                    eprintln!("[yantra] unknown argument: {other}");
                    print_help();
                    exit(1);
                }
            }
        }
    }

    let runtime = tokio::runtime::Builder::new_multi_thread()
        .enable_all()
        .build()
        .unwrap_or_else(|error| {
            eprintln!("[yantra] failed to start: {error}");
            exit(1);
        });

    let app = runtime.block_on(YantraApp::create(ServerOptions {
        env: env.clone(),
        ..Default::default()
    }));

    if desktop {
        #[cfg(feature = "desktop")]
        {
            let listener = runtime.block_on(async {
                tokio::net::TcpListener::bind(("127.0.0.1", 0u16)).await
            });
            let listener = match listener {
                Ok(listener) => listener,
                Err(error) => {
                    eprintln!("[yantra] server error: {error}");
                    exit(1);
                }
            };
            let addr = listener.local_addr().unwrap_or_else(|_| {
                SocketAddr::from(([127, 0, 0, 1], 0))
            });
            let url = format!("http://127.0.0.1:{}", addr.port());
            let router = build_router(app);
            let server = runtime.spawn(async move {
                if let Err(error) = axum::serve(listener, router).await {
                    eprintln!("[yantra] server error: {error}");
                }
            });
            yantra::desktop::run(url, env);
            server.abort();
            return;
        }
        #[cfg(not(feature = "desktop"))]
        {
            eprintln!("[yantra] this build does not include desktop support");
            exit(1);
        }
    }

    let port: u16 = match port_raw.trim().parse::<u16>() {
        Ok(port) => port,
        Err(_) => {
            eprintln!("[yantra] failed to start: invalid port {port_raw:?}");
            exit(1);
        }
    };
    let host = "127.0.0.1";
    let listener = match runtime.block_on(tokio::net::TcpListener::bind((host, port))) {
        Ok(listener) => listener,
        Err(error) if error.kind() == std::io::ErrorKind::AddrInUse => {
            eprintln!("[yantra] port {port} is already in use");
            exit(2);
        }
        Err(error) => {
            eprintln!("[yantra] server error: {error}");
            exit(1);
        }
    };
    println!("[yantra] listening on http://{host}:{port}");
    let router = build_router(app);
    if let Err(error) = runtime.block_on(async move { axum::serve(listener, router).await }) {
        eprintln!("[yantra] server error: {error}");
        exit(1);
    }
}
