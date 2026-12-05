use super::*;

struct Temp(PathBuf);

impl Temp {
    fn new(tag: &str) -> Temp {
        let p = std::env::temp_dir().join(format!("gy-integrate-{tag}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&p);
        std::fs::create_dir_all(&p).unwrap();
        Temp(p)
    }
    fn dirs(&self) -> Dirs {
        let home = self.0.join("Home");
        Dirs { config: Some(self.0.join("AppData")), xdg_config: Some(home.join(".config")), home: Some(home), ..Dirs::default() }
    }
    /// Pretend `client` is installed: create its configuration folder.
    fn install(&self, client: Client) -> PathBuf {
        let p = client.config_path(&self.dirs()).unwrap();
        std::fs::create_dir_all(p.parent().unwrap()).unwrap();
        p
    }
}

impl Drop for Temp {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

fn server() -> Server {
    Server {
        gy_exe: PathBuf::from(r"C:\Program Files\gety-reimpl\gy.exe"),
        mcp_url: mcp_url("http://127.0.0.1:31226/api/v1"),
        key: "gy_mcp_0123".into(),
        gy_home: None,
    }
}

fn json_of(p: &Path) -> serde_json::Value {
    serde_json::from_slice(&std::fs::read(p).unwrap()).unwrap()
}

#[test]
fn urls_ids_and_paths() {
    assert_eq!(mcp_url("http://127.0.0.1:31226/api/v1"), "http://127.0.0.1:31226/mcp");
    assert_eq!(mcp_url("http://127.0.0.1:4000/api/v1/"), "http://127.0.0.1:4000/mcp");
    for c in Client::ALL {
        assert_eq!(Client::from_id(c.id()), Some(c));
    }
    assert_eq!(Client::from_id("gemini_cli"), Some(Client::GeminiCli));
    assert_eq!(Client::from_id("claude"), Some(Client::ClaudeDesktop));
    let d = Dirs { config: Some("/a".into()), home: Some("/h".into()), xdg_config: Some("/h/.config".into()), codex_home: Some("/cx".into()), ..Dirs::default() };
    let p = |c: Client| c.config_path(&d).map(|p| p.to_string_lossy().replace('\\', "/"));
    assert_eq!(p(Client::ClaudeDesktop).as_deref(), Some("/a/Claude/claude_desktop_config.json"));
    assert_eq!(p(Client::Cursor).as_deref(), Some("/h/.cursor/mcp.json"));
    assert_eq!(p(Client::VsCode).as_deref(), Some("/a/Code/User/mcp.json"));
    assert_eq!(p(Client::Codex).as_deref(), Some("/cx/config.toml"));
    assert_eq!(p(Client::OpenCode).as_deref(), Some("/h/.config/opencode/opencode.json"));
    assert_eq!(p(Client::Windsurf).as_deref(), Some("/h/.codeium/windsurf/mcp_config.json"));
    assert_eq!(p(Client::Antigravity).as_deref(), Some("/h/.gemini/config/mcp_config.json"));
    assert_eq!(p(Client::GeminiCli).as_deref(), Some("/h/.gemini/settings.json"));
    assert_eq!(p(Client::CopilotCli).as_deref(), Some("/h/.copilot/mcp-config.json"));
    assert_eq!(Client::LmStudio.config_path(&d), None);
    assert_eq!(Client::Cursor.config_path(&Dirs::default()), None);
}

#[test]
fn claude_desktop_preserves_other_entries() {
    let t = Temp::new("claude");
    let c = Client::ClaudeDesktop;
    let path = c.config_path(&t.dirs()).unwrap();
    assert_eq!(status(c, &t.dirs()), Status::AppMissing);
    assert!(connect(c, &t.dirs(), &server()).is_err()); // nothing created for a missing app
    assert!(!path.parent().unwrap().exists());

    t.install(c);
    let original = "{\n  \"globalShortcut\": \"Ctrl+Space\",\n  \"mcpServers\": {\n    \"files\": {\"command\": \"npx\", \"args\": [\"-y\", \"server-fs\", \"C:\\\\x\"], \"n\": 1.50}\n  },\n  \"zeta\": [1, 2e3, null, true]\n}\n";
    std::fs::write(&path, original).unwrap();
    assert_eq!(status(c, &t.dirs()), Status::NotConnected);
    assert_eq!(connect(c, &t.dirs(), &server()), Ok(Outcome::Written(path.clone())));
    assert_eq!(status(c, &t.dirs()), Status::Connected);
    let v = json_of(&path);
    assert_eq!(v["globalShortcut"], "Ctrl+Space");
    assert_eq!(v["mcpServers"]["files"]["args"][2], "C:\\x");
    assert_eq!(v["mcpServers"]["gety"]["command"], r"C:\Program Files\gety-reimpl\gy.exe");
    assert_eq!(v["mcpServers"]["gety"]["args"], serde_json::json!(["mcp-proxy", "--key", "gy_mcp_0123"]));
    assert_eq!(v["mcpServers"]["gety"][MARKER_KEY], MARKER);
    let text = std::fs::read_to_string(&path).unwrap();
    assert!(text.find("globalShortcut").unwrap() < text.find("mcpServers").unwrap());
    assert!(text.find("\"files\"").unwrap() < text.find("\"gety\"").unwrap());
    assert!(text.contains("1.50") && text.contains("2e3"));
    assert!(text.find("\"zeta\"").unwrap() > text.find("\"gety\"").unwrap());

    let mut s2 = server();
    s2.key = "gy_mcp_new".into();
    s2.gy_home = Some(r"D:\profile".into());
    connect(c, &t.dirs(), &s2).unwrap();
    let v = json_of(&path);
    assert_eq!(v["mcpServers"]["gety"]["args"][2], "gy_mcp_new");
    assert_eq!(v["mcpServers"]["gety"]["env"]["GY_HOME"], r"D:\profile");
    assert_eq!(std::fs::read_to_string(&path).unwrap().matches("\"gety\"").count(), 1);

    assert_eq!(disconnect(c, &t.dirs()), Ok(true));
    assert_eq!(disconnect(c, &t.dirs()), Ok(false));
    let v = json_of(&path);
    assert!(v["mcpServers"].get("gety").is_none());
    assert_eq!(v["mcpServers"]["files"]["command"], "npx");
    assert_eq!(std::fs::read_dir(path.parent().unwrap()).unwrap().count(), 1); // no temporary files
}

#[test]
fn foreign_entries_are_left_alone() {
    let t = Temp::new("foreign");
    let path = t.install(Client::Cursor);
    let mine = r#"{"mcpServers": {"gety": {"url": "http://example/mcp"}}}"#;
    std::fs::write(&path, mine).unwrap();
    assert_eq!(status(Client::Cursor, &t.dirs()), Status::Foreign);
    assert!(connect(Client::Cursor, &t.dirs(), &server()).unwrap_err().contains("did not write"));
    assert!(disconnect(Client::Cursor, &t.dirs()).is_err());
    assert_eq!(std::fs::read_to_string(&path).unwrap(), mine);
}

#[test]
fn json_clients_get_their_entry_shapes() {
    let t = Temp::new("shapes");
    for (c, key) in [
        (Client::Cursor, "mcpServers"),
        (Client::VsCode, "servers"),
        (Client::OpenCode, "mcp"),
        (Client::Windsurf, "mcpServers"),
        (Client::Antigravity, "mcpServers"),
        (Client::GeminiCli, "mcpServers"),
        (Client::CopilotCli, "mcpServers"),
    ] {
        let path = t.install(c);
        assert_eq!(status(c, &t.dirs()), Status::NotConnected, "{c:?}");
        connect(c, &t.dirs(), &server()).unwrap();
        assert_eq!(status(c, &t.dirs()), Status::Connected, "{c:?}");
        let e = &json_of(&path)[key]["gety"];
        let url_key = if matches!(c, Client::Windsurf | Client::Antigravity) { "serverUrl" } else { "url" };
        assert_eq!(e[url_key], "http://127.0.0.1:31226/mcp", "{c:?}");
        assert_eq!(e["headers"]["Authorization"], "Bearer gy_mcp_0123", "{c:?}");
        match c {
            Client::VsCode | Client::GeminiCli => assert_eq!(e["type"], "http"),
            Client::CopilotCli => assert_eq!((e["type"].as_str(), e["tools"][0].as_str()), (Some("http"), Some("*"))),
            Client::OpenCode => assert_eq!((e["type"].as_str(), e["oauth"].as_bool(), e["enabled"].as_bool()), (Some("remote"), Some(false), Some(true))),
            _ => assert!(e.get("type").is_none(), "{c:?}"),
        }
        assert_eq!(disconnect(c, &t.dirs()), Ok(true));
    }
}

#[test]
fn vscode_jsonc() {
    let t = Temp::new("vscode");
    let path = t.install(Client::VsCode);
    let jsonc = "\u{feff}// user servers\r\n{\r\n  \"servers\": {\r\n    /* github */ \"github\": {\"type\": \"http\", \"url\": \"https://api.githubcopilot.com/mcp/\",},\r\n  },\r\n  \"inputs\": [],\r\n}\r\n";
    std::fs::write(&path, jsonc).unwrap();
    connect(Client::VsCode, &t.dirs(), &server()).unwrap();
    let text = std::fs::read_to_string(&path).unwrap();
    assert!(text.contains("\r\n"), "line endings kept");
    let v = json_of(&path);
    assert_eq!(v["servers"]["github"]["url"], "https://api.githubcopilot.com/mcp/");
    assert_eq!(v["servers"]["gety"]["type"], "http");
    assert_eq!(v["inputs"], serde_json::json!([]));
}

#[test]
fn unreadable_files_are_not_overwritten() {
    let t = Temp::new("bad");
    let path = t.install(Client::Cursor);
    std::fs::write(&path, "{ not json").unwrap();
    assert!(matches!(status(Client::Cursor, &t.dirs()), Status::Unreadable(_)));
    assert!(connect(Client::Cursor, &t.dirs(), &server()).is_err());
    assert_eq!(std::fs::read_to_string(&path).unwrap(), "{ not json");
    std::fs::write(&path, r#"{"mcpServers": ["x"]}"#).unwrap();
    assert!(connect(Client::Cursor, &t.dirs(), &server()).is_err());
}

#[test]
fn codex_toml_is_edited_line_by_line() {
    let t = Temp::new("codex");
    let c = Client::Codex;
    let path = t.install(c);
    let original = "model = \"o3\" # pinned\n\n[mcp_servers.docs]\nurl = \"https://example/mcp\"\n\n[profiles.fast]\nmodel = \"mini\"\n";
    std::fs::write(&path, original).unwrap();
    assert_eq!(status(c, &t.dirs()), Status::NotConnected);
    connect(c, &t.dirs(), &server()).unwrap();
    let text = std::fs::read_to_string(&path).unwrap();
    assert!(text.starts_with(original), "{text}");
    assert!(text.contains("[mcp_servers.gety]\n# Managed by gety-reimpl"));
    assert!(text.contains("url = \"http://127.0.0.1:31226/mcp\"\nhttp_headers = { Authorization = \"Bearer gy_mcp_0123\" }\n"));
    assert_eq!(status(c, &t.dirs()), Status::Connected);

    // A new key replaces the table in place, other tables after it stay.
    let moved = text.replace("[mcp_servers.gety]", "[profiles.slow]\nmodel = \"big\"\n\n[mcp_servers.gety]");
    let moved = format!("{moved}\n[tui]\nnotifications = true\n");
    std::fs::write(&path, &moved).unwrap();
    let mut s2 = server();
    s2.key = "gy_mcp_new".into();
    connect(c, &t.dirs(), &s2).unwrap();
    let text = std::fs::read_to_string(&path).unwrap();
    assert_eq!(text.matches("[mcp_servers.gety]").count(), 1);
    assert!(text.contains("Bearer gy_mcp_new") && !text.contains("gy_mcp_0123"));
    assert!(text.ends_with("\n[tui]\nnotifications = true\n"), "{text}");

    assert_eq!(disconnect(c, &t.dirs()), Ok(true));
    let text = std::fs::read_to_string(&path).unwrap();
    assert!(!text.contains("gety"), "{text}");
    assert!(text.contains("[mcp_servers.docs]") && text.contains("[tui]"));
    assert_eq!(disconnect(c, &t.dirs()), Ok(false));

    // Without the marker the table is the user's.
    for foreign in ["[mcp_servers.gety]\nurl = \"x\"\n", "[mcp_servers]\ngety = { url = \"x\" }\n", "mcp_servers.gety.url = \"x\"\n", "[mcp_servers.gety.env]\nA = \"1\"\n"] {
        std::fs::write(&path, foreign).unwrap();
        assert_eq!(status(c, &t.dirs()), Status::Foreign, "{foreign}");
        assert!(connect(c, &t.dirs(), &server()).is_err(), "{foreign}");
        assert!(disconnect(c, &t.dirs()).is_err(), "{foreign}");
        assert_eq!(std::fs::read_to_string(&path).unwrap(), foreign);
    }
    // CRLF files stay CRLF; a missing file is created.
    std::fs::write(&path, "a = 1\r\n").unwrap();
    connect(c, &t.dirs(), &server()).unwrap();
    let text = std::fs::read_to_string(&path).unwrap();
    assert!(!text.replace("\r\n", "").contains('\n'), "{text:?}");
    std::fs::remove_file(&path).unwrap();
    connect(c, &t.dirs(), &server()).unwrap();
    assert!(std::fs::read_to_string(&path).unwrap().starts_with("[mcp_servers.gety]"));
}

#[test]
fn lm_studio_gets_a_link() {
    let t = Temp::new("lm");
    let Outcome::OpenLink(link) = connect(Client::LmStudio, &t.dirs(), &server()).unwrap() else { panic!() };
    let b64 = link.strip_prefix("lmstudio://add_mcp?name=gety&config=").unwrap();
    assert_eq!(status(Client::LmStudio, &t.dirs()), Status::ByLink);
    // Decode and check the embedded entry.
    let val = |c: u8| b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/".iter().position(|&x| x == c).unwrap() as u32;
    let mut bytes = Vec::new();
    for ch in b64.as_bytes().chunks(4) {
        let n = ch.iter().take_while(|&&c| c != b'=').fold(0u32, |n, &c| (n << 6) | val(c)) << (6 * ch.iter().filter(|&&c| c == b'=').count());
        let keep = 3 - ch.iter().filter(|&&c| c == b'=').count();
        bytes.extend_from_slice(&n.to_be_bytes()[1..1 + keep]);
    }
    let v: serde_json::Value = serde_json::from_slice(&bytes).unwrap();
    assert_eq!(v["url"], "http://127.0.0.1:31226/mcp");
    assert_eq!(v["headers"]["Authorization"], "Bearer gy_mcp_0123");
    assert!(v.get(MARKER_KEY).is_none());
}

#[test]
fn json_round_trip() {
    let src = r#"{"a": "q\"\\\n\u00e9\ud83d\ude00", "b": [], "c": {}, "d": -0.5e-3, "e": [{"x": null}]}"#;
    let v = parse(src).unwrap();
    assert_eq!(v.get("a").and_then(Json::as_str), Some("q\"\\\né😀"));
    let again = parse(&v.pretty(false)).unwrap();
    assert_eq!(again, v);
    let sj: serde_json::Value = serde_json::from_str(&v.pretty(false)).unwrap();
    assert_eq!(sj, serde_json::from_str::<serde_json::Value>(src).unwrap());
    for bad in ["", "{", "[1,,]", "{\"a\" 1}", "tru", "\"x", "{} x", "/* x"] {
        assert!(parse(bad).is_err(), "{bad}");
    }
    assert!(parse(&"[".repeat(300)).is_err());
}
