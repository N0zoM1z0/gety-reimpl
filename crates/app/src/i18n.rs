//! The UI's strings in English and Simplified Chinese.
//!
//! Every text the app shows comes from the table below, keyed by [`S`]:
//! each entry carries both languages, so a missing translation does not
//! compile. Patterns take positional arguments `{0}`, `{1}`, … ([`tf`]).
//! The language is process-wide ([`set`] / [`current`]): the setting
//! `general.language` (`auto`, `en`, `zh-CN`) picked at startup and when it
//! changes; `auto` (or empty) follows the user's Windows display language.
//! Windows read the language when they draw or open, so a change shows in
//! the search window's next paint and in windows opened afterwards.

#![cfg_attr(not(windows), allow(dead_code))] // used by the Windows UI modules

use std::fmt::Display;
use std::sync::atomic::{AtomicU8, Ordering};

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum Lang {
    #[default]
    En,
    ZhCn,
}

/// The values `general.language` accepts.
pub const SETTING_VALUES: [&str; 3] = ["auto", "en", "zh-CN"];

impl Lang {
    #[cfg(test)]
    pub const ALL: [Lang; 2] = [Lang::En, Lang::ZhCn];

    /// The setting value naming this language.
    #[cfg(test)]
    pub fn code(self) -> &'static str {
        match self {
            Lang::En => "en",
            Lang::ZhCn => "zh-CN",
        }
    }

    /// The language of a Windows `LANGID`: any Chinese → Simplified
    /// Chinese (the only Chinese table we have), everything else English.
    pub fn from_langid(id: u16) -> Lang {
        const LANG_CHINESE: u16 = 0x04;
        if id & 0x3FF == LANG_CHINESE { Lang::ZhCn } else { Lang::En }
    }

    /// The language a setting value asks for; `auto`, an empty or an
    /// unknown value follow `ui_langid` (the user's display language).
    pub fn resolve(setting: &str, ui_langid: u16) -> Lang {
        let s = setting.trim();
        if s.eq_ignore_ascii_case("en") || s.to_ascii_lowercase().starts_with("en-") {
            Lang::En
        } else if s.eq_ignore_ascii_case("zh-CN") || s.eq_ignore_ascii_case("zh") || s.eq_ignore_ascii_case("zh-Hans") {
            Lang::ZhCn
        } else {
            Lang::from_langid(ui_langid)
        }
    }
}

static CURRENT: AtomicU8 = AtomicU8::new(0);

/// Switch the process's UI language.
pub fn set(l: Lang) {
    CURRENT.store(l as u8, Ordering::SeqCst);
}

pub fn current() -> Lang {
    if CURRENT.load(Ordering::SeqCst) == Lang::ZhCn as u8 { Lang::ZhCn } else { Lang::En }
}

/// The text of `s` in the current language.
pub fn t(s: S) -> &'static str {
    s.get(current())
}

/// `s` in the current language with `{0}`, `{1}`, … replaced by `args`.
pub fn tf(s: S, args: &[&dyn Display]) -> String {
    format_with(t(s), args)
}

/// Replace `{n}` (one digit) by `args[n]`; other braces stay as they are.
pub fn format_with(pattern: &str, args: &[&dyn Display]) -> String {
    let mut out = String::with_capacity(pattern.len() + 16);
    let mut rest = pattern;
    while let Some(i) = rest.find('{') {
        out.push_str(&rest[..i]);
        let tail = &rest[i..];
        let b = tail.as_bytes();
        if b.len() >= 3 && b[1].is_ascii_digit() && b[2] == b'}' {
            match args.get((b[1] - b'0') as usize) {
                Some(a) => out.push_str(&a.to_string()),
                None => out.push_str(&tail[..3]),
            }
            rest = &tail[3..];
        } else {
            out.push('{');
            rest = &tail[1..];
        }
    }
    out.push_str(rest);
    out
}

/// What a data-sharing request asks for, in the current language: the
/// host describes it in English (`search results for "q"`, `the content of
/// document d`).
pub fn sharing_what(what: &str) -> String {
    if let Some(q) = what.strip_prefix("search results for \"").and_then(|r| r.strip_suffix('"')) {
        return tf(S::ShareSearch, &[&q]);
    }
    if let Some(d) = what.strip_prefix("the content of document ") {
        return tf(S::ShareDoc, &[&d]);
    }
    what.to_string()
}

macro_rules! strings {
    ($($id:ident => $en:literal, $zh:literal;)*) => {
        /// A UI string id.
        #[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
        pub enum S { $($id,)* }

        impl S {
            #[cfg(test)]
            pub const ALL: &'static [S] = &[$(S::$id,)*];

            /// The id's name (for tests).
            #[cfg(test)]
            pub fn key(self) -> &'static str {
                match self { $(S::$id => stringify!($id),)* }
            }

            /// The text in `lang`.
            pub fn get(self, lang: Lang) -> &'static str {
                let (en, zh) = match self { $(S::$id => ($en, $zh),)* };
                match lang {
                    Lang::En => en,
                    Lang::ZhCn => zh,
                }
            }
        }
    };
}

strings! {
    // ---- result badges, notices, filters
    BadgeTitle => "Title", "标题";
    BadgeContent => "Content", "内容";
    BadgeSemantic => "Semantic", "语义";
    NoticeSemanticNotReady => "Semantic search is not ready yet: showing title and full-text matches.", "语义搜索尚未就绪：仅显示标题和全文匹配的结果。";
    TypeAll => "All types", "所有类型";
    TypeDocuments => "Documents", "文档";
    TypePdf => "PDF", "PDF";
    TypeWord => "Word", "Word";
    TypeExcel => "Excel", "Excel";
    TypePowerPoint => "PowerPoint", "PowerPoint";
    TypeMarkdown => "Markdown", "Markdown";
    TypeText => "Text", "文本";
    TypeImages => "Images", "图片";
    TypeImage => "Image", "图片";
    TypeFolder => "Folder", "文件夹";
    TypeFile => "File", "文件";
    TypeExtFile => "{0} file", "{0} 文件";
    TimeAny => "Any time", "任意时间";
    TimeWeek => "Past 7 days", "最近 7 天";
    TimeMonth => "Past 30 days", "最近 30 天";
    TimeYear => "This year", "今年";
    AllSources => "All sources", "所有来源";

    // ---- times and sizes
    JustNow => "just now", "刚刚";
    MinutesAgo => "{0} min ago", "{0} 分钟前";
    HoursAgo => "{0} h ago", "{0} 小时前";
    Yesterday => "yesterday", "昨天";
    DaysAgo => "{0} days ago", "{0} 天前";
    // {0} month abbreviation, {1} month number, {2} day.
    MonthDay => "{0} {2}", "{1}月{2}日";
    Updated => "Updated {0}", "更新于 {0}";

    // ---- status line
    StatusStarting => "Starting…", "正在启动…";
    StatusDocs => "{0} documents indexed", "已索引 {0} 个文档";
    StatusPaused => "Indexing paused", "索引已暂停";
    StatusPending => "{0} pending", "{0} 个待处理";
    StatusSemantic => "semantic {0}/{1}", "语义 {0}/{1}";
    StatusFailed => "{0} failed", "{0} 个失败";
    StatusOneError => "1 error", "1 个错误";
    StatusErrors => "{0} errors", "{0} 个错误";

    // ---- search window
    Hints => "↑↓ Select   Enter Open   Ctrl+Enter Show in folder   Ctrl+P Preview   Esc Close",
             "↑↓ 选择   Enter 打开   Ctrl+Enter 在文件夹中显示   Ctrl+P 预览   Esc 关闭";
    QueryCue => "Search documents by name, content or meaning…", "按名称、内容或含义搜索文档…";
    Searching => "Searching…", "正在搜索…";
    NoResults => "No results", "无结果";
    OneResult => "1 result · {0} ms", "1 个结果 · {0} 毫秒";
    Results => "{0} results · {1} ms", "{0} 个结果 · {1} 毫秒";
    OpeningIndex => "Opening the index", "正在打开索引";
    SearchFailed => "Search failed", "搜索失败";
    SearchYourDocs => "Search your documents", "搜索你的文档";
    AddFolderHint => "Add a folder in Settings or from the tray menu to start indexing.", "在设置或托盘菜单中添加文件夹即可开始索引。";
    StatusWays => "{0} · by name, content or meaning", "{0} · 按名称、内容或含义";
    NothingMatches => "Nothing matches \u{201C}{0}\u{201D} with the current filters.", "当前筛选条件下没有与\u{201C}{0}\u{201D}匹配的内容。";
    Open => "Open", "打开";
    ShowInFolder => "Show in folder", "在文件夹中显示";
    CopyPath => "Copy path", "复制路径";
    CopyFile => "Copy file", "复制文件";
    Preview => "Preview", "预览";
    SystemPreview => "System preview", "系统预览";
    BtnSystemPreview => "System preview (F3)", "系统预览 (F3)";
    BtnTextPreview => "Text preview (F3)", "文本预览 (F3)";

    // ---- preview pane
    SelectToPreview => "Select a result to preview it", "选择一个结果即可预览";
    LoadingPreview => "Loading preview…", "正在加载预览…";
    CannotShow => "Cannot show this document: {0}", "无法显示此文档：{0}";
    OwnText => "Showing the file's own text (no extracted text in the index yet).", "显示的是文件本身的文本（索引中尚无提取的文本）。";
    NoTextPending => "No preview: Its text has not been extracted yet.", "无法预览：尚未提取其文本。";
    NoTextFailed => "No preview: Its text could not be extracted.", "无法预览：无法提取其文本。";
    NoTextNone => "No preview: There is no extracted text for this document.", "无法预览：此文档没有提取的文本。";
    ImageNoText => "No text has been recognised in this image yet.", "尚未识别出此图片中的文字。";
    ImageUndecodable => "Cannot decode this image: {0}", "无法解码此图片：{0}";
    LongDocument => "Showing characters {0}–{1} of {2} (a long document).", "显示第 {0}–{1} 个字符，共 {2} 个（长文档）。";
    SysPreviewLoading => "Loading the system preview…", "正在加载系统预览…";
    SysPreviewNone => "No system preview is registered for .{0} files.", "没有为 .{0} 文件注册系统预览程序。";
    SysPreviewFailed => "The system preview failed: {0}", "系统预览失败：{0}";

    // ---- tray
    TrayOpen => "Open search", "打开搜索";
    TrayPause => "Pause indexing", "暂停索引";
    TrayResume => "Resume indexing", "恢复索引";
    TrayAddFolder => "Add folder…", "添加文件夹…";
    TrayWizard => "Choose what to index…", "选择要索引的内容…";
    TraySettings => "Settings…", "设置…";
    TrayDataFolder => "Open data folder", "打开数据文件夹";
    TrayQuit => "Quit gety-reimpl", "退出 gety-reimpl";
    PickFolderTitle => "Add a folder to search", "添加要搜索的文件夹";

    // ---- app-level messages
    CannotAddFolder => "Cannot add the folder: {0}", "无法添加文件夹：{0}";
    CannotStartHost => "gety-reimpl cannot start its host:\n\n{0}\n\nIs `gy serve` already running on this profile?",
                       "gety-reimpl 无法启动其主机：\n\n{0}\n\n是否已有 `gy serve` 在此配置文件上运行？";
    OperationFailed => "the operation failed", "操作失败";
    HotkeyInvalid => "\u{201C}{0}\u{201D} is not a hotkey (examples: Alt+Space, Ctrl+Shift+F)", "\u{201C}{0}\u{201D}不是有效的快捷键（例如 Alt+Space、Ctrl+Shift+F）";
    HotkeyTaken => "{0} is taken by another program ({1})", "{0} 已被其他程序占用（{1}）";

    // ---- data-sharing prompt
    ShareTitle => "gety-reimpl \u{2014} data sharing", "gety-reimpl \u{2014} 数据共享";
    ShareAsk => "The client \u{201C}{0}\u{201D} asks for {1}.\n\nShare it?", "客户端\u{201C}{0}\u{201D}请求获取{1}。\n\n是否共享？";
    ShareSearch => "search results for \u{201C}{0}\u{201D}", "\u{201C}{0}\u{201D}的搜索结果";
    ShareDoc => "the content of document {0}", "文档 {0} 的内容";

    // ---- settings window
    SettingsTitle => "gety-reimpl settings", "gety-reimpl 设置";
    CannotOpenSettings => "Cannot open the settings: {0}", "无法打开设置：{0}";
    SecSources => "Sources", "来源";
    SecIndexing => "Indexing", "索引";
    SecGeneral => "General", "常规";
    SecKeys => "API and MCP keys", "API 和 MCP 密钥";
    SecConnect => "Connect AI apps", "连接 AI 应用";
    ColName => "Name", "名称";
    ColFolder => "Folder", "文件夹";
    ColDocuments => "Documents", "文档数";
    ColKind => "Kind", "类型";
    ColKey => "Key", "密钥";
    ColCreated => "Created", "创建时间";
    ColLocation => "Location", "位置";
    BtnAddFolder => "Add folder…", "添加文件夹…";
    BtnRemove => "Remove", "移除";
    BtnRebuild => "Rebuild", "重建";
    BtnApply => "Apply", "应用";
    BtnRemoveKey => "Remove key", "移除密钥";
    BtnCreateMcp => "Create MCP key", "创建 MCP 密钥";
    BtnCreateApi => "Create API key", "创建 API 密钥";
    BtnCopy => "Copy", "复制";
    BtnConnect => "Connect", "连接";
    BtnDataFolder => "Open data folder", "打开数据文件夹";
    BtnClose => "Close", "关闭";
    ChkOcr => "Recognise text in images and scanned pages (OCR)", "识别图片和扫描页面中的文字 (OCR)";
    ChkSemantic => "Semantic search (find documents by meaning)", "语义搜索（按含义查找文档）";
    ChkPause => "Pause indexing", "暂停索引";
    LblHotkey => "Hotkey:", "快捷键：";
    LblClick => "Clicking a result title:", "点击结果标题时：";
    LblLanguage => "Language:", "语言：";
    LblSharing => "Data sharing:", "数据共享：";
    LblKeyName => "Name:", "名称：";
    LblNewKey => "New key (shown once):", "新密钥（只显示一次）：";
    ClickPreview => "Show the preview", "显示预览";
    ClickOpen => "Open the file", "打开文件";
    LangAuto => "Automatic (Windows display language)", "自动（跟随 Windows 显示语言）";
    LangEnglish => "English", "English";
    LangChinese => "简体中文", "简体中文";
    ShareAlways => "Always allow", "始终允许";
    ShareAskEveryTime => "Ask every time", "每次询问";
    HotkeySelftest => "not registered (self-test)", "未注册（自检）";
    HotkeyActive => "active", "已生效";
    HotkeyNotAKey => "not a hotkey (try Alt+Space)", "不是有效的快捷键（例如 Alt+Space）";
    HotkeySavedSelftest => "saved (not registered in self-test)", "已保存（自检中未注册）";
    Endpoint => "Endpoint: {0}   MCP: {1}", "地址：{0}   MCP：{1}";
    MsgAdding => "Adding the folder…", "正在添加文件夹…";
    MsgNotAdded => "Not added: {0}", "未添加：{0}";
    MsgAdded => "Added source {0}; indexing in the background.", "已添加来源 {0}，正在后台索引。";
    MsgSelectSource => "Select a source first.", "请先选择一个来源。";
    MsgConfirmRemove => "Remove \u{201C}{0}\u{201D} from the index? The files stay on disk.", "从索引中移除\u{201C}{0}\u{201D}？文件仍保留在磁盘上。";
    MsgRemoved => "Removed {0}.", "已移除 {0}。";
    MsgRebuilding => "Rebuilding {0}…", "正在重建 {0}…";
    MsgRebuilt => "Rebuilt {0}.", "已重建 {0}。";
    MsgSaved => "Saved: {0} = {1}", "已保存：{0} = {1}";
    MsgPaused => "Indexing paused.", "索引已暂停。";
    MsgResumed => "Indexing resumed.", "索引已恢复。";
    MsgHotkeySet => "Hotkey set to {0}.", "快捷键已设为 {0}。";
    MsgFailed => "Failed: {0}", "失败：{0}";
    MsgClickSet => "Clicking a result title: {0}.", "点击结果标题时：{0}。";
    MsgLanguageSet => "Language: {0}.", "语言：{0}。";
    MsgSharingSet => "Data sharing with API and MCP clients: {0}.", "与 API 和 MCP 客户端的数据共享：{0}。";
    MsgKeyCreated => "Key created. Copy it now: it is shown only once.", "密钥已创建。请立即复制：它只显示这一次。";
    MsgSelectKey => "Select a key first.", "请先选择一个密钥。";
    MsgKeyRemoved => "Removed the {0} key \u{201C}{1}\u{201D}.", "已移除 {0} 密钥\u{201C}{1}\u{201D}。";
    MsgKeyCopied => "Key copied to the clipboard.", "密钥已复制到剪贴板。";
    MsgConnecting => "Connecting {0}…", "正在连接 {0}…";
    MsgAppMissing => "{0} is not installed", "{0} 未安装";
    MsgForeignEntry => "{0} already has a \u{201C}gety\u{201D} server that gety-reimpl did not write", "{0} 已有一个并非由 gety-reimpl 写入的\u{201C}gety\u{201D}服务器";
    MsgCannotRead => "cannot read {0}: {1}", "无法读取 {0}：{1}";
    MsgGyMissing => "{0} is missing (Claude Desktop starts it as the MCP bridge)", "缺少 {0}（Claude Desktop 需要用它作为 MCP 桥接）";
    MsgConnected => "{0} connected (key \u{201C}{1}\u{201D}). Restart it to load the gety server.", "{0} 已连接（密钥\u{201C}{1}\u{201D}）。重启它以加载 gety 服务器。";
    MsgNotConnected => "Not connected: {0}", "未连接：{0}";
    MsgServerRemoved => "Removed the gety server from {0}.", "已从 {0} 移除 gety 服务器。";
    MsgNoServer => "{0} had no gety server.", "{0} 没有 gety 服务器。";
    MsgNotRemoved => "Not removed: {0}", "未移除：{0}";
    ClientMissing => "not installed", "未安装";
    ClientNotConnected => "not connected", "未连接";
    ClientConnected => "connected", "已连接";
    ClientForeign => "has a \u{201C}gety\u{201D} entry not written by gety-reimpl (left alone)", "已有并非由 gety-reimpl 写入的\u{201C}gety\u{201D}条目（保持不变）";
    ClientUnreadable => "configuration unreadable: {0}", "配置无法读取：{0}";
    ClientByLink => "added through a link the app opens", "通过应用打开的链接添加";
    MsgLinkOpened => "Opened {0}'s import link; confirm the gety server there.", "已打开 {0} 的导入链接；请在其中确认 gety 服务器。";
    MsgSelectApp => "Select an app first.", "请先选择一个应用。";
    ColApp => "App", "应用";
    ColState => "State", "状态";

    // ---- scope wizard
    WizardTitle => "gety-reimpl \u{2014} choose what to index", "gety-reimpl \u{2014} 选择要索引的内容";
    WizardHeading => "Choose what to index", "选择要索引的内容";
    WizardIntro => "gety-reimpl finds documents in the places you pick, by name, content and meaning. Everything stays on this computer; you can change the places later in Settings.",
                   "gety-reimpl 会在你选择的位置按名称、内容和含义查找文档。所有数据都保留在这台电脑上；之后可以在设置中更改这些位置。";
    WizardFolders => "Folders", "文件夹";
    WizardDrives => "Whole drives (everything on the drive; the first indexing takes longer)", "整个驱动器（驱动器上的所有内容；首次索引耗时更长）";
    WizardSkip => "Skip", "跳过";
    WizardIndex => "Index", "开始索引";
    WizardNothing => "Nothing is selected: tick at least one place, or choose Skip.", "未选择任何位置：请至少勾选一个，或选择\u{201C}跳过\u{201D}。";
    WizardAdding => "Adding {0} of {1}…", "正在添加第 {0} 个，共 {1} 个…";
    WizardSomeFailed => "Added {0} of {1}. {2}", "已添加 {0} 个，共 {1} 个。{2}";
    WizardListed => "{0} is already in the list.", "{0} 已在列表中。";
    WizardAlreadyIndexed => "already indexed", "已索引";
    KnownDocuments => "Documents", "文档";
    KnownDesktop => "Desktop", "桌面";
    KnownDownloads => "Downloads", "下载";
    KnownPictures => "Pictures", "图片";
    DriveLocal => "Local disk", "本地磁盘";
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::HashSet;

    /// The placeholders (`{n}`) a pattern uses, sorted and deduplicated.
    fn placeholders(pattern: &str) -> Vec<u8> {
        let b = pattern.as_bytes();
        let mut out: Vec<u8> = b.windows(3).filter(|w| w[0] == b'{' && w[1].is_ascii_digit() && w[2] == b'}').map(|w| w[1] - b'0').collect();
        out.sort_unstable();
        out.dedup();
        out
    }

    /// Entries whose languages use different placeholders on purpose.
    const PLACEHOLDER_EXCEPTIONS: &[S] = &[S::MonthDay];

    #[test]
    fn every_id_has_both_languages() {
        assert!(S::ALL.len() > 100);
        let mut keys = HashSet::new();
        for &s in S::ALL {
            assert!(keys.insert(s.key()), "duplicate id {}", s.key());
            for l in Lang::ALL {
                let text = s.get(l);
                assert!(!text.trim().is_empty(), "{} has no {:?} text", s.key(), l);
                assert_eq!(text, text.trim(), "{} ({:?}) has stray spaces", s.key(), l);
            }
            if !PLACEHOLDER_EXCEPTIONS.contains(&s) {
                assert_eq!(placeholders(s.get(Lang::En)), placeholders(s.get(Lang::ZhCn)), "{}: the languages use different arguments", s.key());
            }
        }
    }

    #[test]
    fn chinese_is_translated() {
        // Brand and format names may stay the same; real sentences may not.
        let same: Vec<&str> = S::ALL.iter().filter(|s| s.get(Lang::En) == s.get(Lang::ZhCn)).map(|s| s.key()).collect();
        let allowed = ["TypePdf", "TypeWord", "TypeExcel", "TypePowerPoint", "TypeMarkdown", "LangEnglish", "LangChinese"];
        assert!(same.iter().all(|k| allowed.contains(k)), "untranslated: {same:?}");
        let has_cjk = |t: &str| t.chars().any(|c| ('\u{4E00}'..='\u{9FFF}').contains(&c));
        for &s in S::ALL {
            if !allowed.contains(&s.key()) {
                assert!(has_cjk(s.get(Lang::ZhCn)), "{} is not Chinese", s.key());
            }
        }
    }

    #[test]
    fn formats_and_placeholders() {
        assert_eq!(format_with("{0} of {1}", &[&3, &"ten"]), "3 of ten");
        assert_eq!(format_with("{1}月{2}日", &[&"Mar", &3, &4]), "3月4日");
        assert_eq!(format_with("{0} and {5} {x} {", &[&1]), "1 and {5} {x} {");
        assert_eq!(placeholders("{2} a {0} {0}"), vec![0, 2]);
        assert_eq!(S::Results.get(Lang::En), "{0} results · {1} ms");
        assert_eq!(format_with(S::Results.get(Lang::ZhCn), &[&"1,234", &12]), "1,234 个结果 · 12 毫秒");
    }

    #[test]
    fn languages_resolve() {
        let zh_cn = 0x0804;
        let zh_tw = 0x0404;
        let en_us = 0x0409;
        let de = 0x0407;
        assert_eq!(Lang::resolve("en", zh_cn), Lang::En);
        assert_eq!(Lang::resolve("zh-CN", en_us), Lang::ZhCn);
        assert_eq!(Lang::resolve("zh-cn", en_us), Lang::ZhCn);
        assert_eq!(Lang::resolve("auto", zh_cn), Lang::ZhCn);
        assert_eq!(Lang::resolve("auto", zh_tw), Lang::ZhCn);
        assert_eq!(Lang::resolve("", en_us), Lang::En);
        assert_eq!(Lang::resolve("auto", de), Lang::En);
        assert_eq!(Lang::resolve("fr", zh_cn), Lang::ZhCn); // unknown → automatic
        for v in SETTING_VALUES {
            let _ = Lang::resolve(v, en_us);
        }
        for l in Lang::ALL {
            assert_eq!(Lang::resolve(l.code(), de), l);
        }
    }

    #[test]
    fn sharing_requests_are_described() {
        // The global language is English in tests (nothing sets it).
        assert_eq!(sharing_what("search results for \"budget\""), "search results for \u{201C}budget\u{201D}");
        assert_eq!(sharing_what("the content of document 1a2b"), "the content of document 1a2b");
        assert_eq!(sharing_what("something else"), "something else");
        assert_eq!(format_with(S::ShareSearch.get(Lang::ZhCn), &[&"预算"]), "\u{201C}预算\u{201D}的搜索结果");
    }
}
