//! Tests for the block viewer and transcript dispatchers.

use super::*;

fn make_test_png(width: u32, height: u32) -> Vec<u8> {
    use image::{ImageBuffer, Rgba};
    let img: ImageBuffer<Rgba<u8>, Vec<u8>> =
        ImageBuffer::from_pixel(width, height, Rgba([128, 64, 32, 255]));
    let mut buf = Vec::new();
    img.write_to(&mut std::io::Cursor::new(&mut buf), image::ImageFormat::Png)
        .unwrap();
    buf
}

fn make_test_jpeg(width: u32, height: u32) -> Vec<u8> {
    use image::{ImageBuffer, Rgb};
    let img: ImageBuffer<Rgb<u8>, Vec<u8>> =
        ImageBuffer::from_pixel(width, height, Rgb([128, 64, 32]));
    let mut buf = Vec::new();
    img.write_to(
        &mut std::io::Cursor::new(&mut buf),
        image::ImageFormat::Jpeg,
    )
    .unwrap();
    buf
}

#[test]
fn open_block_viewer_on_group_header_toggles_group() {
    let mut app = test_app_with_agent();
    let id = AgentId(0);
    {
        let agent = app.agents.get_mut(&id).unwrap();
        let mut appearance = crate::appearance::AppearanceConfig::default();
        appearance.scrollback.display.group_max_visible = 3;
        agent.scrollback.set_appearance(appearance);
        for i in 0..6 {
            agent
                .scrollback
                .push_block(crate::scrollback::block::RenderBlock::tool_call(
                    format!("Tool{i}"),
                    "info",
                    true,
                ));
        }
        agent.scrollback.prepare_layout(80, 40);
        agent.scrollback.set_selected(Some(0));
        assert!(agent.scrollback.is_selected_group_header());
    }

    // Enter on the "N more" header expands the group instead of opening
    // the hidden first entry in the block viewer.
    dispatch(Action::OpenBlockViewer, &mut app);
    {
        let agent = app.agents.get_mut(&id).unwrap();
        assert!(
            agent.block_viewer.is_none(),
            "viewer must not open on a group header"
        );
        assert_eq!(
            agent.scrollback.selected(),
            None,
            "expanding a group clears the selection"
        );
        agent.scrollback.prepare_layout(80, 40);
        agent.scrollback.set_selected(Some(0));
        assert_eq!(
            agent.scrollback.selected_group_header_fold_label(),
            Some("collapse"),
            "entry 0 should now be the expanded group's collapse header"
        );
    }

    // Enter on the collapse header collapses the group back.
    dispatch(Action::OpenBlockViewer, &mut app);
    {
        let agent = app.agents.get_mut(&id).unwrap();
        assert!(agent.block_viewer.is_none());
        agent.scrollback.prepare_layout(80, 40);
        assert_eq!(
            agent.scrollback.selected_group_header_fold_label(),
            Some("expand"),
            "group should be truncated again ('N more' header)"
        );
    }
}

#[test]
fn open_block_viewer_opens_grep_search_block() {
    use crate::scrollback::blocks::{SearchFileMatch, SearchLineMatch};

    let mut app = test_app_with_agent();
    let id = AgentId(0);
    let agent = app.agents.get_mut(&id).unwrap();
    agent.scrollback.push_block(RenderBlock::search(
        "fn main",
        1,
        vec![SearchFileMatch {
            path: "src/main.rs".into(),
            matches: vec![SearchLineMatch {
                line_number: 1,
                content: "fn main() {}".into(),
            }],
        }],
    ));
    agent.scrollback.set_selected(Some(0));

    let entry = agent.scrollback.entry(0).unwrap();
    assert!(entry.block.has_normal_fullscreen_viewer());

    let effects = dispatch(Action::OpenBlockViewer, &mut app);
    assert!(effects.is_empty());
    let agent = app.agents.get(&id).unwrap();
    assert!(agent.block_viewer.is_some());
    assert_eq!(
        agent.block_viewer.as_ref().unwrap().kind,
        crate::views::block_viewer::ViewerKind::Grep
    );
}

#[test]
fn open_block_viewer_opens_list_dir_block() {
    let mut app = test_app_with_agent();
    let id = AgentId(0);
    let agent = app.agents.get_mut(&id).unwrap();
    agent
        .scrollback
        .push_block(RenderBlock::list_dir_with_output("/tmp", "a.txt\nb.txt"));
    agent.scrollback.set_selected(Some(0));

    let entry = agent.scrollback.entry(0).unwrap();
    assert!(entry.block.has_normal_fullscreen_viewer());

    let effects = dispatch(Action::OpenBlockViewer, &mut app);
    assert!(effects.is_empty());
    let agent = app.agents.get(&id).unwrap();
    assert!(agent.block_viewer.is_some());
    assert_eq!(
        agent.block_viewer.as_ref().unwrap().kind,
        crate::views::block_viewer::ViewerKind::PlainText
    );
}

#[test]
fn open_block_viewer_prefers_markdown_viewer_over_image_refs() {
    use crate::terminal::image::{GraphicsProtocol, set_protocol_for_test};

    let mut app = test_app_with_agent();
    let id = AgentId(0);
    let dir = tempfile::tempdir().unwrap();
    let image_path = dir.path().join("referenced.png");
    std::fs::write(&image_path, make_test_png(20, 10)).unwrap();

    let agent = app.agents.get_mut(&id).unwrap();
    agent
        .scrollback
        .push_block(RenderBlock::agent_message(format!(
            "Here is an image: ![ref]({})",
            image_path.display()
        )));
    agent.scrollback.set_selected(Some(0));

    // Need a graphics protocol so the top-level media guard doesn't
    // short-circuit before reaching the block viewer.
    let _guard = set_protocol_for_test(GraphicsProtocol::Kitty);
    let effects = dispatch(Action::OpenBlockViewer, &mut app);

    assert!(effects.is_empty());
    let agent = app.agents.get(&id).unwrap();
    assert!(agent.block_viewer.is_some());
    assert!(agent.image_viewer.is_none());
}

#[test]
fn open_block_viewer_uses_markdown_viewer_for_agent_message_with_image_ref() {
    use crate::terminal::image::{GraphicsProtocol, set_protocol_for_test};

    let mut app = test_app_with_agent();
    let id = AgentId(0);
    let dir = tempfile::tempdir().unwrap();
    let jpg_path = dir.path().join("generated.jpg");
    std::fs::write(&jpg_path, make_test_jpeg(20, 10)).unwrap();

    let agent = app.agents.get_mut(&id).unwrap();
    agent
        .scrollback
        .push_block(RenderBlock::agent_message(format!(
            "![generated]({})",
            jpg_path.display()
        )));
    agent.scrollback.set_selected(Some(0));

    let _guard = set_protocol_for_test(GraphicsProtocol::Kitty);
    let effects = dispatch(Action::OpenBlockViewer, &mut app);

    assert!(effects.is_empty());
    let agent = app.agents.get(&id).unwrap();
    // Agent messages with image refs now open the normal markdown viewer
    // (inline media rendering moved to the tool call block).
    assert!(agent.block_viewer.is_some());
}

#[test]
fn open_block_viewer_opens_image_only_blocks_natively() {
    use crate::terminal::image::{GraphicsProtocol, set_protocol_for_test};

    let mut app = test_app_with_agent();
    let id = AgentId(0);
    let dir = tempfile::tempdir().unwrap();
    let image_path = dir.path().join("referenced.png");
    std::fs::write(&image_path, make_test_png(20, 10)).unwrap();

    let agent = app.agents.get_mut(&id).unwrap();
    agent
        .scrollback
        .push_block(RenderBlock::ToolCall(ToolCallBlock::Other(
            crate::scrollback::blocks::OtherToolCallBlock::new("image_tool", "saved image")
                .with_output(format!("Saved image: {}", image_path.display())),
        )));
    agent.scrollback.set_selected(Some(0));

    let entry = agent.scrollback.entry(0).unwrap();
    assert!(entry.block.supports_fullscreen());
    assert!(!entry.block.has_normal_fullscreen_viewer());

    // Pretend the host terminal speaks Kitty graphics so the media
    // short-circuit guard (`guard_image_support`) doesn't fire and the
    // dispatch reaches the image branch, which opens the file natively
    // rather than an in-app viewer.
    let _guard = set_protocol_for_test(GraphicsProtocol::Kitty);
    let effects = dispatch(Action::OpenBlockViewer, &mut app);

    // Generated media now opens in the OS-native viewer (fire-and-forget),
    // so neither the in-app block viewer nor image viewer is shown.
    assert!(effects.is_empty());
    let agent = app.agents.get(&id).unwrap();
    assert!(agent.block_viewer.is_none());
    assert!(agent.image_viewer.is_none());
}

fn plugins_list_response() -> xai_hooks_plugins_types::PluginsListResponse {
    use crate::views::extensions_modal::test_plugin_info;
    xai_hooks_plugins_types::PluginsListResponse {
        plugins: vec![
            test_plugin_info(
                "user-tool",
                Some(xai_hooks_plugins_types::PluginOrigin::UserGrok),
            ),
            test_plugin_info(
                "claude-tool",
                Some(xai_hooks_plugins_types::PluginOrigin::UserClaude),
            ),
        ],
    }
}

fn open_plugins_modal(app: &mut AppView, id: AgentId) {
    app.agents.get_mut(&id).unwrap().extensions_modal =
        Some(crate::views::extensions_modal::ExtensionsModalState::new(
            crate::views::extensions_modal::ExtensionsTab::Plugins,
        ));
}

fn deliver_plugins_list(app: &mut AppView, id: AgentId) {
    dispatch(
        Action::TaskComplete(TaskResult::PluginsListLoaded {
            agent_id: id,
            modal_generation: 0,
            result: Ok(plugins_list_response()),
        }),
        app,
    );
}

fn plugins_collapsed_keys(app: &AppView, id: AgentId) -> Vec<String> {
    let modal = app.agents[&id].extensions_modal.as_ref().unwrap();
    let mut keys: Vec<String> = modal.plugins_collapsed_groups.iter().cloned().collect();
    keys.sort();
    keys
}

#[test]
fn plugins_list_loaded_seeds_all_groups_collapsed_on_first_load() {
    use crate::views::extensions_modal::TabDataState;

    let mut app = test_app_with_agent();
    let id = AgentId(0);
    open_plugins_modal(&mut app, id);

    deliver_plugins_list(&mut app, id);

    assert_eq!(
        plugins_collapsed_keys(&app, id),
        vec!["origin:user".to_string(), "origin:user-claude".to_string()]
    );
    let modal = app.agents[&id].extensions_modal.as_ref().unwrap();
    match &modal.plugins_data {
        TabDataState::Loaded(response) => assert_eq!(response.plugins.len(), 2),
        other => panic!("expected Loaded plugins data, got {other:?}"),
    }
}

#[test]
fn plugins_list_delivery_seeds_once_then_always_preserves() {
    use crate::views::extensions_modal::TabDataState;

    let mut app = test_app_with_agent();
    let id = AgentId(0);
    open_plugins_modal(&mut app, id);
    deliver_plugins_list(&mut app, id);

    // User expands a group, then the post-action refetch arrives.
    app.agents
        .get_mut(&id)
        .unwrap()
        .extensions_modal
        .as_mut()
        .unwrap()
        .plugins_collapsed_groups
        .remove("origin:user");
    deliver_plugins_list(&mut app, id);

    assert_eq!(
        plugins_collapsed_keys(&app, id),
        vec!["origin:user-claude".to_string()],
        "post-action refetch must not re-collapse an expanded group"
    );

    // Reload sets Loading, but seeding is once-per-modal: still preserves.
    app.agents
        .get_mut(&id)
        .unwrap()
        .extensions_modal
        .as_mut()
        .unwrap()
        .plugins_data = TabDataState::Loading;
    deliver_plugins_list(&mut app, id);

    assert_eq!(
        plugins_collapsed_keys(&app, id),
        vec!["origin:user-claude".to_string()],
        "reload must not re-collapse groups the user expanded"
    );
}

#[test]
fn open_block_viewer_skips_image_viewer_when_no_graphics() {
    use crate::terminal::image::{GraphicsProtocol, set_protocol_for_test};

    let mut app = test_app_with_agent();
    let id = AgentId(0);
    let dir = tempfile::tempdir().unwrap();
    let image_path = dir.path().join("referenced.png");
    std::fs::write(&image_path, make_test_png(20, 10)).unwrap();

    let agent = app.agents.get_mut(&id).unwrap();
    agent
        .scrollback
        .push_block(RenderBlock::ToolCall(ToolCallBlock::Other(
            crate::scrollback::blocks::OtherToolCallBlock::new("image_tool", "saved image")
                .with_output(format!("Saved image: {}", image_path.display())),
        )));
    agent.scrollback.set_selected(Some(0));

    // Terminal has no inline-image protocol (e.g. Windows / ConPTY).
    // The dispatch should refuse to open the image-viewer modal and
    // surface the situation via a toast instead.
    let _guard = set_protocol_for_test(GraphicsProtocol::None);
    let effects = dispatch(Action::OpenBlockViewer, &mut app);

    assert!(effects.is_empty());
    let agent = app.agents.get(&id).unwrap();
    assert!(agent.block_viewer.is_none());
    assert!(
        agent.image_viewer.is_none(),
        "image_viewer modal should not open on terminals without a graphics protocol"
    );
}

#[test]
fn extensions_modal_parallel_tab_loads_preserve_mcp_pending_action_and_reject_stale_generation() {
    use crate::views::extensions_modal::{ExtensionsTab, TabDataState};

    let mut app = test_app_with_agent();
    let id = AgentId(0);

    // 1. Open ExtensionsModal on MCP Servers tab; capture generation 1.
    let effects1 = dispatch(
        Action::OpenExtensionsModal {
            tab: ExtensionsTab::McpServers,
            trigger: xai_grok_telemetry::events::ExtensionsModalTrigger::SlashCommand,
        },
        &mut app,
    );
    let gen1 = app.agents[&id]
        .extensions_modal
        .as_ref()
        .unwrap()
        .modal_generation;
    assert!(gen1 > 0);
    assert!(effects1.iter().any(|e| matches!(
        e,
        Effect::FetchPluginsList {
            modal_generation,
            ..
        } if *modal_generation == gen1
    )));
    assert!(effects1.iter().any(|e| matches!(
        e,
        Effect::FetchMarketplaceList {
            modal_generation,
            ..
        } if *modal_generation == gen1
    )));

    // 2. User starts toggling an MCP server while initial parallel tab fetches are still in flight.
    {
        let modal = app
            .agents
            .get_mut(&id)
            .unwrap()
            .extensions_modal
            .as_mut()
            .unwrap();
        modal.pending_action = Some("toggling...".into());
        modal.pending_entry_index = Some(0);
    }
    dispatch(
        Action::ToggleMcpServer {
            server_name: "demo".into(),
            enabled: false,
        },
        &mut app,
    );

    // 3. Parallel PluginsListLoaded and MarketplaceListLoaded arrive: they must populate
    // their own tab data WITHOUT clearing the active MCP pending_action lock.
    dispatch(
        Action::TaskComplete(TaskResult::PluginsListLoaded {
            agent_id: id,
            modal_generation: gen1,
            result: Ok(plugins_list_response()),
        }),
        &mut app,
    );
    dispatch(
        Action::TaskComplete(TaskResult::MarketplaceListLoaded {
            agent_id: id,
            modal_generation: gen1,
            result: Ok(xai_hooks_plugins_types::MarketplaceListResponse { sources: vec![] }),
        }),
        &mut app,
    );
    // Even an earlier MCP list fetch arriving before McpToggleDone must NOT unlock pending_action.
    dispatch(
        Action::TaskComplete(TaskResult::McpsListLoaded {
            agent_id: id,
            modal_generation: gen1,
            result: Ok(vec![]),
        }),
        &mut app,
    );
    {
        let modal = app.agents[&id].extensions_modal.as_ref().unwrap();
        assert!(matches!(modal.plugins_data, TabDataState::Loaded(_)));
        assert!(matches!(modal.marketplace_data, TabDataState::Loaded(_)));
        assert_eq!(
            modal.pending_action.as_deref(),
            Some("toggling..."),
            "parallel tab loads must never clear an active MCP mutation lock"
        );
        assert_eq!(modal.pending_entry_index, Some(0));
    }

    // 4. Once McpToggleDone(Ok) completes and its post-toggle McpsListLoaded lands, lock clears.
    let refresh_effects = dispatch(
        Action::TaskComplete(TaskResult::McpToggleDone {
            agent_id: id,
            result: Ok(()),
        }),
        &mut app,
    );
    assert!(
        refresh_effects
            .iter()
            .any(|e| matches!(e, Effect::FetchMcpsList { cache: false, .. }))
    );
    dispatch(
        Action::TaskComplete(TaskResult::McpsListLoaded {
            agent_id: id,
            modal_generation: gen1,
            result: Ok(vec![]),
        }),
        &mut app,
    );
    {
        let modal = app.agents[&id].extensions_modal.as_ref().unwrap();
        assert!(modal.pending_action.is_none());
        assert!(modal.pending_entry_index.is_none());
    }

    // 5. Close and reopen ExtensionsModal -> monotonic gen2 > gen1; stale gen1 callbacks are dropped.
    app.agents.get_mut(&id).unwrap().extensions_modal = None;
    dispatch(
        Action::OpenExtensionsModal {
            tab: ExtensionsTab::Plugins,
            trigger: xai_grok_telemetry::events::ExtensionsModalTrigger::SlashCommand,
        },
        &mut app,
    );
    let gen2 = app.agents[&id]
        .extensions_modal
        .as_ref()
        .unwrap()
        .modal_generation;
    assert!(gen2 > gen1, "modal_generation must never reset on reopen");

    dispatch(
        Action::TaskComplete(TaskResult::PluginsListLoaded {
            agent_id: id,
            modal_generation: gen1,
            result: Ok(plugins_list_response()),
        }),
        &mut app,
    );
    dispatch(
        Action::TaskComplete(TaskResult::McpsListLoaded {
            agent_id: id,
            modal_generation: gen1,
            result: Ok(vec![]),
        }),
        &mut app,
    );
    dispatch(
        Action::TaskComplete(TaskResult::MarketplaceListLoaded {
            agent_id: id,
            modal_generation: gen1,
            result: Ok(xai_hooks_plugins_types::MarketplaceListResponse { sources: vec![] }),
        }),
        &mut app,
    );
    {
        let modal = app.agents[&id].extensions_modal.as_ref().unwrap();
        assert!(
            matches!(modal.plugins_data, TabDataState::Loading),
            "stale gen1 PluginsListLoaded must be rejected by gen2 modal"
        );
        assert!(
            matches!(modal.mcps_data, TabDataState::Loading),
            "stale gen1 McpsListLoaded must be rejected by gen2 modal"
        );
        assert!(
            matches!(modal.marketplace_data, TabDataState::Loading),
            "stale gen1 MarketplaceListLoaded must be rejected by gen2 modal"
        );
    }
}

#[test]
fn pure_dispatch_routes_export_transcript_plan_and_clipboard_via_effects() {
    use crate::app::actions::ClipboardCopyTarget;

    let mut app = test_app_with_agent();
    let id = AgentId(0);
    {
        let agent = app.agents.get_mut(&id).unwrap();
        agent
            .scrollback
            .push_block(RenderBlock::user_prompt("hello"));
        agent
            .scrollback
            .push_block(RenderBlock::agent_message("world"));
        agent.scrollback.set_selected(Some(1));
    }

    // 1. ExportConversation to file must emit Effect without touching disk synchronously.
    let tmp = tempfile::tempdir().unwrap();
    let export_path = tmp.path().join("nested").join("export.md");
    let export_effects = dispatch(
        Action::ExportConversation {
            file_path: Some(export_path.clone()),
        },
        &mut app,
    );
    assert!(
        !export_path.exists() && !export_path.parent().unwrap().exists(),
        "dispatch must not create directories or write files synchronously"
    );
    assert!(matches!(
        export_effects.as_slice(),
        [Effect::ExportConversationToFile {
            agent_id,
            path,
            content,
        }] if *agent_id == id && path == &export_path && content.contains("world")
    ));
    dispatch(
        Action::TaskComplete(TaskResult::ConversationExported {
            agent_id: id,
            path: export_path.clone(),
            result: Ok(()),
        }),
        &mut app,
    );
    assert!(last_system_text(&app, id).contains("Conversation exported to"));

    // 2. ExportConversation to clipboard and CopyBlockContent emit CopyTextToClipboard.
    let clip_export = dispatch(Action::ExportConversation { file_path: None }, &mut app);
    assert!(matches!(
        clip_export.as_slice(),
        [Effect::CopyTextToClipboard {
            target: ClipboardCopyTarget::ExportConversation { agent_id, .. },
            ..
        }] if *agent_id == id
    ));
    let copy_block = dispatch(Action::CopyBlockContent, &mut app);
    assert!(matches!(
        copy_block.as_slice(),
        [Effect::CopyTextToClipboard {
            target: ClipboardCopyTarget::AgentToast { agent_id },
            text,
        }] if *agent_id == id && text.contains("world")
    ));

    // 3. OpenTranscriptPager emits WriteTranscriptTempFile without setting pending_pager_path yet.
    let pager_effects = dispatch(Action::OpenTranscriptPager, &mut app);
    assert!(app.pending_pager_path.is_none());
    assert!(matches!(
        pager_effects.as_slice(),
        [Effect::WriteTranscriptTempFile { agent_id, content }]
            if *agent_id == id && content.contains("hello")
    ));
    let written_path = tmp.path().join("transcript.md");
    dispatch(
        Action::TaskComplete(TaskResult::TranscriptTempFileWritten {
            agent_id: id,
            result: Ok(written_path.clone()),
        }),
        &mut app,
    );
    assert_eq!(app.pending_pager_path.as_ref(), Some(&written_path));

    // 4. ShowPlan with no inline plan body emits LoadPlanPreview instead of reading disk in dispatch.
    let plan_effects = dispatch(Action::ShowPlan, &mut app);
    assert!(app.agents[&id].line_viewer.is_none());
    assert!(matches!(
        plan_effects.as_slice(),
        [Effect::LoadPlanPreview { agent_id, .. }] if *agent_id == id
    ));
    dispatch(
        Action::TaskComplete(TaskResult::PlanPreviewLoaded {
            agent_id: id,
            content: Some("# My Plan\n- step 1".into()),
        }),
        &mut app,
    );
    assert!(app.agents[&id].line_viewer.is_some());

    // 5. ListMissions emits DiscoverMissions off the dispatch thread.
    let mission_effects = dispatch(Action::ListMissions, &mut app);
    assert!(matches!(
        mission_effects.as_slice(),
        [Effect::DiscoverMissions { agent_id }] if *agent_id == id
    ));
}

#[serial_test::serial]
#[test]
fn clipboard_probe_wrap_host_image_request_is_emitted_as_effect_not_direct_stderr() {
    use crate::app::actions::{
        ClipboardPasteContext, ClipboardPasteSource, ClipboardPasteTarget, ClipboardTextRead,
        ProbedAttachment,
    };

    let prev = std::env::var_os("GROK_OSC52_SINK");
    unsafe {
        std::env::set_var("GROK_OSC52_SINK", "1");
    }
    let mut app = test_app_with_agent();
    let id = AgentId(0);
    let effects = dispatch(
        Action::TaskComplete(TaskResult::ClipboardAttachmentProbed {
            ctx: ClipboardPasteContext {
                target: ClipboardPasteTarget::AgentPrompt {
                    agent_id: id,
                    binding_epoch: 0,
                    images_dir: None,
                    feedback_tool_call_id: None,
                },
                source: ClipboardPasteSource::ClipboardKey {
                    text: ClipboardTextRead::Success(None),
                    tip_showing: false,
                },
            },
            image: ProbedAttachment::NoRaster,
            file_urls: None,
        }),
        &mut app,
    );
    unsafe {
        match prev {
            Some(v) => std::env::set_var("GROK_OSC52_SINK", v),
            None => std::env::remove_var("GROK_OSC52_SINK"),
        }
    }

    assert!(
        effects
            .iter()
            .any(|e| matches!(e, Effect::RequestWrapHostClipboardImage { .. })),
        "remote wrap clipboard miss must emit Effect::RequestWrapHostClipboardImage instead of writing OSC directly to stderr, got {effects:?}"
    );
}

#[serial_test::serial(MOUSE_CAPTURE_ENABLED)]
#[test]
fn pure_dispatch_routes_open_url_open_link_and_mouse_capture_via_effects() {
    use crate::app::link_opener::OpenUrlResult;
    use std::sync::atomic::Ordering;

    let mut app = test_app_with_agent();
    let id = AgentId(0);

    // 1. Action::OpenUrl (https://) emits OpenExternalUrl with fallback enabled.
    let url_effects = dispatch(Action::OpenUrl("https://x.ai/docs".into()), &mut app);
    assert!(matches!(
        url_effects.as_slice(),
        [Effect::OpenExternalUrl {
            agent_id: Some(AgentId(0)),
            url,
            fallback_on_unavailable: true,
        }] if url == "https://x.ai/docs"
    ));

    // 2. Action::OpenUrl (file://) emits OpenLocalPath; completion shows toast.
    let file_effects = dispatch(Action::OpenUrl("file:///tmp/demo.txt".into()), &mut app);
    assert!(matches!(
        file_effects.as_slice(),
        [Effect::OpenLocalPath { path }] if path == std::path::Path::new("/tmp/demo.txt")
    ));
    dispatch(
        Action::TaskComplete(TaskResult::LocalPathOpened { opened: true }),
        &mut app,
    );
    assert_eq!(
        app.agents[&id].toast.as_ref().map(|(m, _)| m.as_str()),
        Some("Opening in default app\u{2026}")
    );

    // 3. Action::OpenLink emits OpenExternalUrl / OpenLocalPath without direct I/O.
    let link_effects = dispatch(
        Action::OpenLink(crate::render::osc8::LinkTarget::Url(
            "https://x.ai/pricing".into(),
        )),
        &mut app,
    );
    assert!(matches!(
        link_effects.as_slice(),
        [Effect::OpenExternalUrl {
            agent_id: None,
            url,
            fallback_on_unavailable: false,
        }] if url == "https://x.ai/pricing"
    ));

    // 4. Welcome screen ExternalUrlOpened(BrowserUnavailable) toasts the fallback line.
    app.active_view = crate::app::app_view::ActiveView::Welcome;
    let welcome_effects = dispatch(Action::OpenUrl("https://x.ai/welcome".into()), &mut app);
    assert!(matches!(
        welcome_effects.as_slice(),
        [Effect::OpenExternalUrl {
            agent_id: None,
            url,
            fallback_on_unavailable: true,
        }] if url == "https://x.ai/welcome"
    ));
    dispatch(
        Action::TaskComplete(TaskResult::ExternalUrlOpened {
            agent_id: None,
            url: "https://x.ai/welcome".into(),
            result: OpenUrlResult::BrowserUnavailable,
            copied_fallback: true,
            fallback_on_unavailable: true,
        }),
        &mut app,
    );
    assert!(
        app.welcome_toast
            .as_ref()
            .is_some_and(|(m, _)| m.contains("https://x.ai/welcome")),
        "welcome screen fallback toast must include the URL"
    );

    // 5. ToggleMouseCapture emits Effect::SetMouseCapture instead of writing stderr directly.
    let prev_mouse = crate::app::MOUSE_CAPTURE_ENABLED.swap(true, Ordering::AcqRel);
    let disable_effects = dispatch(Action::ToggleMouseCapture, &mut app);
    assert!(matches!(
        disable_effects.as_slice(),
        [Effect::SetMouseCapture { enable: false }]
    ));
    let enable_effects = dispatch(Action::ToggleMouseCapture, &mut app);
    assert!(matches!(
        enable_effects.as_slice(),
        [Effect::SetMouseCapture { enable: true }]
    ));
    crate::app::MOUSE_CAPTURE_ENABLED.store(prev_mouse, Ordering::Release);
}
