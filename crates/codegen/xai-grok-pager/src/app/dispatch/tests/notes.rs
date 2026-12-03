//! Tests for feedback / remember / btw / recap dispatchers.

use super::*;
use crate::app::dispatch::{recap_unavailable_toast, scrollback_has_user_messages};

fn send_minimal_btw(app: &mut AppView, question: &str) -> uuid::Uuid {
    match dispatch(Action::SendBtw(question.into()), app).as_slice() {
        [
            Effect::SendBtw {
                minimal_request_id: Some(id),
                ..
            },
        ] => *id,
        other => panic!("expected correlated minimal /btw effect, got {other:?}"),
    }
}

fn esc() -> crossterm::event::Event {
    crossterm::event::Event::Key(crossterm::event::KeyEvent::new(
        crossterm::event::KeyCode::Esc,
        crossterm::event::KeyModifiers::NONE,
    ))
}

#[test]
fn recap_unavailable_toast_empty_vs_with_messages() {
    assert_eq!(recap_unavailable_toast(false), "No messages yet");
    assert_eq!(recap_unavailable_toast(true), "Couldn't generate recap");
}

#[test]
fn automatic_recap_waits_until_background_wake_finishes() {
    let mut app = test_app_with_agent();
    app.session_recap_available = true;
    app.agents
        .get_mut(&AgentId(0))
        .unwrap()
        .note_streaming_wake_turn("wake-recap-test");
    let effects = dispatch(Action::SendRecap { auto: true }, &mut app);
    assert!(effects.is_empty());
    assert!(app.agents[&AgentId(0)].pending_recap_entry.is_none());
}

#[test]
fn feedback_attachments_do_not_use_another_providers_services() {
    let mut app = test_app_with_agent();
    app.primary_provider = crate::app::app_view::PrimaryProvider::Codex;
    let image = crate::prompt_images::from_clipboard_data(&crate::clipboard::ImageData {
        data: vec![1, 2, 3],
        mime_type: "image/png".into(),
    });
    let effects = dispatch(
        Action::SendFeedback {
            text: "Feedback with an attachment".into(),
            images: vec![image].into(),
            trace: None,
        },
        &mut app,
    );
    assert!(effects.is_empty());
}

fn feedback_test_png() -> crate::prompt_images::PastedImage {
    let image = image::ImageBuffer::from_pixel(8, 8, image::Rgba([128u8, 64, 32, 255]));
    let mut bytes = std::io::Cursor::new(Vec::new());
    image
        .write_to(&mut bytes, image::ImageFormat::Png)
        .expect("encode PNG");
    crate::prompt_images::from_clipboard_data(&crate::clipboard::ImageData {
        data: bytes.into_inner(),
        mime_type: "image/png".into(),
    })
}

#[test]
fn send_feedback_accepts_image_only_and_rejects_empty_reports() {
    let mut app = test_app_with_agent();
    app.agents
        .get_mut(&AgentId(0))
        .unwrap()
        .prompt
        .set_text("keep this draft");
    let image = feedback_test_png();
    let expected_bytes = image.encoded_bytes.clone().expect("PNG bytes");
    let effects = dispatch(
        Action::SendFeedback {
            text: " \n ".into(),
            images: vec![image].into(),
            trace: None,
        },
        &mut app,
    );
    let [
        Effect::SendFeedback {
            feedback_text,
            images,
            ..
        },
    ] = effects.as_slice()
    else {
        panic!("expected image-only feedback effect: {effects:?}");
    };
    assert!(feedback_text.is_empty());
    assert_eq!(images.len(), 1);
    let (bytes, mime_type) = crate::prompt_images::load_for_send(&images.as_slice()[0])
        .expect("valid feedback image survives send preparation");
    assert_eq!(bytes.as_slice(), expected_bytes.as_ref());
    assert_eq!(mime_type, "image/png");
    assert!(image::load_from_memory(&bytes).is_ok());
    assert_eq!(app.agents[&AgentId(0)].prompt.text(), "keep this draft");

    let effects = dispatch(
        Action::SendFeedback {
            text: " \n ".into(),
            images: Default::default(),
            trace: None,
        },
        &mut app,
    );
    assert!(effects.is_empty());
    assert!(last_system_text(&app, AgentId(0)).contains("Please provide feedback text."));
}

#[test]
fn image_only_feedback_does_not_cross_provider_access_boundaries() {
    use crate::app::app_view::PrimaryProvider;

    for provider in [
        PrimaryProvider::Codex,
        PrimaryProvider::Kimi,
        PrimaryProvider::Fireworks,
        PrimaryProvider::DeepSeek,
        PrimaryProvider::Meta,
        PrimaryProvider::OpenCodeGo,
        PrimaryProvider::Wafer,
        PrimaryProvider::Zai,
        PrimaryProvider::Runinfra,
        PrimaryProvider::Gemini,
        PrimaryProvider::OpenRouter,
    ] {
        let mut app = test_app_with_agent();
        app.primary_provider = provider;
        let effects = dispatch(
            Action::SendFeedback {
                text: String::new(),
                images: vec![feedback_test_png()].into(),
                trace: None,
            },
            &mut app,
        );
        assert!(
            effects.is_empty(),
            "attachment escaped provider gate: {provider:?}"
        );
    }
}

#[test]
fn feedback_pane_submits_image_only_with_original_attachment() {
    use crate::app::app_view::InputOutcome;

    let mut app = app_with_feedback_pane(" \n ");
    let agent = app.agents.get_mut(&AgentId(0)).unwrap();
    let image = feedback_test_png();
    let expected_bytes = image.encoded_bytes.clone().expect("PNG bytes");
    agent
        .prompt
        .insert_image(image)
        .expect("insert live image chip");
    let outcome = agent.submit_question_answers_for_test(false);
    let InputOutcome::Action(Action::SendFeedback {
        text,
        images,
        trace: None,
    }) = outcome
    else {
        panic!("expected image-only feedback action: {outcome:?}");
    };
    assert_eq!(text, "[Image #1]");
    assert_eq!(images.len(), 1);
    assert_eq!(
        images.as_slice()[0].encoded_bytes.as_ref(),
        Some(&expected_bytes)
    );
    assert!(agent.question_view.is_none());
    assert!(agent.prompt.images.is_empty());
    assert_eq!(agent.prompt.text(), "");

    let effects = dispatch(
        Action::SendFeedback {
            text,
            images,
            trace: None,
        },
        &mut app,
    );
    let [Effect::SendFeedback { images, .. }] = effects.as_slice() else {
        panic!("expected feedback effect carrying original attachment: {effects:?}");
    };
    assert_eq!(images.len(), 1);
    let (bytes, mime_type) = crate::prompt_images::load_for_send(&images.as_slice()[0])
        .expect("original image remains sendable after closing feedback");
    assert_eq!(bytes.as_slice(), expected_bytes.as_ref());
    assert_eq!(mime_type, "image/png");
}

#[test]
fn feedback_pane_does_not_submit_after_all_image_chips_are_removed() {
    use crate::app::app_view::InputOutcome;

    let mut app = app_with_feedback_pane(" \n ");
    let agent = app.agents.get_mut(&AgentId(0)).unwrap();
    agent.prompt.images.push(feedback_test_png());
    let outcome = agent.submit_question_answers_for_test(false);
    assert!(matches!(outcome, InputOutcome::Changed));
    assert!(agent.question_view.is_some());
    assert!(agent.prompt.images.is_empty());
}

#[test]
fn manual_recap_with_no_messages_toasts_empty_state_and_skips_request() {
    let mut app = test_app_with_agent();
    app.session_recap_available = true;
    let id = AgentId(0);
    {
        let agent = app.agents.get_mut(&id).unwrap();
        agent.prompt.set_text("/recap");
        assert!(!scrollback_has_user_messages(&agent.scrollback));
    }

    let effects = dispatch(Action::SendRecap { auto: false }, &mut app);

    assert!(
        effects.is_empty(),
        "empty session must not fire x.ai/recap: {effects:?}"
    );
    let agent = app.agents.get(&id).unwrap();
    assert!(agent.pending_recap_entry.is_none(), "no loading spinner");
    assert_eq!(
        agent.toast.as_ref().map(|(s, _)| s.as_str()),
        Some("No messages yet"),
        "empty session should say No messages yet, not Couldn't generate recap"
    );
    assert_eq!(agent.prompt.text(), "", "slash command text is cleared");
}

#[test]
fn manual_recap_with_messages_requests_and_shows_spinner() {
    let mut app = test_app_with_agent();
    app.session_recap_available = true;
    let id = AgentId(0);
    {
        let agent = app.agents.get_mut(&id).unwrap();
        agent
            .scrollback
            .push_block(RenderBlock::user_prompt("hello"));
        assert!(scrollback_has_user_messages(&agent.scrollback));
    }

    let effects = dispatch(Action::SendRecap { auto: false }, &mut app);

    assert!(
        matches!(effects.as_slice(), [Effect::SendRecap { auto: false, .. }]),
        "expected SendRecap effect, got {effects:?}"
    );
    let agent = app.agents.get(&id).unwrap();
    assert!(
        agent.pending_recap_entry.is_some(),
        "manual recap shows a loading spinner when there is something to summarize"
    );
    assert!(agent.toast.is_none());
}

/// Regression: during session/load, scrollback is batched so
/// `turn_count()` stays 0 until `end_batch`, but UserPrompt entries may already
/// be present. Manual `/recap` must still request a recap.
#[test]
fn manual_recap_during_batch_load_with_prompts_still_requests() {
    let mut app = test_app_with_agent();
    app.session_recap_available = true;
    let id = AgentId(0);
    {
        let agent = app.agents.get_mut(&id).unwrap();
        agent.scrollback.begin_batch();
        agent
            .scrollback
            .push_block(RenderBlock::user_prompt("hello from resume"));
        // Batched push defers rebuild_turns — turn index is stale, entries aren't.
        assert_eq!(agent.scrollback.turn_count(), 0);
        assert!(scrollback_has_user_messages(&agent.scrollback));
    }

    let effects = dispatch(Action::SendRecap { auto: false }, &mut app);

    assert!(
        matches!(effects.as_slice(), [Effect::SendRecap { auto: false, .. }]),
        "batched resume with user prompts must still fire x.ai/recap: {effects:?}"
    );
    let agent = app.agents.get(&id).unwrap();
    assert!(agent.pending_recap_entry.is_some());
    assert!(agent.toast.is_none());
    // Clean up batch for the test fixture (not required for the assertion).
    app.agents.get_mut(&id).unwrap().scrollback.end_batch();
}

/// While session replay is still streaming, don't claim "No messages yet" even
/// if scrollback looks empty — history may arrive on the next notification.
#[test]
fn manual_recap_while_loading_replay_still_requests() {
    let mut app = test_app_with_agent();
    app.session_recap_available = true;
    let id = AgentId(0);
    {
        let agent = app.agents.get_mut(&id).unwrap();
        agent.session.loading_replay = true;
        assert!(!scrollback_has_user_messages(&agent.scrollback));
    }

    let effects = dispatch(Action::SendRecap { auto: false }, &mut app);

    assert!(
        matches!(effects.as_slice(), [Effect::SendRecap { auto: false, .. }]),
        "loading_replay must not short-circuit to No messages yet: {effects:?}"
    );
    let agent = app.agents.get(&id).unwrap();
    assert!(agent.pending_recap_entry.is_some());
    assert!(agent.toast.is_none());
}

#[test]
fn recap_request_transport_failure_with_no_turns_uses_empty_toast() {
    let mut app = test_app_with_agent();
    let id = AgentId(0);
    let session_id = app.agents[&id].session.session_id.clone().unwrap();
    {
        let agent = app.agents.get_mut(&id).unwrap();
        let spinner = agent
            .scrollback
            .push(crate::scrollback::entry::ScrollbackEntry::running(
                RenderBlock::session_event(SessionEvent::Recap {
                    summary: String::new(),
                    auto: false,
                }),
            ));
        agent.pending_recap_entry = Some(spinner);
        assert!(!scrollback_has_user_messages(&agent.scrollback));
    }

    dispatch(
        Action::TaskComplete(TaskResult::RecapRequested {
            session_id,
            auto: false,
            error: Some("transport down".into()),
        }),
        &mut app,
    );

    let agent = app.agents.get(&id).unwrap();
    assert!(agent.pending_recap_entry.is_none());
    assert_eq!(
        agent.toast.as_ref().map(|(s, _)| s.as_str()),
        Some("No messages yet")
    );
}

#[test]
fn recap_request_transport_failure_with_turns_uses_generic_toast() {
    let mut app = test_app_with_agent();
    let id = AgentId(0);
    let session_id = app.agents[&id].session.session_id.clone().unwrap();
    {
        let agent = app.agents.get_mut(&id).unwrap();
        agent
            .scrollback
            .push_block(RenderBlock::user_prompt("hello"));
        let spinner = agent
            .scrollback
            .push(crate::scrollback::entry::ScrollbackEntry::running(
                RenderBlock::session_event(SessionEvent::Recap {
                    summary: String::new(),
                    auto: false,
                }),
            ));
        agent.pending_recap_entry = Some(spinner);
        assert!(scrollback_has_user_messages(&agent.scrollback));
    }

    dispatch(
        Action::TaskComplete(TaskResult::RecapRequested {
            session_id,
            auto: false,
            error: Some("transport down".into()),
        }),
        &mut app,
    );

    let agent = app.agents.get(&id).unwrap();
    assert!(agent.pending_recap_entry.is_none());
    assert_eq!(
        agent.toast.as_ref().map(|(s, _)| s.as_str()),
        Some("Couldn't generate recap")
    );
}

#[test]
fn minimal_btw_response_after_esc_is_ignored() {
    let mut app = test_app_with_agent();
    app.screen_mode = crate::app::ScreenMode::Minimal;
    let id = AgentId(0);
    app.agents.get_mut(&id).unwrap().active_pane = crate::app::agent_view::AgentPane::Prompt;
    let request_id = send_minimal_btw(&mut app, "side question");

    let _ = app.handle_input(&esc());
    assert!(app.agents[&id].btw_state.is_none());

    dispatch(
        Action::TaskComplete(TaskResult::BtwResponse {
            skipped_image_numbers: vec![2],
            agent_id: id,
            result: Ok("late".into()),
            minimal_request_id: Some(request_id),
            fullscreen_request_id: None,
        }),
        &mut app,
    );

    assert!(app.agents[&id].btw_state.is_none());
    assert!(
        !has_skipped_image_notice(&app, id),
        "a dismissed side question must not report its images either"
    );
}

/// Whether the agent shows the unreadable-image notice on either surface.
fn has_skipped_image_notice(app: &crate::app::app_view::AppView, id: AgentId) -> bool {
    let agent = &app.agents[&id];
    let in_transcript = agent.scrollback.iter_entries().any(|(_, entry)| {
        matches!(&entry.block, RenderBlock::System(block) if block.text.contains("couldn't be read"))
    });
    in_transcript
        || agent
            .toast
            .as_ref()
            .is_some_and(|(message, _)| message.contains("couldn't be read"))
}

#[test]
fn minimal_done_dismisses_to_exactly_one_btw_block() {
    let mut app = test_app_with_agent();
    app.screen_mode = crate::app::ScreenMode::Minimal;
    let id = AgentId(0);
    app.agents.get_mut(&id).unwrap().active_pane = ActivePane::Prompt;
    let request_id = send_minimal_btw(&mut app, "original question");
    dispatch(
        Action::TaskComplete(TaskResult::BtwResponse {
            skipped_image_numbers: Vec::new(),
            agent_id: id,
            result: Ok("original answer".into()),
            minimal_request_id: Some(request_id),
            fullscreen_request_id: None,
        }),
        &mut app,
    );

    let _ = app.handle_input(&esc());

    let btw_blocks: Vec<_> = app.agents[&id]
        .scrollback
        .iter_entries()
        .filter_map(|(_, entry)| match &entry.block {
            RenderBlock::Btw(block) => Some(block),
            _ => None,
        })
        .collect();
    assert_eq!(btw_blocks.len(), 1);
    assert_eq!(btw_blocks[0].question, "original question");
    assert_eq!(btw_blocks[0].content().text(), "original answer");
}

#[test]
fn minimal_btw_requests_stay_independent_across_two_agents() {
    let mut app = test_app_with_agent();
    app.screen_mode = crate::app::ScreenMode::Minimal;
    let first = AgentId(0);
    let second = AgentId(1);
    insert_placeholder_agent(&mut app, second);

    let first_old = send_minimal_btw(&mut app, "first old");
    let first_current = send_minimal_btw(&mut app, "first new");

    switch_to_agent(&mut app, second, SwitchCause::Picker);
    let second_request = send_minimal_btw(&mut app, "second");

    // Deliver the background first-agent responses while the second agent is active.
    dispatch(
        Action::TaskComplete(TaskResult::BtwResponse {
            skipped_image_numbers: vec![2],
            agent_id: first,
            result: Ok("stale first answer".into()),
            minimal_request_id: Some(first_old),
            fullscreen_request_id: None,
        }),
        &mut app,
    );
    assert!(matches!(
        app.agents[&first].btw_state,
        Some(crate::views::btw_overlay::BtwOverlayState::Loading { ref question })
            if question == "first new"
    ));
    assert!(
        !has_skipped_image_notice(&app, first) && !has_skipped_image_notice(&app, second),
        "a superseded side question must not report its images"
    );
    dispatch(
        Action::TaskComplete(TaskResult::BtwResponse {
            skipped_image_numbers: Vec::new(),
            agent_id: first,
            result: Ok("current first answer".into()),
            minimal_request_id: Some(first_current),
            fullscreen_request_id: None,
        }),
        &mut app,
    );
    assert!(matches!(
        app.agents[&first].btw_state,
        Some(crate::views::btw_overlay::BtwOverlayState::Done { ref question, .. })
            if question == "first new"
    ));
    assert!(matches!(
        app.agents[&second].btw_state,
        Some(crate::views::btw_overlay::BtwOverlayState::Loading { ref question })
            if question == "second"
    ));

    // Dismiss the active second request, then its later response must be ignored.
    app.agents.get_mut(&second).unwrap().active_pane = ActivePane::Prompt;
    let _ = app.handle_input(&esc());
    dispatch(
        Action::TaskComplete(TaskResult::BtwResponse {
            skipped_image_numbers: Vec::new(),
            agent_id: second,
            result: Ok("late second answer".into()),
            minimal_request_id: Some(second_request),
            fullscreen_request_id: None,
        }),
        &mut app,
    );
    assert!(app.agents[&second].btw_state.is_none());
    assert!(app.agents[&second].minimal_btw_lifecycle.is_none());
    assert!(matches!(
        app.agents[&first].btw_state,
        Some(crate::views::btw_overlay::BtwOverlayState::Done { ref question, .. })
            if question == "first new"
    ));

    // Reverse delivery order on fresh requests: active second completes first,
    // then the background first response still resolves only the first panel.
    switch_to_agent(&mut app, first, SwitchCause::Picker);
    let first_request = send_minimal_btw(&mut app, "first reverse");
    switch_to_agent(&mut app, second, SwitchCause::Picker);
    let second_request = send_minimal_btw(&mut app, "second reverse");
    dispatch(
        Action::TaskComplete(TaskResult::BtwResponse {
            skipped_image_numbers: Vec::new(),
            agent_id: second,
            result: Ok("second reverse answer".into()),
            minimal_request_id: Some(second_request),
            fullscreen_request_id: None,
        }),
        &mut app,
    );
    dispatch(
        Action::TaskComplete(TaskResult::BtwResponse {
            skipped_image_numbers: Vec::new(),
            agent_id: first,
            result: Ok("first reverse answer".into()),
            minimal_request_id: Some(first_request),
            fullscreen_request_id: None,
        }),
        &mut app,
    );
    assert!(matches!(
        app.agents[&second].btw_state,
        Some(crate::views::btw_overlay::BtwOverlayState::Done { ref question, .. })
            if question == "second reverse"
    ));
    assert!(matches!(
        app.agents[&first].btw_state,
        Some(crate::views::btw_overlay::BtwOverlayState::Done { ref question, .. })
            if question == "first reverse"
    ));
}

#[test]
fn fullscreen_btw_response_after_dismiss_does_not_resurrect_overlay() {
    let mut app = test_app_with_agent();
    let id = AgentId(0);
    let effects = dispatch(Action::SendBtw("side question".into()), &mut app);
    let fullscreen_request_id = match effects.as_slice() {
        [
            Effect::SendBtw {
                minimal_request_id: None,
                fullscreen_request_id: Some(req_id),
                ..
            },
        ] => *req_id,
        other => panic!("expected fullscreen SendBtw with request token, got {other:?}"),
    };
    app.agents.get_mut(&id).unwrap().btw_state = None;
    app.agents.get_mut(&id).unwrap().btw_focused = false;

    dispatch(
        Action::TaskComplete(TaskResult::BtwResponse {
            skipped_image_numbers: vec![2],
            agent_id: id,
            result: Ok("late".into()),
            minimal_request_id: None,
            fullscreen_request_id: Some(fullscreen_request_id),
        }),
        &mut app,
    );

    assert!(
        app.agents[&id].btw_state.is_none(),
        "late response after Esc dismiss must not resurrect fullscreen /btw overlay"
    );
    assert!(
        !app.agents[&id].btw_focused,
        "dismissed /btw must not hijack focus"
    );
    assert!(
        !has_skipped_image_notice(&app, id),
        "dismissed /btw must not report skipped image notices"
    );
}

#[test]
fn fullscreen_btw_superseded_request_does_not_misattribute_answer_to_newer_question() {
    let mut app = test_app_with_agent();
    let id = AgentId(0);

    let req1 = match dispatch(Action::SendBtw("Q1".into()), &mut app).as_slice() {
        [
            Effect::SendBtw {
                fullscreen_request_id: Some(req_id),
                ..
            },
        ] => *req_id,
        other => panic!("expected fullscreen SendBtw for Q1, got {other:?}"),
    };
    let req2 = match dispatch(Action::SendBtw("Q2".into()), &mut app).as_slice() {
        [
            Effect::SendBtw {
                fullscreen_request_id: Some(req_id),
                ..
            },
        ] => *req_id,
        other => panic!("expected fullscreen SendBtw for Q2, got {other:?}"),
    };
    assert_ne!(req1, req2);

    // Late response for Q1 must be dropped without overwriting Q2's Loading state.
    dispatch(
        Action::TaskComplete(TaskResult::BtwResponse {
            skipped_image_numbers: Vec::new(),
            agent_id: id,
            result: Ok("ans1".into()),
            minimal_request_id: None,
            fullscreen_request_id: Some(req1),
        }),
        &mut app,
    );
    assert!(matches!(
        app.agents[&id].btw_state,
        Some(crate::views::btw_overlay::BtwOverlayState::Loading { ref question })
            if question == "Q2"
    ));
    assert!(!app.agents[&id].btw_focused);

    // Response for Q2 lands cleanly with Q2's question and answer.
    dispatch(
        Action::TaskComplete(TaskResult::BtwResponse {
            skipped_image_numbers: Vec::new(),
            agent_id: id,
            result: Ok("ans2".into()),
            minimal_request_id: None,
            fullscreen_request_id: Some(req2),
        }),
        &mut app,
    );
    assert!(matches!(
        app.agents[&id].btw_state,
        Some(crate::views::btw_overlay::BtwOverlayState::Done {
            ref question,
            ref content,
            ..
        }) if question == "Q2" && content.text() == "ans2"
    ));
    assert!(app.agents[&id].btw_focused);
}

/// Attachments the side question could not load arrive as a visible notice when the answer lands.
/// (Fork: no `image_notice` cap field — the skipped-images notice stands alone.)
#[test]
fn btw_response_toasts_skipped_image_numbers() {
    let mut app = test_app_with_agent();
    let id = AgentId(0);
    dispatch(Action::SendBtw("side question".into()), &mut app);

    dispatch(
        Action::TaskComplete(TaskResult::BtwResponse {
            skipped_image_numbers: vec![2],
            agent_id: id,
            result: Ok("answer".into()),
            minimal_request_id: None,
            fullscreen_request_id: None,
        }),
        &mut app,
    );

    assert_eq!(
        app.agents[&id]
            .toast
            .as_ref()
            .map(|(message, _)| message.as_str()),
        Some("Image #2 couldn't be read — not sent")
    );
}

/// A plain `[Image #1]` with no record behind it rides the side question as text; the send goes out
/// and the toast says the image is not attached, as it does for a queued prompt.
#[test]
fn btw_with_unbound_placeholder_sends_and_toasts() {
    let mut app = test_app_with_agent();
    let id = AgentId(0);
    app.agents
        .get_mut(&id)
        .unwrap()
        .prompt
        .set_text("/btw what is [Image #1]");

    let effects = dispatch(
        Action::SendPrompt("/btw what is [Image #1]".into()),
        &mut app,
    );

    assert!(
        matches!(
            effects.as_slice(),
            [Effect::SendBtw { question, .. }]
                if question == "what is [Image #1]"
        ),
        "the side question still goes out as text, got {effects:?}"
    );
    assert_eq!(
        app.agents[&id]
            .toast
            .as_ref()
            .map(|(message, _)| message.as_str()),
        Some("Image #1 not attached — placeholder sent as text")
    );
    assert_eq!(app.agents[&id].prompt.text(), "");
}

#[test]
fn btw_no_session_feedback_is_mode_specific() {
    let id = AgentId(0);

    let mut minimal = test_app_with_agent();
    minimal.screen_mode = crate::app::ScreenMode::Minimal;
    minimal.agents.get_mut(&id).unwrap().session.session_id = None;
    assert!(dispatch(Action::SendBtw("q".into()), &mut minimal).is_empty());
    assert!(minimal.agents[&id].toast.is_none());
    assert!(last_system_text(&minimal, id).contains("No active session"));

    let mut fullscreen = test_app_with_agent();
    fullscreen.agents.get_mut(&id).unwrap().session.session_id = None;
    assert!(dispatch(Action::SendBtw("q".into()), &mut fullscreen).is_empty());
    assert_eq!(
        fullscreen.agents[&id]
            .toast
            .as_ref()
            .map(|(text, _)| text.as_str()),
        Some("No active session")
    );
    assert_eq!(fullscreen.agents[&id].scrollback.len(), 0);
}

/// Bare `/feedback` opens a freeform ask-user-style pane (not prompt chrome).
#[test]
fn enter_feedback_mode_opens_local_question_pane() {
    use crate::app::dispatch::FEEDBACK_QUESTION_LABEL;
    use crate::views::question_view::{LocalQuestionKind, QuestionFocus};

    let mut app = test_app_with_agent();
    let id = AgentId(0);
    {
        let agent = app.agents.get_mut(&id).unwrap();
        agent.prompt_input_mode = crate::app::agent_view::PromptInputMode::Bash;
        agent.prompt.set_text("draft");
    }

    let effects = dispatch(
        Action::OpenFeedbackPane {
            prefill: None,
            images: Default::default(),
        },
        &mut app,
    );
    assert!(effects.is_empty(), "pane open is synchronous: {effects:?}");

    let agent = app.agents.get(&id).unwrap();
    let qv = agent
        .question_view
        .as_ref()
        .expect("bare /feedback must open a question pane");
    assert!(
        matches!(qv.local_kind, Some(LocalQuestionKind::Feedback)),
        "local kind should be Feedback, got {:?}",
        qv.local_kind
    );
    assert_eq!(qv.questions.len(), 1);
    assert!(
        qv.questions[0].options.is_empty(),
        "feedback pane is freeform-only"
    );
    assert_eq!(
        qv.questions[0].question, FEEDBACK_QUESTION_LABEL,
        "pane label is the whole question; guidance is the composer placeholder"
    );
    assert_eq!(
        qv.focus,
        QuestionFocus::InputMode,
        "should start ready to type freeform"
    );
    assert_eq!(
        agent.prompt_input_mode,
        crate::app::agent_view::PromptInputMode::Bash,
        "the mode rides with the draft: the stash carries no mode, so clearing it here would return the draft to a plain composer"
    );
}

/// No session: bare `/feedback` shows a notice instead of opening the pane.
#[test]
fn enter_feedback_mode_requires_session() {
    let id = AgentId(0);

    let mut fullscreen = test_app_with_agent();
    fullscreen.agents.get_mut(&id).unwrap().session.session_id = None;
    assert!(
        dispatch(
            Action::OpenFeedbackPane {
                prefill: None,
                images: Default::default()
            },
            &mut fullscreen
        )
        .is_empty()
    );
    let agent = fullscreen.agents.get(&id).unwrap();
    assert!(agent.question_view.is_none());
    assert_eq!(
        agent.toast.as_ref().map(|(t, _)| t.as_str()),
        Some("No active session")
    );
    assert_eq!(agent.scrollback.len(), 0);

    // Minimal mode: toast is invisible, so use a system block instead.
    let mut minimal = test_app_with_agent();
    minimal.screen_mode = crate::app::ScreenMode::Minimal;
    minimal.agents.get_mut(&id).unwrap().session.session_id = None;
    assert!(
        dispatch(
            Action::OpenFeedbackPane {
                prefill: None,
                images: Default::default()
            },
            &mut minimal
        )
        .is_empty()
    );
    let agent = minimal.agents.get(&id).unwrap();
    assert!(agent.question_view.is_none());
    assert!(agent.toast.is_none(), "minimal must not rely on toast");
    assert!(
        last_system_text(&minimal, id).contains("No active session"),
        "minimal must show a system notice"
    );
}

/// Busy question slot: minimal mode uses a system notice, not a toast.
#[test]
fn enter_feedback_mode_busy_question_is_mode_specific() {
    use crate::views::prompt_widget::StashedPrompt;
    use crate::views::question_view::{LocalQuestionKind, QuestionViewState};
    use xai_grok_tools::implementations::grok_build::ask_user_question::Question;

    let id = AgentId(0);
    let occupy = |agent: &mut crate::app::agent_view::AgentView| {
        let q = Question {
            question: "busy?".into(),
            options: vec![],
            multi_select: Some(false),
            id: None,
        };
        agent.question_view = Some(
            QuestionViewState::new("busy".into(), vec![q], StashedPrompt::default())
                .with_local_kind(LocalQuestionKind::Feedback),
        );
    };

    let mut fullscreen = test_app_with_agent();
    occupy(fullscreen.agents.get_mut(&id).unwrap());
    assert!(
        dispatch(
            Action::OpenFeedbackPane {
                prefill: None,
                images: Default::default()
            },
            &mut fullscreen
        )
        .is_empty()
    );
    assert_eq!(
        fullscreen.agents[&id]
            .toast
            .as_ref()
            .map(|(t, _)| t.as_str()),
        Some("Finish answering the current question first")
    );

    let mut minimal = test_app_with_agent();
    minimal.screen_mode = crate::app::ScreenMode::Minimal;
    occupy(minimal.agents.get_mut(&id).unwrap());
    assert!(
        dispatch(
            Action::OpenFeedbackPane {
                prefill: None,
                images: Default::default()
            },
            &mut minimal
        )
        .is_empty()
    );
    assert!(minimal.agents[&id].toast.is_none());
    assert!(last_system_text(&minimal, id).contains("Finish answering the current question first"));
}

/// Casual commenting parks its draft and keeps the composer live, the opposite of a permission, so closing a card over it restores into
/// the composer and leaves the parked draft alone.
#[test]
fn casual_commenting_keeps_its_parked_draft_when_a_card_closes() {
    use crossterm::event::{KeyCode, KeyEvent, KeyModifiers};

    let id = AgentId(0);
    let mut app = test_app_with_agent();
    {
        let agent = app.agents.get_mut(&id).unwrap();
        agent.active_pane = crate::app::agent_view::AgentPane::Prompt;
        agent.prompt.set_text("pre-comment draft");
        agent.casual_stashed_prompt = Some(agent.prompt.stash());
        agent.prompt.set_text("the casual comment");
    }

    let _ = dispatch(
        Action::OpenFeedbackPane {
            prefill: None,
            images: Default::default(),
        },
        &mut app,
    );
    let agent = app.agents.get_mut(&id).unwrap();
    assert!(
        agent.question_view.is_some(),
        "a parked casual comment does not block the pane"
    );
    agent.prompt.set_text("a report");
    agent.handle_question_key_for_test(&KeyEvent::new(KeyCode::Char('y'), KeyModifiers::CONTROL));

    assert_eq!(
        agent.prompt.text(),
        "the casual comment",
        "the live comment comes back to the composer"
    );
    assert_eq!(
        agent
            .casual_stashed_prompt
            .as_ref()
            .map(|s| s.text.as_str()),
        Some("pre-comment draft"),
        "the parked pre-comment draft must survive"
    );
}

/// A line viewer outranks every card for keys, so opening the pane under one would leave a box the user cannot type into.
#[test]
fn enter_feedback_mode_refuses_under_a_line_viewer() {
    let id = AgentId(0);
    let mut app = test_app_with_agent();
    let path = std::env::temp_dir().join("feedback_guard_line_viewer.txt");
    std::fs::write(&path, "a preview line\n").unwrap();
    {
        let agent = app.agents.get_mut(&id).unwrap();
        agent.active_pane = crate::app::agent_view::AgentPane::Prompt;
        agent.open_line_viewer(&path, None);
        assert!(agent.line_viewer.is_some(), "the preview is open");
    }

    assert!(
        dispatch(
            Action::OpenFeedbackPane {
                prefill: None,
                images: Default::default()
            },
            &mut app
        )
        .is_empty()
    );

    assert!(
        app.agents[&id].question_view.is_none(),
        "the pane must not open under a viewer that owns the keyboard"
    );
    let _ = std::fs::remove_file(&path);
}

/// A plan approval owns the composer and outranks the pane for keys, so the pane must refuse rather than open unreachable.
#[test]
fn enter_feedback_mode_refuses_under_a_plan_approval() {
    let id = AgentId(0);
    let mut app = test_app_with_agent();
    {
        let agent = app.agents.get_mut(&id).unwrap();
        agent.prompt.set_text("draft the plan stashed");
        agent.plan_approval_view =
            Some(crate::app::agent_view::test_fixtures::make_plan_approval_view_state());
    }

    assert!(
        dispatch(
            Action::OpenFeedbackPane {
                prefill: None,
                images: Default::default()
            },
            &mut app
        )
        .is_empty()
    );

    let agent = &app.agents[&id];
    assert!(
        agent.question_view.is_none(),
        "the pane must not open under a plan approval"
    );
    assert_eq!(
        agent.toast.as_ref().map(|(t, _)| t.as_str()),
        Some("Close or answer what's open before sending feedback")
    );
    assert_eq!(
        agent.prompt.text(),
        "draft the plan stashed",
        "refusing must not stash or blank the composer"
    );
}

/// A failed send surfaces the error and leaves the composer alone. The shell persisted the report locally before the POST, so nothing is lost here.
#[test]
fn feedback_failed_reports_the_error_and_spares_the_composer() {
    let id = AgentId(0);
    let mut app = test_app_with_agent();
    app.agents
        .get_mut(&id)
        .unwrap()
        .prompt
        .set_text("unrelated draft");

    let _ = dispatch(
        Action::TaskComplete(crate::app::actions::TaskResult::FeedbackFailed {
            agent_id: id,
            origin: crate::app::actions::FeedbackSendOrigin::Immediate,
            feedback_text: String::new(),
            image_count: 0,
            error: "disabled".into(),
        }),
        &mut app,
    );

    assert!(last_system_text(&app, id).contains("Couldn't send feedback"));
    assert_eq!(
        app.agents[&id].prompt.text(),
        "unrelated draft",
        "a failed report must not land in the composer, which sends to the model"
    );
}

/// Inline `/feedback <text>` with no session has nowhere to send, so it says so instead of failing silently.
#[test]
fn send_feedback_without_a_session_says_so() {
    let id = AgentId(0);
    let mut app = test_app_with_agent();
    app.agents.get_mut(&id).unwrap().session.session_id = None;

    assert!(
        dispatch(
            Action::SendFeedback {
                text: "long report".into(),
                images: Default::default(),
                trace: None
            },
            &mut app
        )
        .is_empty()
    );

    assert!(last_system_text(&app, id).contains("No active session"));
}

fn app_with_feedback_pane(report: &str) -> crate::app::app_view::AppView {
    let mut app = test_app_with_agent();
    // Typing a slash command means the keyboard is on the prompt, and a card parked in the scrollback owns no keys.
    app.agents.get_mut(&AgentId(0)).unwrap().active_pane =
        crate::app::agent_view::AgentPane::Prompt;
    let effects = dispatch(
        Action::OpenFeedbackPane {
            prefill: None,
            images: Default::default(),
        },
        &mut app,
    );
    assert!(effects.is_empty(), "pane open is synchronous: {effects:?}");
    let agent = app.agents.get_mut(&AgentId(0)).unwrap();
    agent.prompt.set_text(report);
    app
}

/// Enter on the feedback pane sends the report through the production submit path and closes the pane. Empty Enter holds the pane open instead.
#[test]
fn feedback_pane_enter_sends_report() {
    use crate::app::app_view::InputOutcome;

    let mut app = app_with_feedback_pane("  the tool crashed on empty input  ");
    let outcome = app
        .agents
        .get_mut(&AgentId(0))
        .unwrap()
        .submit_question_answers_for_test(false);
    match outcome {
        InputOutcome::Action(Action::SendFeedback { text, .. }) => {
            assert_eq!(text, "the tool crashed on empty input");
        }
        other => panic!("expected SendFeedback action, got {other:?}"),
    }
    let agent = &app.agents[&AgentId(0)];
    assert!(agent.question_view.is_none(), "pane must close on send");
    assert_eq!(agent.prompt.text(), "", "composer returns to the stash");

    let mut empty = app_with_feedback_pane("   ");
    let outcome = empty
        .agents
        .get_mut(&AgentId(0))
        .unwrap()
        .submit_question_answers_for_test(false);
    assert!(matches!(outcome, InputOutcome::Changed));
    assert!(
        empty.agents[&AgentId(0)].question_view.is_some(),
        "blank Enter must keep the pane open"
    );
}

/// Driven through the key handler: the pane keeps input focus, so an Esc falling through to the shared commit path leaves the user stuck in the box.
#[test]
fn feedback_pane_esc_key_dismisses_and_drops_the_report() {
    use crossterm::event::{KeyCode, KeyEvent, KeyModifiers};

    let mut app = app_with_feedback_pane("half-written report");
    let agent = app.agents.get_mut(&AgentId(0)).unwrap();
    agent.handle_question_key_for_test(&KeyEvent::new(KeyCode::Esc, KeyModifiers::NONE));

    assert!(agent.question_view.is_none(), "Esc must close the pane");
    assert_eq!(
        agent.prompt.text(),
        "",
        "the report stays out of the composer, which sends to the model"
    );
}

/// Dismissing gives the pre-slash draft back untouched, and the report goes nowhere near it.
#[test]
fn feedback_pane_dismiss_leaves_the_composer_alone() {
    let mut app = test_app_with_agent();
    let id = AgentId(0);
    app.agents
        .get_mut(&id)
        .unwrap()
        .prompt
        .set_text("draft from before");
    dispatch(
        Action::OpenFeedbackPane {
            prefill: None,
            images: Default::default(),
        },
        &mut app,
    );
    app.agents
        .get_mut(&id)
        .unwrap()
        .prompt
        .set_text("the report");
    app.agents
        .get_mut(&id)
        .unwrap()
        .submit_question_answers_for_test(true);

    assert_eq!(
        app.agents[&id].prompt.text(),
        "draft from before",
        "the pre-slash draft comes back untouched"
    );

    dispatch(
        Action::OpenFeedbackPane {
            prefill: None,
            images: Default::default(),
        },
        &mut app,
    );
    assert_eq!(
        app.agents[&id]
            .question_view
            .as_ref()
            .unwrap()
            .feedback_report(),
        "",
        "reopening starts empty"
    );
}

/// An ACP question displacing the pane drops the report, and must not push it into the composer on the way out.
#[test]
fn acp_question_displacing_feedback_pane_drops_the_report() {
    let mut app = app_with_feedback_pane("report in progress");
    let id = AgentId(0);

    let (args, _rx) = make_ask_user_question_args("acp-driven-question");
    assert!(crate::app::acp_handler::handle_ask_user_question(
        args, &mut app
    ));

    let agent = &app.agents[&id];
    assert_eq!(
        agent
            .question_view
            .as_ref()
            .expect("ACP question is now active")
            .tool_call_id,
        "acp-driven-question"
    );
    assert_eq!(
        agent.prompt.text(),
        "",
        "the displaced report must not land in the composer, which sends to the model"
    );
}

/// Ctrl+C on the feedback pane follows the composer: clear the report, then dismiss once the box is empty. It never parks the pane in navigation.
#[test]
fn feedback_pane_ctrl_c_clears_then_dismisses() {
    use crate::views::question_view::QuestionFocus;
    use crossterm::event::{KeyCode, KeyEvent, KeyModifiers};

    let ctrl_c = KeyEvent::new(KeyCode::Char('c'), KeyModifiers::CONTROL);
    let mut app = app_with_feedback_pane("typed before ctrl-c");
    let agent = app.agents.get_mut(&AgentId(0)).unwrap();

    agent.handle_question_key_for_test(&ctrl_c);
    let qv = agent.question_view.as_ref().expect("pane stays open");
    assert_eq!(qv.focus, QuestionFocus::InputMode);
    assert_eq!(qv.feedback_report(), "", "first Ctrl+C clears the report");
    assert_eq!(agent.prompt.text(), "");

    agent.handle_question_key_for_test(&ctrl_c);
    assert!(
        agent.question_view.is_none(),
        "Ctrl+C on an empty box dismisses the pane"
    );
}

/// Clicking outside the box keeps the report box up. There is no question card to fall back to.
#[test]
fn feedback_pane_click_outside_keeps_input_focus() {
    use crate::views::question_view::QuestionFocus;
    use crossterm::event::{KeyModifiers, MouseButton, MouseEvent, MouseEventKind};

    let mut app = app_with_feedback_pane("mid-report");
    let agent = app.agents.get_mut(&AgentId(0)).unwrap();
    agent.handle_question_mouse_for_test(&MouseEvent {
        kind: MouseEventKind::Down(MouseButton::Left),
        column: 0,
        row: 0,
        modifiers: KeyModifiers::NONE,
    });

    let qv = agent.question_view.as_ref().expect("pane stays open");
    assert_eq!(qv.focus, QuestionFocus::InputMode);
    assert_eq!(qv.feedback_report(), "mid-report");
}

/// A permission blanks the composer and holds its text, so closing the pane has to hand the draft to that stash. Otherwise the permission
/// restores the report into the composer later, which is the one place it must never reach.
#[test]
fn permission_holding_the_composer_gets_the_draft_back_not_the_report() {
    let id = AgentId(0);
    let mut app = test_app_with_agent();
    app.agents.get_mut(&id).unwrap().active_pane = crate::app::agent_view::AgentPane::Prompt;
    app.agents
        .get_mut(&id)
        .unwrap()
        .prompt
        .set_text("pre-slash draft");
    let _ = dispatch(
        Action::OpenFeedbackPane {
            prefill: None,
            images: Default::default(),
        },
        &mut app,
    );

    let agent = app.agents.get_mut(&id).unwrap();
    agent.prompt.set_text("report the permission interrupted");
    // What a permission enqueue does: take the composer's text and blank it.
    agent.permission_stashed_prompt = Some(agent.prompt.stash());
    agent.prompt.set_text("");

    agent.handle_question_key_for_test(&crossterm::event::KeyEvent::new(
        crossterm::event::KeyCode::Char('y'),
        crossterm::event::KeyModifiers::CONTROL,
    ));

    assert!(agent.question_view.is_none(), "Ctrl+Y closes the pane");
    assert_eq!(
        agent
            .permission_stashed_prompt
            .as_ref()
            .map(|s| s.text.as_str()),
        Some("pre-slash draft"),
        "the permission must hand back the draft, not the report"
    );
}

/// Pane submit must not wipe a stashed pre-`/feedback` draft.
#[test]
fn send_feedback_preserves_composer_draft() {
    let mut app = test_app_with_agent();
    let id = AgentId(0);
    {
        let agent = app.agents.get_mut(&id).unwrap();
        agent.prompt.set_text("keep this draft");
    }

    let effects = dispatch(
        Action::SendFeedback {
            text: "report".into(),
            images: Default::default(),
            trace: None,
        },
        &mut app,
    );
    assert!(
        matches!(
            effects.as_slice(),
            [Effect::SendFeedback {
                feedback_text,
                ..
            }] if feedback_text == "report"
        ),
        "expected SendFeedback effect, got {effects:?}"
    );
    assert_eq!(
        app.agents.get(&id).unwrap().prompt.text(),
        "keep this draft",
        "composer draft must survive SendFeedback"
    );
}

/// A loaded draft must POST `FeedbackDraftSendRequest`, not a plain text body.
#[test]
fn feedback_modal_loaded_draft_sends_draft_body() {
    let id = AgentId(0);
    let mut app = test_app_with_agent();
    let _ = dispatch(
        Action::OpenFeedbackModal(crate::views::feedback_modal::OpenFeedbackModal {
            text: Some("edited details".into()),
            ..Default::default()
        }),
        &mut app,
    );
    let draft_id =
        xai_grok_feedback::FeedbackDraftId::from("01931111-aaaa-7bbb-8ccc-ddddeeeeffff".to_owned());
    let modal_id = {
        let agent = app.agents.get_mut(&id).unwrap();
        let modal = agent.feedback_modal.as_mut().expect("modal open");
        modal.start_external_draft_load(draft_id.clone());
        let load = match modal.take_pending_request() {
            Some(crate::views::feedback_modal::FeedbackDraftRequest::Load(load)) => load,
            other => panic!("expected load request, got {other:?}"),
        };
        assert!(modal.apply_draft_load(
            &load,
            xai_grok_feedback::FeedbackDraft {
                id: draft_id.clone(),
                title: "edited title".into(),
                details: "edited details".into(),
                area: Some("editing".into()),
                r#type: Some(xai_grok_feedback::FeedbackType::Bug),
                task_category: Some(xai_grok_feedback::FeedbackTaskCategory::Debug),
                failure_mode: Some(xai_grok_feedback::FeedbackFailureMode::Hallucinated),
                created_at: 1,
                revision: 1,
            },
        ));
        modal.id()
    };

    let effects = dispatch(Action::SubmitFeedbackModal { modal_id }, &mut app);
    match effects.as_slice() {
        [
            Effect::SendFeedback {
                draft: Some(draft),
                feedback_text,
                ..
            },
        ] => {
            assert_eq!(draft.draft_id, draft_id);
            assert_eq!(draft.title, "edited title");
            assert_eq!(draft.details, "edited details");
            assert_eq!(draft.r#type, xai_grok_feedback::FeedbackType::Bug);
            assert_eq!(feedback_text, "edited details");
        }
        other => panic!("expected draft SendFeedback, got {other:?}"),
    }
    assert!(
        app.agents[&id].feedback_modal.is_some(),
        "draft submit keeps the modal open until the POST settles"
    );
}

#[test]
fn btw_is_gated_fail_closed_during_rebind_model_switch_and_reconnect() {
    let id = AgentId(0);

    // 1. provider_rebind_pending
    let mut app = test_app_with_agent();
    app.agents
        .get_mut(&id)
        .unwrap()
        .session
        .provider_rebind_pending = true;
    let effects = dispatch(Action::SendBtw("summarize".into()), &mut app);
    assert!(
        effects.is_empty(),
        "provider_rebind_pending must block /btw"
    );
    assert!(app.agents[&id].btw_state.is_none());
    let toast = app.agents[&id]
        .toast
        .as_ref()
        .map(|(t, _)| t.as_str())
        .unwrap_or("");
    assert!(
        toast.contains("Provider update") && !toast.contains("Kimi"),
        "expected provider-agnostic toast, got {toast:?}"
    );

    // 2. model_switch_pending
    let mut app = test_app_with_agent();
    app.agents
        .get_mut(&id)
        .unwrap()
        .session
        .model_switch_pending = true;
    let effects = dispatch(Action::SendBtw("summarize".into()), &mut app);
    assert!(effects.is_empty(), "model_switch_pending must block /btw");
    assert!(app.agents[&id].btw_state.is_none());

    // 3. pending_context_switch
    let mut app = test_app_with_agent();
    app.agents
        .get_mut(&id)
        .unwrap()
        .session
        .pending_context_switch = Some((
        acp::SessionId::new("test-session"),
        acp::ModelId::new("m1"),
        std::num::NonZeroU64::new(256_000).unwrap(),
        1,
    ));
    let effects = dispatch(Action::SendBtw("summarize".into()), &mut app);
    assert!(effects.is_empty(), "pending_context_switch must block /btw");
    assert!(app.agents[&id].btw_state.is_none());

    // 4. reconnect_pending
    let mut app = test_app_with_agent();
    app.reconnect_pending = true;
    let effects = dispatch(Action::SendBtw("summarize".into()), &mut app);
    assert!(effects.is_empty(), "reconnect_pending must block /btw");
    assert!(app.agents[&id].btw_state.is_none());
}

#[test]
fn release_queued_prompt_from_keeps_held_prompt_intact_during_rebind_or_switch() {
    use crate::acp::tracker::{TurnActivity, WaitingReason};
    let id = AgentId(0);
    for (provider_rebind, model_switch) in [(true, false), (false, true)] {
        let mut app = test_app_with_agent();
        let chip = crate::app::agent::ChipElement {
            range: 0..10,
            kind: xai_ratatui_textarea::ElementKind(1),
            display: Some(ratatui::text::Line::from("@README.md")),
        };
        {
            let agent = app.agents.get_mut(&id).unwrap();
            agent.session.state = crate::app::agent::AgentState::TurnRunning;
            agent.session.provider_rebind_pending = provider_rebind;
            agent.session.model_switch_pending = model_switch;
            agent
                .session
                .set_compaction_activity(Some(TurnActivity::Waiting(WaitingReason::Sleep)));
            assert!(
                agent.is_parked_on_sendable_wait(),
                "fixture must be parked on a sendable wait"
            );
            agent
                .session
                .pending_prompts
                .push_back(crate::app::agent::QueuedPrompt {
                    chip_elements: vec![chip.clone()],
                    ..crate::app::agent::QueuedPrompt::plain(
                        42,
                        "@README.md explain",
                        crate::app::agent::QueueEntryKind::Prompt,
                    )
                });
        }

        let effects = crate::app::dispatch::flush_held_local_queue_into_wait(&mut app, Some(id));
        assert!(
            effects.is_empty(),
            "must not send while hold flag is active"
        );
        let agent = &app.agents[&id];
        assert_eq!(agent.session.pending_prompts.len(), 1);
        let front = agent.session.pending_prompts.front().unwrap();
        assert_eq!(front.id, 42, "held row must not be popped and re-minted");
        assert_eq!(
            front.chip_elements.len(),
            1,
            "chip_elements must remain intact"
        );
        assert!(
            agent.toast.is_none(),
            "silent hold must not spam misleading toasts"
        );
    }
}

#[test]
fn requeue_consumed_prompt_preserves_chips_and_uses_non_hardcoded_toast() {
    let id = AgentId(0);
    let mut app = test_app_with_agent();
    let chip = crate::app::agent::ChipElement {
        range: 0..10,
        kind: xai_ratatui_textarea::ElementKind(1),
        display: Some(ratatui::text::Line::from("@README.md")),
    };
    app.agents
        .get_mut(&id)
        .unwrap()
        .session
        .provider_rebind_pending = true;
    let effects = crate::app::dispatch::interject::dispatch_interject_from_held_queue(
        &mut app,
        id,
        "@README.md explain".into(),
        Vec::new(),
        vec![chip],
    );
    assert!(effects.is_empty());
    let agent = &app.agents[&id];
    let front = agent.session.pending_prompts.front().expect("requeued row");
    assert_eq!(
        front.chip_elements.len(),
        1,
        "chip_elements must be preserved"
    );
    let toast = agent.toast.as_ref().map(|(t, _)| t.as_str()).unwrap_or("");
    assert!(
        toast.contains("Provider update") && !toast.contains("Kimi"),
        "expected non-hardcoded provider toast, got {toast:?}"
    );
}
