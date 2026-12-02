use super::support::*;
use super::*;
use crate::auth::{AuthManager, AuthMode, GrokAuth, GrokComConfig};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use tokio::sync::mpsc;

/// Test refresher that returns a fresh token and records that it
/// was invoked. Used to drive the auth-arm success path.
struct AlwaysSucceedRefresher {
    called: Arc<AtomicBool>,
}
#[async_trait::async_trait]
impl crate::auth::refresh::TokenRefresher for AlwaysSucceedRefresher {
    async fn refresh(
        &self,
        _reason: crate::auth::refresh::RefreshReason,
    ) -> crate::auth::refresh::RefreshOutcome {
        self.called.store(true, Ordering::SeqCst);
        crate::auth::refresh::RefreshOutcome::Success(Box::new(GrokAuth {
            key: "refreshed-test-token".to_string(),
            auth_mode: AuthMode::Oidc,
            refresh_token: Some("rt-new".into()),
            expires_at: Some(chrono::Utc::now() + chrono::Duration::hours(1)),
            ..GrokAuth::test_default()
        }))
    }
}

/// `(tempdir, manager)` with an expired OIDC token loaded so
/// `unauthorized_recovery()` actually dispatches to the refresher.
/// Tempdir must outlive the manager (auth.json path).
fn auth_manager_with_refresher(
    refresher: Arc<dyn crate::auth::refresh::TokenRefresher>,
) -> (tempfile::TempDir, Arc<AuthManager>) {
    let dir = tempfile::tempdir().expect("tempdir");
    let am = Arc::new(AuthManager::new(dir.path(), GrokComConfig::default()));
    am.hot_swap(GrokAuth {
        key: "initial-test-key".into(),
        auth_mode: AuthMode::Oidc,
        refresh_token: Some("rt".into()),
        expires_at: Some(chrono::Utc::now() - chrono::Duration::hours(1)),
        ..GrokAuth::test_default()
    });
    am.set_refresher(refresher);
    (dir, am)
}

/// Build a `SamplingErrorInfo` of kind Auth - the same shape the
/// inner `OaiCompatClient` emit surfaces after recording its own
/// attribution.
fn auth_error() -> xai_grok_sampler::SamplingErrorInfo {
    xai_grok_sampler::SamplingErrorInfo {
        kind: xai_grok_sampler::SamplingErrorKind::Auth,
        message: "Unauthorized (401)".to_string(),
        status_code: Some(401),
        is_retryable: false,
        retry_after_secs: None,
        should_retry: None,
        error_code: None,
        model_metadata: None,
        empty_response_context: None,
        doom_loop_triggers: None,
        doom_loop_aborted_at_chunk: None,
        credential: xai_grok_sampling_types::SentCredential::Unknown,
    }
}

/// Construct a test actor with the supplied `auth_manager` and
/// session-token credentials wired in. Wraps the actor in `Arc`
/// ready for `handle_sampling_failure`.
async fn make_actor_with_auth_manager(
    auth_manager: Option<Arc<AuthManager>>,
) -> (Arc<SessionActor>, mpsc::UnboundedReceiver<PersistenceMsg>) {
    make_actor_with_auth_and_credentials(
        auth_manager,
        xai_chat_state::AuthType::SessionToken,
        "initial-test-key".to_string(),
    )
    .await
}

/// Variant that pins the credential `auth_type`; the `auth_method_id` is
/// derived from it. Use [`make_actor_with_method_and_credentials`] to pin the
/// two independently.
async fn make_actor_with_auth_and_credentials(
    auth_manager: Option<Arc<AuthManager>>,
    auth_type: xai_chat_state::AuthType,
    api_key: String,
) -> (Arc<SessionActor>, mpsc::UnboundedReceiver<PersistenceMsg>) {
    let method_id = match auth_type {
        xai_chat_state::AuthType::SessionToken => "cached_token",
        xai_chat_state::AuthType::ApiKey => "xai.api_key",
    };
    make_actor_with_method_and_credentials(auth_manager, method_id, auth_type, api_key).await
}

/// Pin the ACP `auth_method_id` and credential `auth_type` independently. The
/// gate keys off the stable `auth_method_id`, so this reproduces the regression:
/// a session method whose `creds.auth_type` has transiently collapsed to
/// `ApiKey` (session-token cache miss + `XAI_API_KEY`).
async fn make_actor_with_method_and_credentials(
    auth_manager: Option<Arc<AuthManager>>,
    auth_method_id: &str,
    auth_type: xai_chat_state::AuthType,
    api_key: String,
) -> (Arc<SessionActor>, mpsc::UnboundedReceiver<PersistenceMsg>) {
    let (gateway_tx, _) = mpsc::unbounded_channel();
    let (persistence_tx, persistence_rx) = mpsc::unbounded_channel();
    let mut actor = create_test_actor(50_000, 100_000, 85, gateway_tx, persistence_tx).await;
    actor.auth_manager = auth_manager;
    actor.auth_method_id = test_auth_method_id(auth_method_id);
    let mut sampling_config = actor
        .chat_state_handle
        .get_sampling_config()
        .await
        .expect("test actor has sampling config");
    sampling_config.base_url = crate::env::PROD_CLI_CHAT_PROXY_BASE_URL.to_owned();
    actor
        .chat_state_handle
        .update_sampling_config(sampling_config);
    actor
        .chat_state_handle
        .update_credentials(xai_chat_state::Credentials {
            api_key: Some(api_key),
            auth_type,
            ..Default::default()
        });
    (Arc::new(actor), persistence_rx)
}

/// `(tempdir, manager)` holding a valid OIDC token (so `get_valid_token()` is a
/// cache hit). The tempdir must outlive the manager (auth.json path).
fn auth_manager_with_valid_token(key: &str) -> (tempfile::TempDir, Arc<AuthManager>) {
    let dir = tempfile::tempdir().expect("tempdir");
    let am = Arc::new(AuthManager::new(dir.path(), GrokComConfig::default()));
    am.hot_swap(GrokAuth {
        key: key.into(),
        auth_mode: AuthMode::Oidc,
        refresh_token: Some("rt".into()),
        expires_at: Some(chrono::Utc::now() + chrono::Duration::hours(1)),
        ..GrokAuth::test_default()
    });
    (dir, am)
}

/// Sub-case 1: no auth_manager -> falls through, no emit.
#[tokio::test(flavor = "current_thread")]
#[serial_test::serial(attribution_emit_count)]
async fn no_emit_when_auth_manager_is_none() {
    let local = tokio::task::LocalSet::new();
    local
        .run_until(async {
            let (actor, _rx) = make_actor_with_auth_manager(None).await;
            crate::auth::attribution::reset_test_emit_count();
            let _ = actor.handle_sampling_failure(auth_error()).await;
            assert_eq!(
                crate::auth::attribution::test_emit_count(),
                0,
                "auth arm must not emit attribution when no auth_manager is wired"
            );
        })
        .await;
}

/// Sub-case 2: no AuthManager → auth recovery is skipped entirely,
/// falls through to terminal error. Covers BYOK / API-key users
/// where no OIDC refresh is possible.
#[tokio::test(flavor = "current_thread")]
#[serial_test::serial(attribution_emit_count)]
async fn no_recovery_without_auth_manager() {
    let local = tokio::task::LocalSet::new();
    local
        .run_until(async {
            let (actor, _rx) = make_actor_with_auth_and_credentials(
                None,
                xai_chat_state::AuthType::ApiKey,
                "xai-byok-key".to_string(),
            )
            .await;
            crate::auth::attribution::reset_test_emit_count();
            let result = actor.handle_sampling_failure(auth_error()).await;
            assert!(
                result.is_err(),
                "no auth manager must fall through to terminal error"
            );
            assert_eq!(
                crate::auth::attribution::test_emit_count(),
                0,
                "auth arm must not emit attribution without auth manager"
            );
        })
        .await;
}

/// Session-based auth + working refresher → RefreshAuthAndResubmit.
#[tokio::test(flavor = "current_thread")]
async fn sampler_401_recovery_returns_refresh_and_retry() {
    let local = tokio::task::LocalSet::new();
    local
        .run_until(async {
            let called = Arc::new(AtomicBool::new(false));
            let refresher: Arc<dyn crate::auth::refresh::TokenRefresher> =
                Arc::new(AlwaysSucceedRefresher {
                    called: called.clone(),
                });
            let (_dir, am) = auth_manager_with_refresher(refresher);
            let (actor, _rx) = make_actor_with_auth_manager(Some(am)).await;
            let result = actor.handle_sampling_failure(auth_error()).await;
            assert!(
                matches!(
                    result,
                    Ok(SamplerFailureRecovery::RefreshAuthAndResubmit { .. })
                ),
                "session-based auth with a working refresher must return RefreshAuthAndResubmit"
            );
            assert!(called.load(Ordering::SeqCst), "refresher must be invoked");
        })
        .await;
}

/// Regression: sampler 401 with API-key auth (BYOK `env_key` /
/// `XAI_API_KEY`) must NOT attempt an OIDC session-token refresh. The
/// bearer on the wire is the static API key, so refreshing the session
/// token reports success but the retry re-sends the same rejected key —
/// an invisible 401 loop that hangs the turn. Recovery is skipped and
/// the 401 surfaces as a terminal error.
#[tokio::test(flavor = "current_thread")]
#[serial_test::serial(attribution_emit_count)]
async fn sampler_401_with_api_key_auth_skips_refresh_and_surfaces_error() {
    let local = tokio::task::LocalSet::new();
    local
        .run_until(async {
            let called = Arc::new(AtomicBool::new(false));
            let refresher: Arc<dyn crate::auth::refresh::TokenRefresher> =
                Arc::new(AlwaysSucceedRefresher {
                    called: called.clone(),
                });
            let (_dir, am) = auth_manager_with_refresher(refresher);
            let (actor, _rx) = make_actor_with_auth_and_credentials(
                Some(am),
                xai_chat_state::AuthType::ApiKey,
                "xai-byok-key".to_string(),
            )
            .await;

            let result = actor.handle_sampling_failure(auth_error()).await;

            assert!(
                result.is_err(),
                "API-key 401 must surface a terminal error, not retry"
            );
            assert!(
                !called.load(Ordering::SeqCst),
                "API-key 401 must NOT trigger an OIDC session-token refresh"
            );
        })
        .await;
}

/// Per-turn pre-flight refresh must not fire when `creds.auth_type` is
/// `ApiKey` (a BYOK model): the model's own API key must not be overwritten
/// by the session JWT.
#[tokio::test(flavor = "current_thread")]
#[serial_test::serial(attribution_emit_count)]
async fn pre_flight_refresh_skips_api_key_auth_type() {
    let local = tokio::task::LocalSet::new();
    local
        .run_until(async {
            let called = Arc::new(AtomicBool::new(false));
            let refresher: Arc<dyn crate::auth::refresh::TokenRefresher> =
                Arc::new(AlwaysSucceedRefresher {
                    called: called.clone(),
                });
            let (_dir, am) = auth_manager_with_refresher(refresher);
            let (actor, _rx) = make_actor_with_auth_and_credentials(
                Some(am),
                xai_chat_state::AuthType::ApiKey,
                "byok-api-key".to_string(),
            )
            .await;
            actor.refresh_token_if_expired().await;
            assert!(
                !called.load(Ordering::SeqCst),
                "pre-flight refresh must NOT fire for ApiKey auth_type"
            );
            assert_eq!(
                actor
                    .chat_state_handle
                    .get_credentials()
                    .await
                    .api_key
                    .as_deref(),
                Some("byok-api-key"),
                "BYOK api_key must not be overwritten by session token refresh"
            );
        })
        .await;
}

/// Hard-expired session token: pre-flight must call the refresher and must
/// not leave credentials stuck while pretending the JWT/config path applies.
#[tokio::test(flavor = "current_thread")]
#[serial_test::serial(attribution_emit_count)]
async fn pre_flight_refreshes_hard_expired_session_token() {
    let local = tokio::task::LocalSet::new();
    local
        .run_until(async {
            let called = Arc::new(AtomicBool::new(false));
            let refresher: Arc<dyn crate::auth::refresh::TokenRefresher> =
                Arc::new(AlwaysSucceedRefresher {
                    called: called.clone(),
                });
            let (_dir, am) = auth_manager_with_refresher(refresher);
            assert!(
                !am.has_usable_token(),
                "precondition: access token is hard-expired"
            );

            let (actor, _rx) = make_actor_with_auth_manager(Some(am.clone())).await;
            actor.refresh_token_if_expired().await;

            assert!(
                called.load(Ordering::SeqCst),
                "pre-flight must invoke the refresher for a hard-expired session token"
            );
            assert_eq!(
                actor
                    .chat_state_handle
                    .get_credentials()
                    .await
                    .api_key
                    .as_deref(),
                Some("refreshed-test-token"),
                "credentials must be updated to the refreshed bearer"
            );
            assert!(am.has_usable_token());
        })
        .await;
}

/// Hard-expired + failed refresh: do not fall through to JWT/config.toml;
/// strip the chat-state seed so default headers cannot carry a dead AT.
#[tokio::test(flavor = "current_thread")]
#[serial_test::serial(attribution_emit_count)]
async fn pre_flight_hard_expired_refresh_failure_skips_jwt_fallthrough() {
    let local = tokio::task::LocalSet::new();
    local
        .run_until(async {
            let call_count = Arc::new(std::sync::atomic::AtomicU32::new(0));
            let refresher: Arc<dyn crate::auth::refresh::TokenRefresher> = Arc::new({
                struct AlwaysFail(Arc<std::sync::atomic::AtomicU32>);
                #[async_trait::async_trait]
                impl crate::auth::refresh::TokenRefresher for AlwaysFail {
                    async fn refresh(
                        &self,
                        _: crate::auth::refresh::RefreshReason,
                    ) -> crate::auth::refresh::RefreshOutcome {
                        self.0.fetch_add(1, Ordering::SeqCst);
                        crate::auth::refresh::RefreshOutcome::transient("refresh failed")
                    }
                }
                AlwaysFail(call_count.clone())
            });
            let (_dir, am) = auth_manager_with_refresher(refresher);
            let (actor, _rx) = make_actor_with_auth_manager(Some(am.clone())).await;

            actor.refresh_token_if_expired().await;

            assert!(
                call_count.load(Ordering::SeqCst) >= 1,
                "pre-flight must attempt refresh"
            );
            assert_eq!(
                actor
                    .chat_state_handle
                    .get_credentials()
                    .await
                    .api_key
                    .as_deref(),
                None,
                "hard-expired pre-flight failure must strip the chat-state seed"
            );
            assert!(
                !am.has_usable_token(),
                "token remains hard-expired after failed refresh"
            );
            assert!(
                am.permanent_failure().is_none(),
                "transient refresh failure must not poison permanent_failure"
            );
        })
        .await;
}

/// Soft-expired (early-invalidation buffer) + transient fail: retain the seed
/// so a still-accepted wire AT can continue until 401 recovery.
#[tokio::test(flavor = "current_thread")]
#[serial_test::serial(attribution_emit_count)]
async fn pre_flight_soft_expired_transient_fail_retains_seed() {
    let local = tokio::task::LocalSet::new();
    local
        .run_until(async {
            let call_count = Arc::new(std::sync::atomic::AtomicU32::new(0));
            let refresher: Arc<dyn crate::auth::refresh::TokenRefresher> = Arc::new({
                struct AlwaysFail(Arc<std::sync::atomic::AtomicU32>);
                #[async_trait::async_trait]
                impl crate::auth::refresh::TokenRefresher for AlwaysFail {
                    async fn refresh(
                        &self,
                        _: crate::auth::refresh::RefreshReason,
                    ) -> crate::auth::refresh::RefreshOutcome {
                        self.0.fetch_add(1, Ordering::SeqCst);
                        crate::auth::refresh::RefreshOutcome::transient("refresh failed")
                    }
                }
                AlwaysFail(call_count.clone())
            });
            let dir = tempfile::tempdir().expect("tempdir");
            let am = Arc::new(AuthManager::new(dir.path(), GrokComConfig::default()));
            // Inside the early-invalidation buffer but still hard-valid.
            am.hot_swap(GrokAuth {
                key: "buffered-test-key".into(),
                auth_mode: AuthMode::Oidc,
                refresh_token: Some("rt".into()),
                expires_at: Some(chrono::Utc::now() + chrono::Duration::seconds(30)),
                ..GrokAuth::test_default()
            });
            am.set_refresher(refresher);
            let (actor, _rx) = make_actor_with_auth_and_credentials(
                Some(am.clone()),
                xai_chat_state::AuthType::SessionToken,
                "buffered-test-key".to_string(),
            )
            .await;

            actor.refresh_token_if_expired().await;

            assert!(
                call_count.load(Ordering::SeqCst) >= 1,
                "soft-expired pre-flight must still attempt refresh"
            );
            assert_eq!(
                actor
                    .chat_state_handle
                    .get_credentials()
                    .await
                    .api_key
                    .as_deref(),
                Some("buffered-test-key"),
                "buffer-window soft-expired + transient fail must retain seed"
            );
            assert!(
                am.has_usable_token(),
                "token inside hard-expiry buffer remains usable"
            );
        })
        .await;
}

/// Proactive refresh keeps the cache hot so `refresh_token_if_expired`
/// (per-turn pre-flight) is a cache hit — the refresher fires once
/// (proactive), then the per-turn call sees the fresh token without
/// hitting the IdP again.
#[tokio::test(flavor = "current_thread")]
#[serial_test::serial(attribution_emit_count)]
async fn proactive_refresh_makes_per_turn_refresh_a_cache_hit() {
    let local = tokio::task::LocalSet::new();
    local
        .run_until(async {
            let call_count = Arc::new(std::sync::atomic::AtomicU32::new(0));
            let refresher: Arc<dyn crate::auth::refresh::TokenRefresher> = Arc::new({
                struct Counting(Arc<std::sync::atomic::AtomicU32>);
                #[async_trait::async_trait]
                impl crate::auth::refresh::TokenRefresher for Counting {
                    async fn refresh(
                        &self,
                        _: crate::auth::refresh::RefreshReason,
                    ) -> crate::auth::refresh::RefreshOutcome {
                        self.0.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
                        crate::auth::refresh::RefreshOutcome::Success(Box::new(GrokAuth {
                            key: "proactive-fresh".into(),
                            auth_mode: AuthMode::Oidc,
                            refresh_token: Some("rt-new".into()),
                            expires_at: Some(chrono::Utc::now() + chrono::Duration::hours(1)),
                            ..GrokAuth::test_default()
                        }))
                    }
                }
                Counting(call_count.clone())
            });

            let (_dir, am) = auth_manager_with_refresher(refresher);
            let cancel = tokio_util::sync::CancellationToken::new();
            am.start_proactive_refresh(cancel.clone());

            // Wait for the proactive task to fire; its first pass runs after
            // PROACTIVE_MIN_SLEEP, so the window must exceed the floor.
            tokio::time::sleep(
                crate::auth::manager::PROACTIVE_MIN_SLEEP + std::time::Duration::from_millis(1000),
            )
            .await;
            assert!(
                call_count.load(Ordering::SeqCst) >= 1,
                "proactive task must have fired"
            );
            let count_after_proactive = call_count.load(Ordering::SeqCst);

            // Now run refresh_token_if_expired (the per-turn pre-flight).
            // It should see the proactively-refreshed token and NOT invoke
            // the refresher again.
            let (actor, _rx) = make_actor_with_auth_manager(Some(am)).await;
            actor.refresh_token_if_expired().await;

            assert_eq!(
                call_count.load(Ordering::SeqCst),
                count_after_proactive,
                "per-turn refresh must NOT call the refresher again (cache hit)"
            );
            assert_eq!(
                actor
                    .chat_state_handle
                    .get_credentials()
                    .await
                    .api_key
                    .as_deref(),
                Some("proactive-fresh"),
                "per-turn refresh must pick up the proactively-refreshed token"
            );

            cancel.cancel();
        })
        .await;
}

fn model_not_found_error() -> xai_grok_sampler::SamplingErrorInfo {
    xai_grok_sampler::SamplingErrorInfo {
            kind: xai_grok_sampler::SamplingErrorKind::Api,
            message: "API error (status 404 Not Found): The model grok-build does not exist or your team does not have access".into(),
            status_code: Some(404),
            is_retryable: false,
            retry_after_secs: None,
            should_retry: None,
            error_code: None,
            model_metadata: None,
            empty_response_context: None,
            doom_loop_triggers: None,
            doom_loop_aborted_at_chunk: None,
        credential: xai_grok_sampling_types::SentCredential::Unknown,
        }
}

/// 404 model-not-found with a legacy WebLogin token appends a
/// "Legacy auth detected" hint to the error message.
#[tokio::test(flavor = "current_thread")]
async fn legacy_auth_hint_on_404_model_not_found() {
    let local = tokio::task::LocalSet::new();
    local
        .run_until(async {
            let dir = tempfile::tempdir().expect("tempdir");
            let am = Arc::new(AuthManager::new(dir.path(), GrokComConfig::default()));
            am.hot_swap(GrokAuth {
                key: "legacy-token".into(),
                auth_mode: AuthMode::WebLogin,
                ..GrokAuth::test_default()
            });

            let (actor, _rx) = make_actor_with_auth_manager(Some(am)).await;
            let result = actor.handle_sampling_failure(model_not_found_error()).await;
            let err = match result {
                Err(e) => e,
                Ok(_) => panic!("expected Err from handle_sampling_failure"),
            };
            let data = err.data.unwrap();
            let msg = data.as_str().unwrap();
            assert!(
                msg.contains("deprecated authentication method"),
                "404 with WebLogin must include deprecation message, got: {msg}"
            );
            assert!(
                msg.contains("open-grok update"),
                "hint must mention `open-grok update` before re-login, got: {msg}"
            );
            assert!(
                msg.contains("open-grok logout"),
                "hint must mention `open-grok logout`, got: {msg}"
            );
            assert!(
                msg.contains("open-grok login"),
                "hint must mention `open-grok login`, got: {msg}"
            );
            let update_at = msg.find("open-grok update").expect("open-grok update");
            let logout_at = msg.find("open-grok logout").expect("open-grok logout");
            assert!(
                update_at < logout_at,
                "update must come before logout, got: {msg}"
            );
            assert!(
                msg.contains("Version:"),
                "must show client version, got: {msg}"
            );
        })
        .await;
}

/// Build a 401-shaped error that bypasses step 4b's auth recovery.
///
/// In production, 401s arrive as `SamplingErrorKind::Auth` with
/// `status_code: None`. Step 4b intercepts `Auth`-kind errors and
/// runs the full recovery chain — which succeeds on devbox/CI
/// environments via SA-token mint, masking the hint.
///
/// Using `Api` kind + `status_code: Some(401)` exercises the hint
/// condition (`status_code == Some(401)`) without triggering
/// recovery, making the test environment-independent.
fn unauthorized_401_error() -> xai_grok_sampler::SamplingErrorInfo {
    xai_grok_sampler::SamplingErrorInfo {
            kind: xai_grok_sampler::SamplingErrorKind::Api,
            message: "Unauthorized (401) from https://cli-chat-proxy.grok.com/v1/responses: {\"error\":\"Invalid or expired credentials (auth_kind=bearer, x_xai_token_auth=xai-grok-cli, upstream=Unauthenticated, reason=no auth context)\"}".into(),
            status_code: Some(401),
            is_retryable: false,
            retry_after_secs: None,
            should_retry: None,
            error_code: None,
            model_metadata: None,
            empty_response_context: None,
            doom_loop_triggers: None,
            doom_loop_aborted_at_chunk: None,
        credential: xai_grok_sampling_types::SentCredential::Unknown,
        }
}

/// 401 Unauthorized with a legacy WebLogin token appends a
/// "Legacy auth detected" hint to the error message.
#[tokio::test(flavor = "current_thread")]
async fn legacy_auth_hint_on_401_unauthorized() {
    let local = tokio::task::LocalSet::new();
    local
        .run_until(async {
            let dir = tempfile::tempdir().expect("tempdir");
            let am = Arc::new(AuthManager::new(dir.path(), GrokComConfig::default()));
            am.hot_swap(GrokAuth {
                key: "legacy-token".into(),
                auth_mode: AuthMode::WebLogin,
                ..GrokAuth::test_default()
            });

            let (actor, _rx) = make_actor_with_auth_manager(Some(am)).await;
            let result = actor
                .handle_sampling_failure(unauthorized_401_error())
                .await;
            let err = match result {
                Err(e) => e,
                Ok(_) => panic!("expected Err from handle_sampling_failure"),
            };
            let data = err.data.unwrap();
            let msg = data.as_str().unwrap();
            assert!(
                msg.contains("deprecated authentication method"),
                "401 with WebLogin must include deprecation message, got: {msg}"
            );
            assert!(
                msg.contains("open-grok update"),
                "hint must mention `open-grok update` before re-login, got: {msg}"
            );
            assert!(
                msg.contains("open-grok logout"),
                "hint must mention `open-grok logout`, got: {msg}"
            );
            assert!(
                msg.contains("open-grok login"),
                "hint must mention `open-grok login`, got: {msg}"
            );
            let update_at = msg.find("open-grok update").expect("open-grok update");
            let logout_at = msg.find("open-grok logout").expect("open-grok logout");
            assert!(
                update_at < logout_at,
                "update must come before logout, got: {msg}"
            );
        })
        .await;
}

/// 401 with OIDC auth must NOT append the legacy hint.
#[tokio::test(flavor = "current_thread")]
async fn no_legacy_hint_on_401_for_oidc_auth() {
    let local = tokio::task::LocalSet::new();
    local
        .run_until(async {
            let dir = tempfile::tempdir().expect("tempdir");
            let am = Arc::new(AuthManager::new(dir.path(), GrokComConfig::default()));
            am.hot_swap(GrokAuth {
                key: "oidc-token".into(),
                auth_mode: AuthMode::Oidc,
                refresh_token: Some("rt".into()),
                expires_at: Some(chrono::Utc::now() + chrono::Duration::hours(1)),
                ..GrokAuth::test_default()
            });

            let (actor, _rx) = make_actor_with_auth_manager(Some(am)).await;
            let result = actor
                .handle_sampling_failure(unauthorized_401_error())
                .await;
            let err = match result {
                Err(e) => e,
                Ok(_) => panic!("expected Err from handle_sampling_failure"),
            };
            let data = err.data.unwrap();
            let msg = data
                .get("message")
                .and_then(|v| v.as_str())
                .or_else(|| data.as_str())
                .unwrap();
            assert!(
                !msg.contains("deprecated authentication method"),
                "OIDC auth must NOT trigger WebLogin deprecation on 401, got: {msg}"
            );
            assert!(
                msg.contains("Auth:      Oidc"),
                "OIDC 401 must show auth mode in enriched message, got: {msg}"
            );
        })
        .await;
}

/// 404 model-not-found with OIDC auth must NOT append the legacy hint.
#[tokio::test(flavor = "current_thread")]
async fn no_legacy_hint_for_oidc_auth() {
    let local = tokio::task::LocalSet::new();
    local
        .run_until(async {
            let dir = tempfile::tempdir().expect("tempdir");
            let am = Arc::new(AuthManager::new(dir.path(), GrokComConfig::default()));
            am.hot_swap(GrokAuth {
                key: "oidc-token".into(),
                auth_mode: AuthMode::Oidc,
                refresh_token: Some("rt".into()),
                expires_at: Some(chrono::Utc::now() + chrono::Duration::hours(1)),
                ..GrokAuth::test_default()
            });

            let (actor, _rx) = make_actor_with_auth_manager(Some(am)).await;
            let result = actor.handle_sampling_failure(model_not_found_error()).await;
            let err = match result {
                Err(e) => e,
                Ok(_) => panic!("expected Err from handle_sampling_failure"),
            };
            let data = err.data.unwrap();
            let msg = data
                .get("message")
                .and_then(|v| v.as_str())
                .or_else(|| data.as_str())
                .unwrap();
            assert!(
                !msg.contains("deprecated authentication method"),
                "OIDC auth must NOT trigger WebLogin deprecation, got: {msg}"
            );
            assert!(
                msg.contains("Auth:      Oidc"),
                "OIDC 404 must show auth mode in enriched message, got: {msg}"
            );
            assert!(
                msg.contains("Version:"),
                "OIDC 404 must show version in enriched message, got: {msg}"
            );
        })
        .await;
}

// Regression group: a live session whose `auth_type` transiently reads `ApiKey`
// must still recover, because the gate keys off the stable `auth_method_id`.
#[test]
fn session_token_auth_gate_truth_table() {
    use crate::agent::auth_method::{ModelByok, session_token_auth_gate as gate};
    // Non-session methods never refresh, regardless of BYOK status or endpoint.
    for fp in [false, true] {
        assert!(!gate(false, ModelByok::NotByok, fp));
        assert!(!gate(false, ModelByok::Byok, fp));
        assert!(!gate(false, ModelByok::Unknown, fp));
        // A genuine per-model BYOK model never refreshes.
        assert!(!gate(true, ModelByok::Byok, fp));
    }
    // Both definite non-BYOK and transiently Unknown models refresh only
    // against a first-party xAI host. This heals stale session tokens without
    // allowing any built-in credential onto a custom endpoint.
    assert!(gate(true, ModelByok::NotByok, true));
    assert!(!gate(true, ModelByok::NotByok, false));
    assert!(gate(true, ModelByok::Unknown, true));
    assert!(!gate(true, ModelByok::Unknown, false));
}

#[tokio::test(flavor = "current_thread")]
async fn pre_flight_refresh_never_sends_session_token_to_untrusted_not_byok_endpoint() {
    use crate::agent::auth_method::ModelByok;
    use crate::agent::config::ModelAuthFacts;

    let local = tokio::task::LocalSet::new();
    local
        .run_until(async {
            let (_dir, am) = auth_manager_with_valid_token("must-not-reach-vendor");
            let (actor, _rx) = make_actor_with_method_and_credentials(
                Some(am),
                "cached_token",
                xai_chat_state::AuthType::ApiKey,
                "unchanged-buffered-key".to_string(),
            )
            .await;

            let mut chat_config = actor
                .chat_state_handle
                .get_sampling_config()
                .await
                .expect("test actor has sampling config");
            chat_config.base_url = "https://vendor.example/v1".to_owned();
            let model = chat_config.model.clone();
            actor.chat_state_handle.update_sampling_config(chat_config);
            actor
                .model_auth_memo
                .replace(Some(crate::session::acp_session::ModelAuthMemo {
                    model_id: model,
                    facts: ModelAuthFacts {
                        byok: ModelByok::NotByok,
                        auth_scheme: Default::default(),
                        provider: xai_grok_sampling_types::ModelProvider::Xai,
                    },
                    provider: None,
                }));

            actor.refresh_token_if_expired().await;

            assert_eq!(
                actor
                    .chat_state_handle
                    .get_credentials()
                    .await
                    .api_key
                    .as_deref(),
                Some("unchanged-buffered-key"),
                "an untrusted endpoint must never receive the built-in xAI session token"
            );
        })
        .await;
}

/// Pre-fix, the gate read `auth_type` and skipped recovery here, 401'ing every
/// turn until restart.
#[tokio::test(flavor = "current_thread")]
async fn sampler_401_session_method_with_stale_api_key_auth_type_still_recovers() {
    let local = tokio::task::LocalSet::new();
    local
        .run_until(async {
            let called = Arc::new(AtomicBool::new(false));
            let refresher: Arc<dyn crate::auth::refresh::TokenRefresher> =
                Arc::new(AlwaysSucceedRefresher {
                    called: called.clone(),
                });
            let (_dir, am) = auth_manager_with_refresher(refresher);
            let (actor, _rx) = make_actor_with_method_and_credentials(
                Some(am),
                "cached_token",
                xai_chat_state::AuthType::ApiKey,
                "stale-session-jwt".to_string(),
            )
            .await;

            let result = actor.handle_sampling_failure(auth_error()).await;

            assert!(
                matches!(
                    result,
                    Ok(SamplerFailureRecovery::RefreshAuthAndResubmit { .. })
                ),
                "session-based method must recover even when auth_type transiently reads ApiKey"
            );
            assert!(
                called.load(Ordering::SeqCst),
                "the OIDC refresher must be invoked for a session-based method"
            );
        })
        .await;
}

/// Same regression via the `oidc` method id (the other session-based variant).
#[tokio::test(flavor = "current_thread")]
async fn sampler_401_oidc_method_with_stale_api_key_auth_type_still_recovers() {
    let local = tokio::task::LocalSet::new();
    local
        .run_until(async {
            let called = Arc::new(AtomicBool::new(false));
            let refresher: Arc<dyn crate::auth::refresh::TokenRefresher> =
                Arc::new(AlwaysSucceedRefresher {
                    called: called.clone(),
                });
            let (_dir, am) = auth_manager_with_refresher(refresher);
            let (actor, _rx) = make_actor_with_method_and_credentials(
                Some(am),
                "oidc",
                xai_chat_state::AuthType::ApiKey,
                "stale-session-jwt".to_string(),
            )
            .await;

            let result = actor.handle_sampling_failure(auth_error()).await;

            assert!(
                matches!(
                    result,
                    Ok(SamplerFailureRecovery::RefreshAuthAndResubmit { .. })
                ),
                "oidc method must recover even when auth_type transiently reads ApiKey"
            );
            assert!(
                called.load(Ordering::SeqCst),
                "the OIDC refresher must be invoked"
            );
        })
        .await;
}

/// Without the live bearer resolver here the sampler would sign requests with
/// the stale buffered token.
#[tokio::test(flavor = "current_thread")]
async fn reconstruct_full_config_wires_bearer_resolver_for_session_method_despite_api_key_auth_type()
 {
    let local = tokio::task::LocalSet::new();
    local
        .run_until(async {
            let (_dir, am) = auth_manager_with_valid_token("fresh-session-token");
            let (actor, _rx) = make_actor_with_method_and_credentials(
                Some(am),
                "cached_token",
                xai_chat_state::AuthType::ApiKey,
                "stale-session-jwt".to_string(),
            )
            .await;

            let cfg = actor.reconstruct_full_config().await;

            assert!(
                cfg.bearer_resolver.is_some(),
                "session-based method must use the live bearer resolver, not the buffered key"
            );
        })
        .await;
}

/// Negative: a genuine `xai.api_key` method keeps its configured key on the
/// wire (no live resolver).
#[tokio::test(flavor = "current_thread")]
async fn reconstruct_full_config_no_bearer_resolver_for_api_key_method() {
    let local = tokio::task::LocalSet::new();
    local
        .run_until(async {
            let (_dir, am) = auth_manager_with_valid_token("session-token");
            let (actor, _rx) = make_actor_with_method_and_credentials(
                Some(am),
                "xai.api_key",
                xai_chat_state::AuthType::ApiKey,
                "xai-static-key".to_string(),
            )
            .await;

            let cfg = actor.reconstruct_full_config().await;

            assert!(
                cfg.bearer_resolver.is_none(),
                "api-key method must keep its configured bearer (no live resolver)"
            );
        })
        .await;
}

/// Remote-only model entries live in chat state but may be absent from the
/// disk-backed model-facts resolver. Provider routing must follow chat state
/// so Codex hosted tools, headers, and OAuth stay selected.
#[tokio::test(flavor = "current_thread")]
async fn reconstruct_full_config_uses_chat_state_provider_for_remote_only_codex_model() {
    use crate::agent::auth_method::ModelByok;
    use crate::agent::config::ModelAuthFacts;

    let local = tokio::task::LocalSet::new();
    local
        .run_until(async {
            let (_dir, am) = auth_manager_with_valid_token("xai-session-token");
            let (actor, _rx) = make_actor_with_method_and_credentials(
                Some(am),
                "cached_token",
                xai_chat_state::AuthType::SessionToken,
                "codex-access-token".to_string(),
            )
            .await;

            let mut chat_config = actor
                .chat_state_handle
                .get_sampling_config()
                .await
                .expect("test actor has sampling config");
            chat_config.provider = xai_grok_sampling_types::ModelProvider::Codex;
            let model = chat_config.model.clone();
            actor.chat_state_handle.update_sampling_config(chat_config);
            actor
                .model_auth_memo
                .replace(Some(crate::session::acp_session::ModelAuthMemo {
                    model_id: model,
                    facts: ModelAuthFacts {
                        byok: ModelByok::NotByok,
                        auth_scheme: Some(xai_grok_sampler::AuthScheme::XApiKey),
                        // Simulate a disk resolver that cannot see the remote
                        // catalog entry and therefore falls back to xAI.
                        provider: xai_grok_sampling_types::ModelProvider::Xai,
                    },
                    provider: None,
                }));

            let reconstructed = actor.reconstruct_full_config().await;
            assert_eq!(
                reconstructed.provider,
                xai_grok_sampling_types::ModelProvider::Codex
            );
            assert_eq!(
                reconstructed.auth_scheme,
                xai_grok_sampler::AuthScheme::Bearer,
                "live Codex provider must override stale xAI auth-scheme facts"
            );
            assert!(
                reconstructed.bearer_resolver.is_some(),
                "Codex session-token auth must retain its live OAuth resolver"
            );
            assert!(reconstructed.deployment_id.is_none());
            assert!(reconstructed.user_id.is_none());
            assert!(
                reconstructed.attribution_callback.is_none(),
                "OpenAI tokens must not flow into xAI auth attribution"
            );
        })
        .await;
}

/// Regression test: built-in Gemini models live in the live/curated
/// `GeminiModelsCatalog`, not on disk in `config.toml`. Before the fix,
/// `reconstruct_full_config()` read `auth_scheme` from disk-only
/// `model_auth_facts`, which missed and fell back to `AuthScheme::Bearer`,
/// sending `Authorization: Bearer <key>` instead of `x-goog-api-key: <key>` to
/// `/v1/interactions` and causing an immediate 401 `Authentication required`.
#[tokio::test(flavor = "current_thread")]
async fn reconstruct_full_config_preserves_gemini_x_goog_api_key_and_sends_header() {
    use axum::{Router, http::HeaderMap, response::IntoResponse, routing::post};
    use std::sync::Mutex;

    let local = tokio::task::LocalSet::new();
    local
        .run_until(async {
            let captured_headers: Arc<Mutex<Option<(Option<String>, Option<String>)>>> =
                Arc::new(Mutex::new(None));
            let captured_for_route = Arc::clone(&captured_headers);
            let app = Router::new().route(
                "/v1/interactions",
                post(move |headers: HeaderMap| {
                    let captured = Arc::clone(&captured_for_route);
                    async move {
                        let x_goog = headers
                            .get("x-goog-api-key")
                            .and_then(|v| v.to_str().ok())
                            .map(str::to_owned);
                        let auth = headers
                            .get("authorization")
                            .and_then(|v| v.to_str().ok())
                            .map(str::to_owned);
                        *captured.lock().expect("lock headers") = Some((x_goog, auth));
                        (
                            axum::http::StatusCode::OK,
                            [("content-type", "text/event-stream")],
                            "data: [DONE]\n\n",
                        )
                            .into_response()
                    }
                }),
            );
            let listener = tokio::net::TcpListener::bind("127.0.0.1:0")
                .await
                .expect("bind mock Gemini server");
            let addr = listener.local_addr().expect("local addr");
            let server = tokio::task::spawn_local(async move {
                let _ = axum::serve(listener, app).await;
            });
            let base_url = format!("http://{addr}/v1");

            let (actor, _rx) = make_actor_with_method_and_credentials(
                None,
                "xai.api_key",
                xai_chat_state::AuthType::ApiKey,
                "AIza-test-gemini-key".to_string(),
            )
            .await;

            let mut chat_config = actor
                .chat_state_handle
                .get_sampling_config()
                .await
                .expect("test actor has sampling config");
            chat_config.provider = xai_grok_sampling_types::ModelProvider::Gemini;
            chat_config.api_backend = xai_grok_sampling_types::ApiBackend::GeminiInteractions;
            chat_config.base_url = base_url.clone();
            chat_config.model = "gemini-4-hydrogen".to_owned();
            actor.chat_state_handle.update_sampling_config(chat_config);
            actor
                .rebuild_spec
                .replace_active_sampling_config(xai_grok_sampler::SamplerConfig {
                    api_key: Some("AIza-test-gemini-key".to_owned()),
                    base_url: base_url.clone(),
                    model: "gemini-4-hydrogen".to_owned(),
                    api_backend: xai_grok_sampling_types::ApiBackend::GeminiInteractions,
                    provider: xai_grok_sampling_types::ModelProvider::Gemini,
                    auth_scheme: xai_grok_sampler::AuthScheme::XGoogApiKey,
                    ..Default::default()
                });
            actor.invalidate_model_auth_memo();

            let reconstructed = actor.reconstruct_full_config().await;
            assert_eq!(
                reconstructed.provider,
                xai_grok_sampling_types::ModelProvider::Gemini
            );
            assert_eq!(
                reconstructed.api_backend,
                xai_grok_sampling_types::ApiBackend::GeminiInteractions
            );
            assert_eq!(
                reconstructed.auth_scheme,
                xai_grok_sampler::AuthScheme::XGoogApiKey,
                "live Gemini Interactions route must preserve x-goog-api-key auth scheme"
            );
            assert_eq!(
                reconstructed.api_key.as_deref(),
                Some("AIza-test-gemini-key")
            );
            assert!(reconstructed.bearer_resolver.is_none());

            let client =
                xai_grok_sampler::SamplingClient::new(reconstructed).expect("build Gemini client");
            assert_eq!(client.auth_info().auth_type, "x-goog-api-key");
            let request = xai_grok_sampling_types::ConversationRequest {
                items: vec![xai_grok_sampling_types::ConversationItem::user("ping")],
                model: Some("gemini-4-hydrogen".to_owned()),
                ..Default::default()
            };
            let _ = client
                .create_gemini_interactions_stream(request)
                .await
                .expect("mock Gemini Interactions request succeeds");
            server.abort();

            let (x_goog, auth) = captured_headers
                .lock()
                .expect("lock headers")
                .clone()
                .expect("mock server received request");
            assert_eq!(x_goog.as_deref(), Some("AIza-test-gemini-key"));
            assert_eq!(
                auth, None,
                "native Gemini Interactions requests must not send Authorization: Bearer"
            );
        })
        .await;
}

#[tokio::test(flavor = "current_thread")]
async fn reconstruct_full_config_respects_bearer_override_and_opencode_go_x_api_key() {
    let local = tokio::task::LocalSet::new();
    local
        .run_until(async {
            let (actor, _rx) = make_actor_with_method_and_credentials(
                None,
                "xai.api_key",
                xai_chat_state::AuthType::ApiKey,
                "proxy-secret".to_string(),
            )
            .await;

            // Explicit Bearer override on a custom GeminiInteractions proxy must stay Bearer.
            let mut chat_config = actor
                .chat_state_handle
                .get_sampling_config()
                .await
                .expect("test actor has sampling config");
            chat_config.provider = xai_grok_sampling_types::ModelProvider::Custom;
            chat_config.api_backend = xai_grok_sampling_types::ApiBackend::GeminiInteractions;
            chat_config.base_url = "https://proxy.example.com/v1".to_owned();
            chat_config.model = "gemini-4-hydrogen".to_owned();
            actor.chat_state_handle.update_sampling_config(chat_config);
            actor
                .rebuild_spec
                .replace_active_sampling_config(xai_grok_sampler::SamplerConfig {
                    api_key: Some("proxy-secret".to_owned()),
                    base_url: "https://proxy.example.com/v1".to_owned(),
                    model: "gemini-4-hydrogen".to_owned(),
                    api_backend: xai_grok_sampling_types::ApiBackend::GeminiInteractions,
                    provider: xai_grok_sampling_types::ModelProvider::Custom,
                    auth_scheme: xai_grok_sampler::AuthScheme::Bearer,
                    ..Default::default()
                });
            actor.invalidate_model_auth_memo();

            let reconstructed = actor.reconstruct_full_config().await;
            assert_eq!(
                reconstructed.auth_scheme,
                xai_grok_sampler::AuthScheme::Bearer
            );

            // Live OpenCode Go Messages route must preserve XApiKey.
            let mut opencode_cfg = actor
                .chat_state_handle
                .get_sampling_config()
                .await
                .expect("test actor has sampling config");
            opencode_cfg.provider = xai_grok_sampling_types::ModelProvider::OpenCodeGo;
            opencode_cfg.api_backend = xai_grok_sampling_types::ApiBackend::Messages;
            opencode_cfg.base_url = "https://opencode.ai/zen/go/v1".to_owned();
            opencode_cfg.model = "claude-sonnet-4-6".to_owned();
            actor.chat_state_handle.update_sampling_config(opencode_cfg);
            actor
                .rebuild_spec
                .replace_active_sampling_config(xai_grok_sampler::SamplerConfig {
                    api_key: Some("opencode-secret".to_owned()),
                    base_url: "https://opencode.ai/zen/go/v1".to_owned(),
                    model: "claude-sonnet-4-6".to_owned(),
                    api_backend: xai_grok_sampling_types::ApiBackend::Messages,
                    provider: xai_grok_sampling_types::ModelProvider::OpenCodeGo,
                    auth_scheme: xai_grok_sampler::AuthScheme::XApiKey,
                    ..Default::default()
                });
            actor.invalidate_model_auth_memo();

            let reconstructed = actor.reconstruct_full_config().await;
            assert_eq!(
                reconstructed.auth_scheme,
                xai_grok_sampler::AuthScheme::XApiKey
            );
        })
        .await;
}

#[tokio::test(flavor = "current_thread")]
async fn async_user_message_alias_keeps_route_metadata_during_sampler_reconstruction() {
    use crate::agent::config::{
        ConfigModelOverride, resolve_credentials, sampling_config_for_model,
    };
    use xai_grok_sampling_types::{ApiBackend, ModelProvider};

    const MODEL: &str = "test-api-message-model";
    const ALIAS: &str = "test-api-message-alias";
    const TOOL: &str = "send_user_message_async";
    tokio::task::LocalSet::new()
        .run_until(async {
            for subagent_depth in [0, 1] {
                let (gateway_tx, _gateway_rx) = mpsc::unbounded_channel();
                let (persistence_tx, _persistence_rx) = mpsc::unbounded_channel();
                let mut actor =
                    create_test_actor(0, 100_000, 85, gateway_tx, persistence_tx).await;
                Arc::get_mut(&mut actor.rebuild_spec)
                    .expect("test rebuild spec is uniquely owned")
                    .subagent_depth = subagent_depth;
                actor.auth_method_id = test_auth_method_id("xai.api_key");

                for (provider, api_backend) in [
                    (ModelProvider::Codex, ApiBackend::Responses),
                    (ModelProvider::Codex, ApiBackend::ChatCompletions),
                    (ModelProvider::Custom, ApiBackend::Responses),
                ] {
                    for opted_in in [true, false] {
                        let tools = if opted_in { vec![TOOL.into()] } else { Vec::new() };
                        let canonical_tools =
                            if opted_in { Vec::new() } else { vec![TOOL.into()] };
                        actor.models_manager.apply_custom_model_override(
                            MODEL.into(),
                            ConfigModelOverride {
                                model: Some(MODEL.into()),
                                provider: Some(ModelProvider::Codex),
                                api_backend: Some(ApiBackend::Responses),
                                use_responses_lite: Some(true),
                                experimental_supported_tools: Some(canonical_tools.clone()),
                                ..Default::default()
                            },
                        );
                        actor.models_manager.apply_custom_model_override(
                            ALIAS.into(),
                            ConfigModelOverride {
                                model: Some(MODEL.into()),
                                provider: Some(provider),
                                api_backend: Some(api_backend),
                                base_url: Some("https://api.openai.com/v1".into()),
                                api_key: Some("alias-test-api-key".into()),
                                use_responses_lite: Some(false),
                                experimental_supported_tools: Some(tools),
                                ..Default::default()
                            },
                        );
                        assert!(actor.models_manager.model_uses_responses_lite(MODEL));
                        assert_eq!(
                            actor.models_manager.model_experimental_supported_tools(MODEL),
                            canonical_tools
                        );
                        let catalog = actor.models_manager.models();
                        let alias = &catalog[ALIAS];
                        let sampling = sampling_config_for_model(
                            alias,
                            resolve_credentials(alias, None),
                            None,
                            None,
                            None,
                            None,
                        );
                        assert_eq!(sampling.model, MODEL, "sampling stores the routing slug");
                        actor.rebuild_spec.replace_active_sampling_config(sampling.clone());
                        let mut chat_config = actor
                            .chat_state_handle
                            .get_sampling_config()
                            .await
                            .expect("test actor has sampling config");
                        chat_config.model = sampling.model.clone();
                        chat_config.base_url = sampling.base_url.clone();
                        chat_config.provider = sampling.provider;
                        chat_config.api_backend = sampling.api_backend;
                        actor.chat_state_handle.update_sampling_config(chat_config);
                        actor.chat_state_handle.update_credentials(xai_chat_state::Credentials {
                            api_key: sampling.api_key.clone(),
                            auth_type: xai_chat_state::AuthType::ApiKey,
                            ..Default::default()
                        });

                        let reconstructed = actor.reconstruct_full_config().await;
                        assert!(!reconstructed.use_responses_lite);
                        assert_eq!(
                            reconstructed.experimental_supported_tools,
                            sampling.experimental_supported_tools,
                            "an alias must not inherit another route's tool metadata"
                        );
                        assert_eq!(reconstructed.api_key.as_deref(), Some("alias-test-api-key"));
                        assert!(reconstructed.bearer_resolver.is_none());
                        assert_eq!(
                            actor.local_tool_allowed_for_provider(TOOL, provider),
                            subagent_depth == 0
                                && opted_in
                                && provider == ModelProvider::Codex
                                && api_backend == ApiBackend::Responses,
                            "depth={subagent_depth}, provider={provider:?}, backend={api_backend:?}, opted_in={opted_in}"
                        );
                    }
                }
            }
        })
        .await;
}

#[test]
fn turn_auth_refresh_route_is_provider_and_provenance_aware() {
    assert_eq!(
        turn_auth_refresh_route(
            xai_grok_sampling_types::ModelProvider::Codex,
            xai_chat_state::AuthType::SessionToken,
            false,
        ),
        TurnAuthRefreshRoute::CodexOAuth,
    );
    assert_eq!(
        turn_auth_refresh_route(
            xai_grok_sampling_types::ModelProvider::Xai,
            xai_chat_state::AuthType::SessionToken,
            true,
        ),
        TurnAuthRefreshRoute::XaiSession,
    );
    assert_eq!(
        turn_auth_refresh_route(
            xai_grok_sampling_types::ModelProvider::Codex,
            xai_chat_state::AuthType::ApiKey,
            true,
        ),
        TurnAuthRefreshRoute::ConfigApiKey,
    );
    assert_eq!(
        turn_auth_refresh_route(
            xai_grok_sampling_types::ModelProvider::Xai,
            xai_chat_state::AuthType::ApiKey,
            true,
        ),
        TurnAuthRefreshRoute::XaiSession,
        "the stable xAI session gate heals a transient ApiKey classification",
    );
    assert_eq!(
        turn_auth_refresh_route(
            xai_grok_sampling_types::ModelProvider::Xai,
            xai_chat_state::AuthType::SessionToken,
            false,
        ),
        TurnAuthRefreshRoute::ConfigApiKey,
        "an inactive gate keeps session credentials away from BYOK or untrusted endpoints",
    );
    assert_eq!(
        turn_auth_refresh_route(
            xai_grok_sampling_types::ModelProvider::Kimi,
            xai_chat_state::AuthType::SessionToken,
            true,
        ),
        TurnAuthRefreshRoute::ConfigApiKey,
        "API-key-only providers never inherit a built-in session refresh",
    );
}

/// Field log 2026-08-14: a Codex OAuth 401 ("token has been invalidated")
/// was classified through the xAI `AuthManager`. A still-valid xAI session
/// made the remedy `SelfHealing` / `auth_transient`, so the pager hid the
/// re-auth banner and appended "no need to run /login" under the Codex
/// reconnect hint.
#[tokio::test(flavor = "current_thread")]
async fn codex_401_does_not_inherit_xai_self_healing_remedy() {
    let local = tokio::task::LocalSet::new();
    local
        .run_until(async {
            let (_dir, am) = auth_manager_with_valid_token("xai-session-still-valid");
            let (actor, mut persistence_rx) = make_actor_with_method_and_credentials(
                Some(am),
                "cached_token",
                xai_chat_state::AuthType::SessionToken,
                "invalidated-codex-access-token".to_string(),
            )
            .await;

            let mut chat_config = actor
                .chat_state_handle
                .get_sampling_config()
                .await
                .expect("test actor has sampling config");
            chat_config.provider = xai_grok_sampling_types::ModelProvider::Codex;
            chat_config.model = "gpt-5.6-sol".to_string();
            actor.chat_state_handle.update_sampling_config(chat_config);

            let result = actor
                .handle_sampling_failure_with_policy(auth_error(), false)
                .await;
            assert!(
                result.is_err(),
                "a Codex 401 with refresh already spent must be terminal"
            );

            let mut found = None;
            while let Ok(msg) = persistence_rx.try_recv() {
                if let PersistenceMsg::Update(SessionUpdate::Xai(notif)) = msg
                    && let XaiSessionUpdate::RetryState(RetryState::Failed {
                        error_type,
                        message,
                    }) = notif.update
                {
                    found = Some((error_type, message));
                }
            }
            let (error_type, message) = found.expect("expected RetryState::Failed");
            assert_eq!(
                error_type, "auth",
                "Codex 401 must stay `auth` so the pager shows the re-auth banner; \
                 got {error_type} (xAI SelfHealing leaks `auth_transient`)"
            );
            assert!(
                is_reauthable_failure(Some(error_type.as_str()), &message),
                "the banner gate must treat this Codex 401 as reauthable: {message}"
            );
            assert!(
                message.contains("login --codex"),
                "the terminal message must keep the Codex reconnect hint: {message}"
            );
            assert!(
                !message.contains("no need to run /login"),
                "xAI SelfHealing advice must not be appended to a Codex 401: {message}"
            );
        })
        .await;
}

#[tokio::test(flavor = "current_thread")]
async fn missing_codex_oauth_clears_any_static_authorization_fallback() {
    let local = tokio::task::LocalSet::new();
    local
        .run_until(async {
            let (actor, _rx) = make_actor_with_method_and_credentials(
                None,
                "cached_token",
                xai_chat_state::AuthType::SessionToken,
                "must-not-reach-openai".to_string(),
            )
            .await;

            actor.update_codex_chat_credentials(None).await;

            let credentials = actor.chat_state_handle.get_credentials().await;
            assert_eq!(
                credentials.auth_type,
                xai_chat_state::AuthType::SessionToken
            );
            assert!(
                credentials.api_key.is_none(),
                "missing isolated Codex auth must leave no static bearer fallback"
            );
        })
        .await;
}

#[tokio::test(flavor = "current_thread")]
async fn live_codex_session_rejects_account_identity_drift() {
    fn credentials(account: &str, user: &str, token: &str) -> crate::codex_auth::CodexCredentials {
        crate::codex_auth::CodexCredentials {
            access_token: token.to_string(),
            account_id: Some(account.to_string()),
            chatgpt_user_id: Some(user.to_string()),
            email: None,
            plan_type: Some("enterprise".to_string()),
            is_workspace_account: true,
            account_is_fedramp: false,
        }
    }

    let local = tokio::task::LocalSet::new();
    local
        .run_until(async {
            let (actor, _rx) = make_actor_with_method_and_credentials(
                None,
                "cached_token",
                xai_chat_state::AuthType::SessionToken,
                "token-a".to_string(),
            )
            .await;
            let account_a = credentials("account-a", "user-a", "token-a");
            let mut config = actor
                .chat_state_handle
                .get_sampling_config()
                .await
                .expect("test actor has sampling config");
            config.provider = xai_grok_sampling_types::ModelProvider::Codex;
            crate::codex_auth::set_oauth_identity_anchor(
                &mut config.extra_headers,
                Some(&account_a),
            );
            actor.chat_state_handle.update_sampling_config(config);

            let accepted = actor
                .update_codex_chat_credentials(Some(credentials("account-b", "user-b", "token-b")))
                .await;

            assert!(!accepted, "a running Codex session is account-bound");
            assert!(
                actor
                    .chat_state_handle
                    .get_credentials()
                    .await
                    .api_key
                    .is_none(),
                "identity drift must clear the sampler's static bearer fallback"
            );
        })
        .await;
}

#[tokio::test(flavor = "current_thread")]
async fn remote_only_codex_byok_never_inherits_xai_session_resolver() {
    use crate::agent::auth_method::ModelByok;
    use crate::agent::config::ModelAuthFacts;

    let local = tokio::task::LocalSet::new();
    local
        .run_until(async {
            let (_dir, am) = auth_manager_with_valid_token("xai-session-token");
            let (actor, _rx) = make_actor_with_method_and_credentials(
                Some(am),
                "cached_token",
                xai_chat_state::AuthType::ApiKey,
                "codex-byok-key".to_string(),
            )
            .await;

            let mut chat_config = actor
                .chat_state_handle
                .get_sampling_config()
                .await
                .expect("test actor has sampling config");
            chat_config.provider = xai_grok_sampling_types::ModelProvider::Codex;
            let model = chat_config.model.clone();
            actor.chat_state_handle.update_sampling_config(chat_config);
            actor
                .model_auth_memo
                .replace(Some(crate::session::acp_session::ModelAuthMemo {
                    model_id: model,
                    facts: ModelAuthFacts {
                        byok: ModelByok::NotByok,
                        auth_scheme: Default::default(),
                        provider: xai_grok_sampling_types::ModelProvider::Xai,
                    },
                    provider: None,
                }));

            let reconstructed = actor.reconstruct_full_config().await;
            assert_eq!(
                reconstructed.provider,
                xai_grok_sampling_types::ModelProvider::Codex
            );
            assert_eq!(reconstructed.api_key.as_deref(), Some("codex-byok-key"));
            assert!(
                reconstructed.bearer_resolver.is_none(),
                "xAI's live session resolver must never overwrite a Codex BYOK key"
            );
            assert!(reconstructed.client_identifier.is_none());
            assert!(reconstructed.deployment_id.is_none());
            assert!(reconstructed.user_id.is_none());
            assert!(reconstructed.attribution_callback.is_none());
        })
        .await;
}

/// The pre-flight refresh heals a transiently-`ApiKey` session by writing the
/// fresh session token back into `creds.api_key`.
#[tokio::test(flavor = "current_thread")]
#[serial_test::serial(attribution_emit_count)]
async fn pre_flight_refresh_heals_session_method_with_stale_api_key_auth_type() {
    let local = tokio::task::LocalSet::new();
    local
        .run_until(async {
            let (_dir, am) = auth_manager_with_valid_token("fresh-session-token");
            let (actor, _rx) = make_actor_with_method_and_credentials(
                Some(am),
                "cached_token",
                xai_chat_state::AuthType::ApiKey,
                "stale-session-jwt".to_string(),
            )
            .await;

            actor.refresh_token_if_expired().await;

            assert_eq!(
                actor
                    .chat_state_handle
                    .get_credentials()
                    .await
                    .api_key
                    .as_deref(),
                Some("fresh-session-token"),
                "session-based pre-flight refresh must heal a stale api_key with the live token"
            );
        })
        .await;
}

/// End-to-end for the frozen-gate bug: a session born on `xai.api_key` (gate
/// inactive) must adopt a later OIDC `/login` on the SAME actor -- the shared
/// `auth_method_id` handle is flipped in place (no re-spawn), so the next turn
/// wires the live bearer resolver and heals the stale key.
#[tokio::test(flavor = "current_thread")]
async fn session_born_on_api_key_recovers_after_oidc_login_without_restart() {
    let local = tokio::task::LocalSet::new();
    local
        .run_until(async {
            let (_dir, am) = auth_manager_with_valid_token("fresh-oidc-token");
            let (actor, _rx) = make_actor_with_method_and_credentials(
                Some(am),
                "xai.api_key",
                xai_chat_state::AuthType::ApiKey,
                "stale-session-jwt".to_string(),
            )
            .await;

            // Born on api_key: the gate is inactive, so no live resolver.
            assert!(
                actor
                    .reconstruct_full_config()
                    .await
                    .bearer_resolver
                    .is_none(),
                "api-key session must not use the live resolver before login"
            );

            // Simulate the agent's `authenticate` publishing an OIDC method into
            // the shared handle this running actor already holds (no re-spawn).
            actor
                .auth_method_id
                .store(Some(std::sync::Arc::new(acp::AuthMethodId::new("oidc"))));

            // The gate is recomputed each turn from the shared handle, so the
            // flip alone activates the live resolver on the very next turn --
            // no re-spawn, before any token refresh runs.
            assert!(
                actor
                    .reconstruct_full_config()
                    .await
                    .bearer_resolver
                    .is_some(),
                "flipping the shared handle activates the resolver on the next turn"
            );

            // The pre-flight refresh then heals the stale api_key with the live token.
            actor.refresh_token_if_expired().await;
            assert_eq!(
                actor
                    .chat_state_handle
                    .get_credentials()
                    .await
                    .api_key
                    .as_deref(),
                Some("fresh-oidc-token"),
                "the stale api_key must be healed with the fresh OIDC token"
            );
        })
        .await;
}

// Per-model BYOK memo (`SessionActor::model_auth_memo`): a definite cached
// status is served without recomputing, and the memo keys on `model_id`.

/// The cache-hit branch is what lets a later config parse failure (`Unknown`)
/// fall back to the last-known-good status.
#[tokio::test(flavor = "current_thread")]
async fn model_auth_memo_serves_cached_status_and_keys_on_model() {
    use crate::agent::auth_method::ModelByok;
    use crate::agent::config::ModelAuthFacts;
    let local = tokio::task::LocalSet::new();
    local
        .run_until(async {
            let (actor, _rx) = make_actor_with_method_and_credentials(
                None,
                "cached_token",
                xai_chat_state::AuthType::SessionToken,
                "k".to_string(),
            )
            .await;

            actor
                .model_auth_memo
                .replace(Some(crate::session::acp_session::ModelAuthMemo {
                    model_id: "model-a".to_string(),
                    facts: ModelAuthFacts {
                        byok: ModelByok::Byok,
                        auth_scheme: Default::default(),
                        provider: Default::default(),
                    },
                    provider: None,
                }));

            // Cache hit: served without consulting config.
            assert_eq!(actor.model_auth_facts("model-a").byok, ModelByok::Byok);

            // Different model re-resolves rather than serving the stale `Byok`.
            assert_ne!(actor.model_auth_facts("model-b").byok, ModelByok::Byok);
        })
        .await;
}

/// A session method whose active model is a genuine per-model BYOK model keeps
/// the model's own key on the wire (no live resolver).
#[tokio::test(flavor = "current_thread")]
async fn reconstruct_full_config_no_bearer_resolver_for_byok_model_on_session_method() {
    use crate::agent::auth_method::ModelByok;
    use crate::agent::config::ModelAuthFacts;
    let local = tokio::task::LocalSet::new();
    local
        .run_until(async {
            let (_dir, am) = auth_manager_with_valid_token("session-token");
            let (actor, _rx) = make_actor_with_method_and_credentials(
                Some(am),
                "cached_token",
                xai_chat_state::AuthType::SessionToken,
                "byok-key".to_string(),
            )
            .await;

            let model = actor
                .chat_state_handle
                .get_sampling_config()
                .await
                .map(|c| c.model)
                .unwrap_or_default();
            actor
                .model_auth_memo
                .replace(Some(crate::session::acp_session::ModelAuthMemo {
                    model_id: model,
                    facts: ModelAuthFacts {
                        byok: ModelByok::Byok,
                        auth_scheme: Default::default(),
                        provider: Default::default(),
                    },
                    provider: None,
                }));

            let cfg = actor.reconstruct_full_config().await;

            assert!(
                cfg.bearer_resolver.is_none(),
                "a per-model BYOK model must keep its own key even on a session method"
            );
        })
        .await;
}

/// Regression: a model-switch chokepoint must invalidate
/// the memo even when `model_id` is unchanged. Otherwise a config edit that
/// turns the current model into a per-model BYOK model on a third-party
/// `base_url` keeps serving the stale `NotByok`, leaving the gate active and
/// leaking the OIDC token cross-host.
#[tokio::test(flavor = "current_thread")]
async fn set_session_model_invalidates_byok_memo_for_same_model_id() {
    use crate::agent::auth_method::ModelByok;
    use crate::agent::config::ModelAuthFacts;
    let local = tokio::task::LocalSet::new();
    local
        .run_until(async {
            let (actor, _rx) = make_actor_with_method_and_credentials(
                None,
                "cached_token",
                xai_chat_state::AuthType::SessionToken,
                "k".to_string(),
            )
            .await;

            let model = actor
                .chat_state_handle
                .get_sampling_config()
                .await
                .map(|c| c.model)
                .unwrap_or_default();

            actor
                .model_auth_memo
                .replace(Some(crate::session::acp_session::ModelAuthMemo {
                    model_id: model.clone(),
                    facts: ModelAuthFacts {
                        byok: ModelByok::NotByok,
                        auth_scheme: Default::default(),
                        provider: Default::default(),
                    },
                    provider: None,
                }));

            // Switch to the same model_id, now a per-model BYOK model on a
            // third-party endpoint.
            let cfg = xai_grok_sampler::SamplerConfig {
                max_request_bytes: None,
                api_key: Some("byok-key".to_string()),
                base_url: "https://third-party.example/v1".to_string(),
                model: model.clone(),
                max_completion_tokens: None,
                temperature: None,
                top_p: None,
                api_backend: crate::sampling::ApiBackend::ChatCompletions,
                provider: Default::default(),
                auth_scheme: Default::default(),
                extra_headers: Default::default(),
                query_params: Default::default(),
                env_http_headers: Default::default(),
                context_window: 256_000,
                client_version: None,
                force_http1: false,
                max_retries: None,
                stream_tool_calls: false,
                idle_timeout_secs: None,
                client_identifier: None,
                reasoning_effort: None,
                service_tier: None,
                reasoning_summary: None,
                deployment_id: None,
                user_id: None,
                origin_client: None,
                attribution_callback: None,
                bearer_resolver: None,
                supports_backend_search: false,
                supports_standalone_web_search: false,
                codex_multi_agent_v2: false,
                codex_model: Default::default(),
                use_responses_lite: false,
                experimental_supported_tools: Vec::new(),
                codex_permissions: None,
                compactions_remaining: None,
                compaction_at_tokens: None,
                doom_loop_recovery: None,
                header_injector: None,
            };
            let _ = actor
                .handle_set_session_model(
                    acp::ModelId::new(model),
                    cfg,
                    false,
                    false,
                    true,
                    85,
                    None,
                    None,
                    None,
                    Vec::new(),
                )
                .await;

            assert!(
                actor.model_auth_memo.borrow().is_none(),
                "a model switch must invalidate the per-model BYOK memo so the next \
                 reconstruct recomputes under the current config"
            );
        })
        .await;
}

use crate::auth::test_counting_provider as counting_provider;

/// Seed the per-model memo so `model_auth_provider` resolves without a
/// config load.
async fn seed_provider_memo(actor: &Arc<SessionActor>, provider: crate::auth::AuthProviderRef) {
    let model = actor
        .chat_state_handle
        .get_sampling_config()
        .await
        .map(|c| c.model)
        .unwrap_or_default();
    actor
        .model_auth_memo
        .replace(Some(crate::session::acp_session::ModelAuthMemo {
            model_id: model,
            facts: crate::agent::config::ModelAuthFacts {
                byok: crate::agent::auth_method::ModelByok::Byok,
                auth_scheme: Default::default(),
                provider: xai_grok_sampling_types::ModelProvider::Xai,
            },
            provider: Some(provider),
        }));
}

/// Regression: switching from a provider-backed model to a first-party model
/// must drop the minted provider token from the chat credentials, so it can
/// never ride a later request to `api.x.ai`. Mirrors the forward direction in
/// `set_session_model_invalidates_byok_memo_for_same_model_id`.
#[tokio::test(flavor = "current_thread")]
async fn switch_to_first_party_model_drops_minted_provider_token() {
    let local = tokio::task::LocalSet::new();
    local
        .run_until(async {
            let dir = tempfile::tempdir().unwrap();
            let provider = counting_provider("hall-pass", dir.path());
            let token = provider.ensure_fresh_token(None).await.rotated().unwrap();
            assert_eq!(token, "tok-1");

            let (actor, _rx) =
                make_actor_with_auth_and_credentials(None, xai_chat_state::AuthType::ApiKey, token)
                    .await;
            seed_provider_memo(&actor, provider).await;

            let model = actor
                .chat_state_handle
                .get_sampling_config()
                .await
                .map(|c| c.model)
                .unwrap_or_default();

            let cfg = xai_grok_sampler::SamplerConfig {
                max_request_bytes: None,
                api_key: Some("session-jwt".to_string()),
                base_url: "https://api.x.ai/v1".to_string(),
                model: model.clone(),
                max_completion_tokens: None,
                temperature: None,
                top_p: None,
                api_backend: crate::sampling::ApiBackend::ChatCompletions,
                provider: Default::default(),
                auth_scheme: Default::default(),
                extra_headers: Default::default(),
                query_params: Default::default(),
                env_http_headers: Default::default(),
                context_window: 256_000,
                client_version: None,
                force_http1: false,
                max_retries: None,
                stream_tool_calls: false,
                idle_timeout_secs: None,
                client_identifier: None,
                reasoning_effort: None,
                service_tier: None,
                reasoning_summary: None,
                deployment_id: None,
                user_id: None,
                origin_client: None,
                attribution_callback: None,
                bearer_resolver: None,
                supports_backend_search: false,
                supports_standalone_web_search: false,
                codex_multi_agent_v2: false,
                codex_model: Default::default(),
                use_responses_lite: false,
                experimental_supported_tools: Vec::new(),
                codex_permissions: None,
                compactions_remaining: None,
                compaction_at_tokens: None,
                doom_loop_recovery: None,
                header_injector: None,
            };
            let _ = actor
                .handle_set_session_model(
                    acp::ModelId::new(model),
                    cfg,
                    false,
                    false,
                    true,
                    85,
                    None,
                    None,
                    None,
                    Vec::new(),
                )
                .await;

            let creds = actor.chat_state_handle.get_credentials().await;
            assert_eq!(
                creds.api_key.as_deref(),
                Some("session-jwt"),
                "switching to a first-party model must install the session credential, \
                 not the minted provider token"
            );
        })
        .await;
}

/// Arm 4c: a 401 on a provider-backed model re-mints once and resubmits.
#[tokio::test(flavor = "current_thread")]
async fn sampler_401_on_provider_model_remints_and_resubmits() {
    let local = tokio::task::LocalSet::new();
    local
        .run_until(async {
            let dir = tempfile::tempdir().unwrap();
            let provider = counting_provider("test-4c-recover", dir.path());
            let token = provider.ensure_fresh_token(None).await.rotated().unwrap();
            assert_eq!(token, "tok-1");

            let (actor, _rx) =
                make_actor_with_auth_and_credentials(None, xai_chat_state::AuthType::ApiKey, token)
                    .await;
            seed_provider_memo(&actor, provider).await;
            crate::auth::test_backdate_provider_mint(
                "test-4c-recover",
                std::time::Duration::from_secs(60),
            );

            let result = actor.handle_sampling_failure(auth_error()).await;
            assert!(
                matches!(
                    result,
                    Ok(SamplerFailureRecovery::RefreshAuthAndResubmit { .. })
                ),
                "provider 401 must re-mint and resubmit"
            );
            let creds = actor.chat_state_handle.get_credentials().await;
            assert_eq!(
                creds.api_key.as_deref(),
                Some("tok-2"),
                "chat-state credentials must carry the re-minted token"
            );
        })
        .await;
}

/// Arm 4c also fires for a bare 401 that did not classify as `Auth`-kind.
#[tokio::test(flavor = "current_thread")]
async fn sampler_non_auth_kind_401_on_provider_model_still_recovers() {
    let local = tokio::task::LocalSet::new();
    local
        .run_until(async {
            let dir = tempfile::tempdir().unwrap();
            let provider = counting_provider("test-4c-non-auth-kind", dir.path());
            let token = provider.ensure_fresh_token(None).await.rotated().unwrap();

            let (actor, _rx) =
                make_actor_with_auth_and_credentials(None, xai_chat_state::AuthType::ApiKey, token)
                    .await;
            seed_provider_memo(&actor, provider).await;
            crate::auth::test_backdate_provider_mint(
                "test-4c-non-auth-kind",
                std::time::Duration::from_secs(60),
            );

            let mut error = auth_error();
            error.kind = xai_grok_sampler::SamplingErrorKind::Api;
            let result = actor.handle_sampling_failure(error).await;
            assert!(
                matches!(
                    result,
                    Ok(SamplerFailureRecovery::RefreshAuthAndResubmit { .. })
                ),
                "a non-Auth-kind 401 on a provider model must still recover via 4c"
            );
            let creds = actor.chat_state_handle.get_credentials().await;
            assert_eq!(creds.api_key.as_deref(), Some("tok-2"));
        })
        .await;
}

/// A 401 on a request that went out with no key mints instead of
/// recovering.
#[tokio::test(flavor = "current_thread")]
async fn sampler_401_with_no_key_on_provider_model_mints_and_resubmits() {
    let local = tokio::task::LocalSet::new();
    local
        .run_until(async {
            let dir = tempfile::tempdir().unwrap();
            let provider = counting_provider("test-4c-no-key", dir.path());

            let (actor, _rx) = make_actor_with_auth_and_credentials(
                None,
                xai_chat_state::AuthType::ApiKey,
                "placeholder".to_string(),
            )
            .await;
            let mut creds = actor.chat_state_handle.get_credentials().await;
            creds.api_key = None;
            actor.chat_state_handle.update_credentials(creds);
            seed_provider_memo(&actor, provider).await;

            let result = actor.handle_sampling_failure(auth_error()).await;
            assert!(
                matches!(
                    result,
                    Ok(SamplerFailureRecovery::RefreshAuthAndResubmit { .. })
                ),
                "an unauthenticated 401 on a provider model must mint and resubmit"
            );
            let creds = actor.chat_state_handle.get_credentials().await;
            assert_eq!(creds.api_key.as_deref(), Some("tok-1"));
        })
        .await;
}

/// A provider model's 401 goes through the provider, never the session
/// refresher (4a/4b vs 4c exclusivity). The actor uses a session-based method,
/// so the gate would be active for a non-BYOK model; the BYOK memo is what
/// shadows it, which is the invariant under test.
#[tokio::test(flavor = "current_thread")]
async fn sampler_401_on_provider_model_never_refreshes_session() {
    let local = tokio::task::LocalSet::new();
    local
        .run_until(async {
            let dir = tempfile::tempdir().unwrap();
            let provider = counting_provider("test-4c-exclusive", dir.path());
            let token = provider.ensure_fresh_token(None).await.rotated().unwrap();

            let called = Arc::new(AtomicBool::new(false));
            let refresher: Arc<dyn crate::auth::refresh::TokenRefresher> =
                Arc::new(AlwaysSucceedRefresher {
                    called: called.clone(),
                });
            let (_dir, am) = auth_manager_with_refresher(refresher);
            let (actor, _rx) = make_actor_with_method_and_credentials(
                Some(am),
                "cached_token",
                xai_chat_state::AuthType::SessionToken,
                token,
            )
            .await;
            seed_provider_memo(&actor, provider).await;
            crate::auth::test_backdate_provider_mint(
                "test-4c-exclusive",
                std::time::Duration::from_secs(60),
            );

            let result = actor.handle_sampling_failure(auth_error()).await;
            assert!(
                matches!(
                    result,
                    Ok(SamplerFailureRecovery::RefreshAuthAndResubmit { .. })
                ),
                "the provider arm must recover"
            );
            assert!(
                !called.load(Ordering::SeqCst),
                "session refresh must never fire for a provider-backed model"
            );
            let creds = actor.chat_state_handle.get_credentials().await;
            assert_eq!(creds.api_key.as_deref(), Some("tok-2"));
        })
        .await;
}

/// The pre-turn mirror of the exclusivity test: a cold cache mints the
/// provider token into chat-state, and the session refresher never fires. The
/// actor uses a session-based method, so the gate would be active for a
/// non-BYOK model; the BYOK memo is what keeps the refresher silent.
#[tokio::test(flavor = "current_thread")]
async fn pre_turn_on_provider_model_never_installs_session_token() {
    let local = tokio::task::LocalSet::new();
    local
        .run_until(async {
            let dir = tempfile::tempdir().unwrap();
            let provider = counting_provider("test-preturn-exclusive", dir.path());

            let called = Arc::new(AtomicBool::new(false));
            let refresher: Arc<dyn crate::auth::refresh::TokenRefresher> =
                Arc::new(AlwaysSucceedRefresher {
                    called: called.clone(),
                });
            let (_dir, am) = auth_manager_with_refresher(refresher);
            let (actor, _rx) = make_actor_with_method_and_credentials(
                Some(am),
                "cached_token",
                xai_chat_state::AuthType::SessionToken,
                "placeholder".to_string(),
            )
            .await;
            // Cold cache: no key on the wire yet.
            let mut creds = actor.chat_state_handle.get_credentials().await;
            creds.api_key = None;
            actor.chat_state_handle.update_credentials(creds);
            seed_provider_memo(&actor, provider).await;

            actor.refresh_token_if_expired().await;

            let creds = actor.chat_state_handle.get_credentials().await;
            assert_eq!(
                creds.api_key.as_deref(),
                Some("tok-1"),
                "the cold pre-turn hook must mint the provider token"
            );
            assert!(
                !called.load(Ordering::SeqCst),
                "the session refresher must never fire for a provider-backed model"
            );
        })
        .await;
}

/// A token rejected moments after mint surfaces the 401 (fresh-mint
/// guard).
#[tokio::test(flavor = "current_thread")]
async fn sampler_401_on_fresh_provider_token_surfaces_error() {
    let local = tokio::task::LocalSet::new();
    local
        .run_until(async {
            let dir = tempfile::tempdir().unwrap();
            let provider = counting_provider("test-4c-guard", dir.path());
            let token = provider.ensure_fresh_token(None).await.rotated().unwrap();

            let (actor, _rx) = make_actor_with_auth_and_credentials(
                None,
                xai_chat_state::AuthType::ApiKey,
                token.clone(),
            )
            .await;
            seed_provider_memo(&actor, provider).await;

            let result = actor.handle_sampling_failure(auth_error()).await;
            assert!(
                result.is_err(),
                "a fresh-minted rejected token must surface the 401, not loop"
            );
            let creds = actor.chat_state_handle.get_credentials().await;
            assert_eq!(
                creds.api_key.as_deref(),
                Some(token.as_str()),
                "credentials must be unchanged when the guard blocks the re-mint"
            );
        })
        .await;
}
