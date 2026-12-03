//! Checks that provider `query_params` and `env_http_headers` reach the
//! outgoing request.

mod support;

use std::sync::{Arc, Mutex};

use axum::Router;
use axum::http::{HeaderMap, Uri};
use axum::routing::post;
use tokio::net::TcpListener;
use xai_grok_sampler::SamplingClient;

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn request_carries_query_params_and_env_http_headers() {
    // A unique name avoids clashing with other tests that read the process
    // environment; the surrounding whitespace exercises value trimming.
    let env_var = "XAI_SAMPLER_TEST_TENANT_TOKEN";
    unsafe { std::env::set_var(env_var, "  tenant-secret\n") };

    let captured: Arc<Mutex<Option<(String, HeaderMap)>>> = Arc::new(Mutex::new(None));
    let sink = Arc::clone(&captured);
    let app = Router::new().route(
        "/v1/chat/completions",
        post(move |uri: Uri, headers: HeaderMap| {
            let sink = Arc::clone(&sink);
            async move {
                *sink.lock().unwrap() =
                    Some((uri.query().unwrap_or_default().to_string(), headers));
                "{}"
            }
        }),
    );
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    tokio::spawn(async move {
        let _ = axum::serve(listener, app).await;
    });

    // The base URL already carries `api-version`; a configured value must
    // replace it (not duplicate), keep unrelated keys, and percent-encode.
    let base_url = format!("http://{addr}/v1?api-version=old&keep=1");
    let mut cfg = support::test_config(&base_url, "test-key");
    cfg.query_params
        .insert("api-version".into(), "2026-07-22".into());
    cfg.query_params.insert("tenant".into(), "a b".into());
    cfg.env_http_headers
        .insert("x-tenant-token".into(), env_var.into());

    let client = SamplingClient::new(cfg).expect("client builds");
    support::send_one(&client).await;
    unsafe { std::env::remove_var(env_var) };

    let (query, headers) = captured.lock().unwrap().take().expect("request captured");
    assert_eq!(query.matches("api-version=").count(), 1, "query: {query}");
    assert!(query.contains("api-version=2026-07-22"), "query: {query}");
    assert!(!query.contains("api-version=old"), "query: {query}");
    assert!(query.contains("keep=1"), "query: {query}");
    assert!(
        query.contains("tenant=a%20b") || query.contains("tenant=a+b"),
        "query: {query}"
    );
    assert_eq!(headers.get("x-tenant-token").unwrap(), "tenant-secret");
}

/// Spawn a server whose chat endpoint 307-redirects to a second server and
/// return how many requests reached the redirect target and whether any of
/// them carried the API key.
async fn redirect_target_hits(
    provider: xai_grok_sampling_types::ModelProvider,
    backend: xai_grok_sampling_types::ApiBackend,
) -> (usize, bool) {
    use axum::http::{StatusCode, header::LOCATION};
    use axum::response::IntoResponse;

    let path = match backend {
        xai_grok_sampling_types::ApiBackend::Responses => "/v1/responses",
        _ => "/v1/chat/completions",
    };

    let hits: Arc<Mutex<Vec<HeaderMap>>> = Arc::new(Mutex::new(Vec::new()));
    let sink = Arc::clone(&hits);
    let target = Router::new().route(
        path,
        post(move |headers: HeaderMap| {
            let sink = Arc::clone(&sink);
            async move {
                sink.lock().unwrap().push(headers);
                "{}"
            }
        }),
    );
    let target_listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let target_addr = target_listener.local_addr().unwrap();
    tokio::spawn(async move {
        let _ = axum::serve(target_listener, target).await;
    });

    let location = format!("http://localhost:{}{}", target_addr.port(), path);
    let origin = Router::new().route(
        path,
        post(move || {
            let location = location.clone();
            async move { (StatusCode::TEMPORARY_REDIRECT, [(LOCATION, location)]).into_response() }
        }),
    );
    let origin_listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let origin_addr = origin_listener.local_addr().unwrap();
    tokio::spawn(async move {
        let _ = axum::serve(origin_listener, origin).await;
    });

    let mut cfg = support::test_config(&format!("http://{origin_addr}/v1"), "redirect-secret");
    cfg.provider = provider;
    cfg.api_backend = backend;
    cfg.auth_scheme = xai_grok_sampler::AuthScheme::XApiKey;
    let client = SamplingClient::new(cfg).expect("client builds");
    match backend {
        xai_grok_sampling_types::ApiBackend::Responses => {
            let req = xai_grok_sampling_types::ConversationRequest {
                items: vec![xai_grok_sampling_types::ConversationItem::user("hi")],
                ..Default::default()
            };
            let _ = client.conversation_stream_responses(req).await;
        }
        _ => {
            support::send_one(&client).await;
        }
    }

    let hits = hits.lock().unwrap();
    let leaked = hits.iter().any(|headers| {
        headers
            .values()
            .any(|value| value.to_str().is_ok_and(|v| v.contains("redirect-secret")))
    });
    (hits.len(), leaked)
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn all_providers_never_follow_redirects_with_credentials() {
    use xai_grok_sampling_types::{ApiBackend, ModelProvider};

    for (provider, backend) in [
        (ModelProvider::Xai, ApiBackend::ChatCompletions),
        (ModelProvider::Codex, ApiBackend::Responses),
        (ModelProvider::Gemini, ApiBackend::ChatCompletions),
        (ModelProvider::OpenCodeGo, ApiBackend::ChatCompletions),
        (ModelProvider::Custom, ApiBackend::ChatCompletions),
    ] {
        let (hits, leaked) = redirect_target_hits(provider, backend).await;
        assert_eq!(
            hits, 0,
            "{provider:?} sampling must not follow HTTP 3xx redirects"
        );
        assert!(
            !leaked,
            "{provider:?} must never forward credentials to a redirect target"
        );
    }
}
