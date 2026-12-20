// SPDX-License-Identifier: Apache-2.0

//! The frontend's HTTP routes, as a host's router serves them.

mod support;

use std::sync::Arc;

use axum::body::Body;
use axum::http::Request;
use http_body_util::BodyExt as _;
use tower::ServiceExt as _;
use vllm_riva_frontend::http::{FrontendSlot, router};
use vllm_riva_frontend::{Frontend, FrontendConfig};

use crate::support::{Scripted, ScriptedFactory};

async fn get(slot: &FrontendSlot, path: &str) -> String {
    let request = Request::get(path).body(Body::empty()).unwrap();
    let response = router(slot.clone()).oneshot(request).await.unwrap();
    let status = response.status().as_u16();
    let body = response.into_body().collect().await.unwrap().to_bytes();
    format!("{status} {}", String::from_utf8_lossy(&body))
}

#[tokio::test]
async fn operational_routes_answer_before_and_after_the_frontend_serves() {
    let slot = FrontendSlot::default();
    let mut answers = Vec::new();
    for path in ["health/ready", "health/live", "version", "metadata"] {
        answers.push(get(&slot, &format!("/plugins/riva/v1/{path}")).await);
    }
    let config = FrontendConfig {
        pin: "0123abcd".to_owned(),
        ..FrontendConfig::default()
    };
    slot.set(Frontend::new(
        config,
        "nemotron",
        Arc::new(ScriptedFactory(Arc::new(Scripted::new()))),
    ));
    for path in ["health/ready", "metadata"] {
        answers.push(get(&slot, &format!("/plugins/riva/v1/{path}")).await);
    }
    answers.push(get(&slot, "/v1/health/ready").await);

    expect_test::expect![[r#"
        [
            "503 {\"message\":\"not ready\",\"object\":\"health.response\",\"status\":\"not_ready\"}",
            "200 {\"message\":\"live\",\"object\":\"health.response\",\"status\":\"live\"}",
            "200 {\"api\":\"v1\",\"release\":\"0.1.0\"}",
            "503 {\"message\":\"not ready\",\"object\":\"health.response\",\"status\":\"not_ready\"}",
            "200 {\"message\":\"ready\",\"object\":\"health.response\",\"status\":\"ready\"}",
            "200 {\"assetInfo\":[],\"licenseInfo\":{},\"modelInfo\":[{\"modelUrl\":\"\",\"shortName\":\"nemotron\"}],\"provenance\":{\"image\":\"unspecified\",\"pin\":\"0123abcd\",\"precision_policy\":\"fp32-bringup-v1\",\"resampler\":\"scipy-poly-v1\"},\"repository_override\":\"\",\"version\":\"0.1.0\"}",
            "404 ",
        ]
    "#]]
    .assert_debug_eq(&answers);
}
