use axum::{
    Json, Router,
    extract::State,
    http::StatusCode,
    response::{IntoResponse, Response},
    routing::{get, post},
};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};

use super::state::AppState;

pub fn router(state: AppState) -> Router {
    Router::new()
        .route("/", get(index))
        .route("/health", get(health))
        .route("/generate", post(generate))
        .with_state(state)
}

async fn index() -> Json<Value> {
    Json(json!({
        "service": "yaie",
        "message": "Hello, World!"
    }))
}

async fn health() -> Json<Value> {
    Json(json!({ "status": "ok" }))
}

#[derive(Deserialize)]
pub struct GenerateRequest {
    pub prompt: String,
}

#[derive(Serialize)]
pub struct GenerateResponse {
    pub text: String,
}

async fn generate(
    State(state): State<AppState>,
    Json(request): Json<GenerateRequest>,
) -> Result<Json<GenerateResponse>, ApiError> {
    eprintln!("received API request with prompt: {}", request.prompt);
    validate_prompt(&request.prompt)?;
    let prompt = format_tinyllama_chat_prompt(&request.prompt);
    let text = state
        .scheduler
        .generate(prompt)
        .await
        .map_err(ApiError::Internal)?;

    Ok(Json(GenerateResponse { text }))
}

fn format_tinyllama_chat_prompt(prompt: &str) -> String {
    format!("<|user|>\n{prompt}</s>\n<|assistant|>")
}

fn validate_prompt(prompt: &str) -> Result<(), ApiError> {
    if prompt.trim().is_empty() {
        Err(ApiError::InvalidPrompt)
    } else {
        Ok(())
    }
}

enum ApiError {
    InvalidPrompt,
    Internal(anyhow::Error),
}

impl IntoResponse for ApiError {
    fn into_response(self) -> Response {
        let (status, message) = match self {
            Self::InvalidPrompt => (StatusCode::BAD_REQUEST, "prompt must not be empty"),
            Self::Internal(error) => {
                eprintln!("inference request failed: {error:#}");
                (StatusCode::INTERNAL_SERVER_ERROR, "inference failed")
            }
        };

        (status, Json(json!({ "error": message }))).into_response()
    }
}

#[cfg(test)]
mod tests {
    use super::{ApiError, format_tinyllama_chat_prompt, validate_prompt};

    #[test]
    fn formats_user_prompt_with_assistant_generation_prefix() {
        assert_eq!(
            format_tinyllama_chat_prompt("hello"),
            "<|user|>\nhello</s>\n<|assistant|>"
        );
    }

    #[test]
    fn rejects_whitespace_only_prompt() {
        assert!(matches!(
            validate_prompt(" \t\n"),
            Err(ApiError::InvalidPrompt)
        ));
    }

    #[test]
    fn accepts_non_empty_prompt() {
        assert!(validate_prompt("hello").is_ok());
    }
}
