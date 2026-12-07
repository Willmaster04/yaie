use crate::{executor::generate_text, loader::LoadedModel, sampler::TokenSampler};

const QUEUE_CAPACITY: usize = 32;
const MAX_NEW_TOKENS: usize = 100;

struct InferenceRequest {
    prompt: String,
    response: tokio::sync::oneshot::Sender<anyhow::Result<String>>,
}

#[derive(Clone)]
pub struct Scheduler {
    sender: tokio::sync::mpsc::Sender<InferenceRequest>,
}

impl Scheduler {
    pub fn new(loaded: LoadedModel, mut sampler: Box<dyn TokenSampler>) -> Self {
        let (sender, mut receiver) = tokio::sync::mpsc::channel::<InferenceRequest>(QUEUE_CAPACITY);

        tokio::task::spawn_blocking(move || {
            while let Some(request) = receiver.blocking_recv() {
                let result = generate_text(&loaded, &request.prompt, MAX_NEW_TOKENS, &mut *sampler);
                let _ = request.response.send(result);
            }
        });

        Self { sender }
    }

    pub async fn generate(&self, prompt: String) -> anyhow::Result<String> {
        let (response, receiver) = tokio::sync::oneshot::channel();
        self.sender
            .send(InferenceRequest { prompt, response })
            .await
            .map_err(|_| anyhow::anyhow!("inference worker is unavailable"))?;
        receiver
            .await
            .map_err(|_| anyhow::anyhow!("inference worker dropped the response"))?
    }
}

// Should batch requests
