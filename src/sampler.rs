use candle_core::Tensor;
use candle_transformers::generation::{LogitsProcessor, Sampling};

pub trait TokenSampler: Send {
    fn sample(&mut self, logits: &Tensor) -> candle_core::Result<u32>;
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum SamplingMode {
    Greedy,
    Temperature { temperature: f64 },
    TopK { k: usize, temperature: f64 },
    TopP { p: f64, temperature: f64 },
    TopKThenTopP { k: usize, p: f64, temperature: f64 },
}

impl SamplingMode {
    fn into_candle(self) -> Sampling {
        match self {
            Self::Greedy => Sampling::ArgMax,
            Self::Temperature { temperature } => Sampling::All { temperature },
            Self::TopK { k, temperature } => Sampling::TopK { k, temperature },
            Self::TopP { p, temperature } => Sampling::TopP { p, temperature },
            Self::TopKThenTopP { k, p, temperature } => Sampling::TopKThenTopP { k, p, temperature }
        }
    }

    fn validate(self) -> anyhow::Result<()> {
        let validate_temperature = |temperature: f64| {
            anyhow::ensure!(
                temperature.is_finite() && temperature > 0.0,
                "temperature must be finite and greater than zero"
            );
            Ok(())
        };
        let validate_top_k = |k: usize| {
            anyhow::ensure!(k > 0, "top-k must be greater than zero");
            Ok(())
        };
        let validate_top_p = |p: f64| {
            anyhow::ensure!(
                p.is_finite() && p > 0.0 && p <= 1.0,
                "top-p must be in (0, 1]"
            );
            Ok(())
        };

        match self {
            Self::Greedy => Ok(()),
            Self::Temperature { temperature } => validate_temperature(temperature),
            Self::TopK { k, temperature } => {
                validate_top_k(k)?;
                validate_temperature(temperature)
            }
            Self::TopP { p, temperature } => {
                validate_top_p(p)?;
                validate_temperature(temperature)
            }
            Self::TopKThenTopP { k, p, temperature } => {
                validate_top_k(k)?;
                validate_top_p(p)?;
                validate_temperature(temperature)
            }
        }
    }
}

pub struct Sampler {
    logits_processor: LogitsProcessor,
}

impl Sampler {
    pub fn new(mode: SamplingMode, seed: u64) -> anyhow::Result<Self> {
        mode.validate()?;
        Ok(Self {
            logits_processor: LogitsProcessor::from_sampling(seed, mode.into_candle()),
        })
    }
}

impl TokenSampler for Sampler {
    fn sample(&mut self, logits: &Tensor) -> candle_core::Result<u32> {
        self.logits_processor.sample(logits)
    }
}

#[cfg(test)]
mod tests {
    use super::{Sampler, SamplingMode, TokenSampler};
    use candle_core::{Device, Tensor};

    #[test]
    fn greedy_sampling_selects_highest_logit() {
        let mut sampler = Sampler::new(SamplingMode::Greedy, 0).unwrap();
        let logits = Tensor::new(&[1.0f32, 4.0, 2.0], &Device::Cpu).unwrap();

        assert_eq!(sampler.sample(&logits).unwrap(), 1);
    }

    #[test]
    fn rejects_invalid_sampling_parameters() {
        assert!(Sampler::new(SamplingMode::Temperature { temperature: 0.0 }, 0).is_err());
        assert!(
            Sampler::new(
                SamplingMode::TopK {
                    k: 0,
                    temperature: 1.0,
                },
                0
            )
            .is_err()
        );
        assert!(
            Sampler::new(
                SamplingMode::TopP {
                    p: 1.1,
                    temperature: 1.0,
                },
                0
            )
            .is_err()
        );
    }
}
