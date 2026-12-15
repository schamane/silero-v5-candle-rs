//! v4_ua HiFi-GAN/PQMF vocoder (48 kHz path only).
//!
//! Portiert `JitGenerator._forward_u` aus dem ukrainischen `v4_ua`-Paket:
//! `conv_pre.1`, vier Upsample-Stufen mit SnakeBeta, je drei ResBlock2-Kerne,
//! `activation_post`, `conv_post_u` und die 4-bandige PQMF-Synthese. Die
//! 8/24-kHz-Zweige und der `num_kernels`-Fusionscode werden nicht gebraucht.

use candle_core::{Result, Tensor};
use candle_nn::{Conv1d, Conv1dConfig, Module, VarBuilder};

use super::hifigan_common::{NUM_KERNELS, Pqmf, ResBlock, Upsample};

const SNAKE_EPS: f64 = 1e-9;

/// `SnakeBeta` mit `alpha_logscale=True`.
struct SnakeBeta {
    alpha: Tensor,
    /// `1 / (beta + SNAKE_EPS)`, einmal beim Laden berechnet.
    inv_beta: Tensor,
}

impl SnakeBeta {
    fn load(vb: VarBuilder, channels: usize, path: &str) -> Result<Self> {
        let vb = vb.pp(path);
        let alpha = vb
            .get((channels,), "alpha")?
            .exp()?
            .reshape((1, channels, 1))?;
        let inv_beta = vb
            .get((channels,), "beta")?
            .exp()?
            .affine(1.0, SNAKE_EPS)?
            .recip()?
            .reshape((1, channels, 1))?;
        Ok(Self { alpha, inv_beta })
    }

    fn forward(&self, x: &Tensor) -> Result<Tensor> {
        let sin = x.broadcast_mul(&self.alpha)?.sin()?.sqr()?;
        x.broadcast_add(&sin.broadcast_mul(&self.inv_beta)?)
    }
}

/// Eine Upsample-Stufe: SnakeBeta, ConvTranspose und drei ResBlock2-Kerne.
struct Stage {
    upsample: Upsample,
    activation: SnakeBeta,
    resblocks: [ResBlock; NUM_KERNELS],
}

/// Der 48-kHz-Pfad des v4-Vocoders. Die Ausgabe ist `[batch, samples]`.
pub(crate) struct HifiGan {
    conv_pre: Conv1d,
    stages: Vec<Stage>,
    conv_post: Conv1d,
    activation_post: SnakeBeta,
    pqmf: Pqmf,
}

impl HifiGan {
    pub(crate) fn load(vb: VarBuilder) -> Result<Self> {
        let conv_pre = candle_nn::conv1d(
            128,
            128,
            7,
            Conv1dConfig {
                padding: 3,
                ..Default::default()
            },
            vb.pp("conv_pre.1"),
        )?;

        // (in, out, kernel, stride, padding, output_padding)
        let ups_specs = [
            (128, 64, 6, 3, 2, 1),
            (64, 32, 10, 5, 3, 1),
            (32, 16, 10, 5, 3, 1),
            (16, 16, 4, 2, 1, 0),
        ];
        let mut stages = Vec::with_capacity(ups_specs.len());
        for (index, (in_channels, out_channels, kernel, stride, padding, output_padding)) in
            ups_specs.into_iter().enumerate()
        {
            let activation =
                SnakeBeta::load(vb.clone(), in_channels, &format!("activation_ups.{index}"))?;
            let upsample = Upsample::load(
                vb.pp(format!("ups_u.{index}")),
                in_channels,
                out_channels,
                kernel,
                stride,
                padding,
                output_padding,
            )?;
            let base = index * NUM_KERNELS;
            let resblocks = [
                ResBlock::load(vb.pp(format!("resblocks_u.{base}")), out_channels, 3)?,
                ResBlock::load(vb.pp(format!("resblocks_u.{}", base + 1)), out_channels, 7)?,
                ResBlock::load(vb.pp(format!("resblocks_u.{}", base + 2)), out_channels, 11)?,
            ];
            stages.push(Stage {
                upsample,
                activation,
                resblocks,
            });
        }

        let conv_post = candle_nn::conv1d(
            16,
            4,
            7,
            Conv1dConfig {
                padding: 3,
                ..Default::default()
            },
            vb.pp("conv_post_u"),
        )?;
        let activation_post = SnakeBeta::load(vb.clone(), 16, "activation_post")?;
        let pqmf = Pqmf::load(vb.pp("pqmf_layer"))?;

        Ok(Self {
            conv_pre,
            stages,
            conv_post,
            activation_post,
            pqmf,
        })
    }

    pub(crate) fn forward(&self, mel: &Tensor) -> Result<Tensor> {
        let mut x = self.conv_pre.forward(mel)?;
        for stage in &self.stages {
            x = stage.activation.forward(&x)?;
            x = stage.upsample.forward(&x)?;
            let mut sum = stage.resblocks[0].forward(&x)?;
            for resblock in &stage.resblocks[1..] {
                sum = sum.add(&resblock.forward(&x)?)?;
            }
            x = sum.affine(1.0 / NUM_KERNELS as f64, 0.0)?;
        }
        x = self.activation_post.forward(&x)?;
        x = self.conv_post.forward(&x)?;
        self.pqmf.synthesis(&x)?.squeeze(1)
    }
}
