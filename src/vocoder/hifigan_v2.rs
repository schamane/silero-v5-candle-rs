//! `mykyta_v2` 48-kHz HiFi-GAN/PQMF vocoder.
//!
//! Portiert `JitGenerator._forward_u` aus `mykyta_48k_upd`: `conv_pre.1`, vier
//! Upsample-Stufen `ups_u`, je drei ResBlock2-Kerne `resblocks_u`,
//! `conv_post_u` und die 4-bandige PQMF-Synthese. Der 8/16/24-kHz-Zweig
//! (`conv_pre.0`, `ups`, `resblocks`, `conv_post`) wird nicht gebraucht.
//!
//! Anders als v4_ua nutzt dieser Vocoder LeakyReLU statt SnakeBeta.

use candle_core::{Result, Tensor};
use candle_nn::ops::leaky_relu;
use candle_nn::{Conv1d, Conv1dConfig, Module, VarBuilder};

use super::hifigan_common::{LRELU_SLOPE, NUM_KERNELS, Pqmf, ResBlock, Upsample};

const FINAL_LRELU_SLOPE: f64 = 0.01;

/// Eine Upsample-Stufe: ConvTranspose und drei ResBlock2-Kerne.
struct Stage {
    upsample: Upsample,
    resblocks: [ResBlock; NUM_KERNELS],
}

/// Der 48-kHz-Pfad des `mykyta_v2`-Vocoders. Die Ausgabe ist `[batch, samples]`.
pub(crate) struct HifiGanV2 {
    conv_pre: Conv1d,
    stages: Vec<Stage>,
    conv_post: Conv1d,
    pqmf: Pqmf,
}

impl HifiGanV2 {
    pub(crate) fn load(vb: VarBuilder) -> Result<Self> {
        let conv_pre = candle_nn::conv1d(
            128,
            512,
            7,
            Conv1dConfig {
                padding: 3,
                ..Default::default()
            },
            vb.pp("conv_pre.1"),
        )?;

        // (in, out, kernel, stride, padding, output_padding)
        let ups_specs = [
            (512, 256, 6, 3, 2, 1),
            (256, 128, 10, 5, 3, 1),
            (128, 64, 10, 5, 3, 1),
            (64, 64, 4, 2, 1, 0),
        ];
        let mut stages = Vec::with_capacity(ups_specs.len());
        for (index, (in_channels, out_channels, kernel, stride, padding, output_padding)) in
            ups_specs.into_iter().enumerate()
        {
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
                resblocks,
            });
        }

        let conv_post = candle_nn::conv1d(
            64,
            4,
            7,
            Conv1dConfig {
                padding: 3,
                ..Default::default()
            },
            vb.pp("conv_post_u"),
        )?;
        let pqmf = Pqmf::load(vb.pp("pqmf_layer"))?;

        Ok(Self {
            conv_pre,
            stages,
            conv_post,
            pqmf,
        })
    }

    pub(crate) fn forward(&self, mel: &Tensor) -> Result<Tensor> {
        let mut x = self.conv_pre.forward(mel)?;
        for stage in &self.stages {
            x = leaky_relu(&x, LRELU_SLOPE)?;
            x = stage.upsample.forward(&x)?;
            let mut sum = stage.resblocks[0].forward(&x)?;
            for resblock in &stage.resblocks[1..] {
                sum = sum.add(&resblock.forward(&x)?)?;
            }
            x = sum.affine(1.0 / NUM_KERNELS as f64, 0.0)?;
        }
        x = leaky_relu(&x, FINAL_LRELU_SLOPE)?;
        x = self.conv_post.forward(&x)?;
        self.pqmf.synthesis(&x)?.squeeze(1)
    }
}
