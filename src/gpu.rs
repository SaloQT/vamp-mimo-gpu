//! Cross-vendor GPU MIMO detector engine using `wgpu` (Vulkan / DX12 / Metal).
//!
//! Runs the entire receiver chain on GPU:
//!   1. `compute_gram`: `G = A^T A` per channel (supports rectangular `m x n`)
//!   2. `jacobi_eigen`: Parallel round-robin cyclic Jacobi `G = V diag(lam) V^T`
//!   3. `compute_rhs`: `b = A^T y` and `||y||^2` per OFDM symbol
//!   4. `vamp_ml_detect` or `mmse_detect`: Fused VAMP + local-ML + calibrated soft LLRs

use std::time::{Duration, Instant};

use anyhow::{Context, Result, ensure};
use bytemuck::{Pod, Zeroable};
use wgpu::util::DeviceExt;

use crate::constellation::Constellation;

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct GramParams {
    m: u32,
    n: u32,
    num_channels: u32,
    num_symbols: u32,
    syms_per_channel: u32,
    _pad0: u32,
    _pad1: u32,
    _pad2: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct EigParams {
    n: u32,
    num_channels: u32,
    max_sweeps: u32,
    _pad0: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct LanczosParams {
    n: u32,
    num_channels: u32,
    _pad0: u32,
    _pad1: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct DetectParams {
    m: u32,
    n: u32,
    num_symbols: u32,
    syms_per_channel: u32,
    constellation_id: u32,
    subcube_k: u32,
    sigma_w2: f32,
    _pad0: u32,
}

/// Metadata about the active GPU device.
#[derive(Debug, Clone)]
pub struct GpuInfo {
    pub name: String,
    pub backend: String,
    pub device_type: String,
    pub max_storage_binding_mb: u64,
    pub max_workgroup_storage_kb: u32,
}

/// Output + detailed wall-clock breakdown of a batched GPU detection run.
#[derive(Debug, Clone)]
pub struct GpuBatchOutput {
    pub bits: Vec<u8>,
    pub llrs: Vec<f32>,
    /// Time for `Gram + Jacobi eigen` on GPU (channel precompute, amortized over OFDM slot).
    pub precompute_time: Duration,
    /// Time for `RHS + detector kernel` on GPU (per-symbol detection cost).
    pub detect_time: Duration,
    /// Time to read back hard bits + soft LLRs from VRAM to host RAM.
    pub readback_time: Duration,
}

async fn compile_wgsl(device: &wgpu::Device, label: &str, src: &str) -> Result<wgpu::ShaderModule> {
    let scope = device.push_error_scope(wgpu::ErrorFilter::Validation);
    let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some(label),
        source: wgpu::ShaderSource::Wgsl(src.into()),
    });
    let info = module.get_compilation_info().await;
    let err = scope.pop().await;
    if err.is_some()
        || info
            .messages
            .iter()
            .any(|m| m.message_type == wgpu::CompilationMessageType::Error)
    {
        let mut msg = format!("WGSL error in {label}:\n");
        for m in &info.messages {
            if let Some(loc) = m.location {
                msg.push_str(&format!(
                    "  line {} col {}: {}\n",
                    loc.line_number, loc.line_position, m.message
                ));
            } else {
                msg.push_str(&format!("  {}\n", m.message));
            }
        }
        if let Some(e) = err {
            msg.push_str(&format!("  wgpu: {e}\n"));
        }
        anyhow::bail!(msg);
    }
    Ok(module)
}

/// Which GPU solver backend to dispatch.
#[derive(Debug, Clone, Copy, PartialEq, Eq, clap::ValueEnum)]
pub enum SolverBackend {
    /// Matrix-free Lanczos-trace + Preconditioned CG-VAMP (O(K*N^2) precompute, N <= 256).
    CgVamp,
    /// Exact Cyclic Jacobi eigensolver + Eigen-VAMP (O(N^3) precompute, even N <= 128).
    EigenVamp,
}

/// Persistent GPU compute pipelines compiled once at startup.
pub struct GpuMimoEngine {
    device: wgpu::Device,
    queue: wgpu::Queue,
    pub info: GpuInfo,
    gram_pipeline: wgpu::ComputePipeline,
    rhs_pipeline: wgpu::ComputePipeline,
    eig_lds_pipeline: wgpu::ComputePipeline,
    eig_pipeline: wgpu::ComputePipeline,
    lanczos_pipeline: wgpu::ComputePipeline,
    mmse_pipeline: wgpu::ComputePipeline,
    mmse_cg_pipeline: wgpu::ComputePipeline,
    vamp_ml_pipeline: wgpu::ComputePipeline,
    cg_vamp_ml_pipeline: wgpu::ComputePipeline,
}

impl GpuMimoEngine {
    /// Initialize the best available high-performance GPU (Vulkan / DX12 / Metal).
    pub fn new() -> Result<Self> {
        pollster::block_on(Self::new_async())
    }

    async fn new_async() -> Result<Self> {
        let instance = wgpu::Instance::new(wgpu::InstanceDescriptor {
            backends: wgpu::Backends::VULKAN | wgpu::Backends::DX12 | wgpu::Backends::METAL,
            ..wgpu::InstanceDescriptor::new_without_display_handle()
        });

        let adapter = instance
            .request_adapter(&wgpu::RequestAdapterOptions {
                power_preference: wgpu::PowerPreference::HighPerformance,
                compatible_surface: None,
                force_fallback_adapter: false,
                ..Default::default()
            })
            .await
            .context("Failed to find a Vulkan/DX12/Metal GPU adapter")?;

        let adapter_info = adapter.get_info();
        let adapter_limits = adapter.limits();

        let limits = wgpu::Limits {
            max_storage_buffer_binding_size: adapter_limits
                .max_storage_buffer_binding_size
                .min(1024 * 1024 * 1024),
            max_buffer_size: adapter_limits.max_buffer_size.min(1024 * 1024 * 1024),
            max_compute_workgroup_storage_size: adapter_limits.max_compute_workgroup_storage_size,
            max_storage_buffers_per_shader_stage: adapter_limits
                .max_storage_buffers_per_shader_stage
                .max(8),
            ..Default::default()
        };

        let (device, queue) = adapter
            .request_device(&wgpu::DeviceDescriptor {
                label: Some("vamp-mimo-gpu-device"),
                required_features: wgpu::Features::empty(),
                required_limits: limits.clone(),
                memory_hints: wgpu::MemoryHints::Performance,
                ..Default::default()
            })
            .await
            .context("Failed to request GPU device")?;

        let gram_shader = compile_wgsl(
            &device,
            "gram_rhs.wgsl",
            include_str!("../shaders/gram_rhs.wgsl"),
        )
        .await?;
        let eig_lds_shader = compile_wgsl(
            &device,
            "sym_eig_lds.wgsl",
            include_str!("../shaders/sym_eig_lds.wgsl"),
        )
        .await?;
        let eig_shader = compile_wgsl(
            &device,
            "sym_eig.wgsl",
            include_str!("../shaders/sym_eig.wgsl"),
        )
        .await?;
        let lanczos_shader = compile_wgsl(
            &device,
            "lanczos_trace.wgsl",
            include_str!("../shaders/lanczos_trace.wgsl"),
        )
        .await?;
        let mmse_shader = compile_wgsl(
            &device,
            "mmse_gpu.wgsl",
            include_str!("../shaders/mmse_gpu.wgsl"),
        )
        .await?;
        let vamp_shader = compile_wgsl(
            &device,
            "vamp_ml_gpu.wgsl",
            include_str!("../shaders/vamp_ml_gpu.wgsl"),
        )
        .await?;
        let cg_vamp_shader = compile_wgsl(
            &device,
            "cg_vamp_ml_gpu.wgsl",
            include_str!("../shaders/cg_vamp_ml_gpu.wgsl"),
        )
        .await?;

        let mk_pipe = |label: &str, module: &wgpu::ShaderModule, entry: &str| {
            device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some(label),
                layout: None,
                module,
                entry_point: Some(entry),
                compilation_options: wgpu::PipelineCompilationOptions::default(),
                cache: None,
            })
        };

        let gram_pipeline = mk_pipe("compute_gram", &gram_shader, "compute_gram");
        let rhs_pipeline = mk_pipe("compute_rhs", &gram_shader, "compute_rhs");
        let eig_lds_pipeline = mk_pipe("jacobi_eigen_lds", &eig_lds_shader, "jacobi_eigen_lds");
        let eig_pipeline = mk_pipe("jacobi_eigen", &eig_shader, "jacobi_eigen");
        let lanczos_pipeline = mk_pipe(
            "compute_lanczos_trace",
            &lanczos_shader,
            "compute_lanczos_trace",
        );
        let mmse_pipeline = mk_pipe("mmse_detect", &mmse_shader, "mmse_detect");
        let mmse_cg_pipeline = mk_pipe("mmse_cg_detect", &cg_vamp_shader, "mmse_cg_detect");
        let vamp_ml_pipeline = mk_pipe("vamp_ml_detect", &vamp_shader, "vamp_ml_detect");
        let cg_vamp_ml_pipeline =
            mk_pipe("cg_vamp_ml_detect", &cg_vamp_shader, "cg_vamp_ml_detect");

        let info = GpuInfo {
            name: adapter_info.name,
            backend: format!("{:?}", adapter_info.backend),
            device_type: format!("{:?}", adapter_info.device_type),
            max_storage_binding_mb: limits.max_storage_buffer_binding_size / (1024 * 1024),
            max_workgroup_storage_kb: limits.max_compute_workgroup_storage_size / 1024,
        };

        Ok(Self {
            device,
            queue,
            info,
            gram_pipeline,
            rhs_pipeline,
            eig_lds_pipeline,
            eig_pipeline,
            lanczos_pipeline,
            mmse_pipeline,
            mmse_cg_pipeline,
            vamp_ml_pipeline,
            cg_vamp_ml_pipeline,
        })
    }

    fn sync(&self) -> Result<()> {
        self.device
            .poll(wgpu::PollType::Wait {
                submission_index: None,
                timeout: None,
            })
            .context("GPU poll failed")?;
        Ok(())
    }

    fn readback_vec<T: Pod>(&self, src: &wgpu::Buffer, count: usize) -> Result<Vec<T>> {
        let byte_len = (count * std::mem::size_of::<T>()) as u64;
        let staging = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("readback-staging"),
            size: byte_len,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let mut enc = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("readback-copy"),
            });
        enc.copy_buffer_to_buffer(src, 0, &staging, 0, byte_len);
        self.queue.submit(Some(enc.finish()));

        let slice = staging.slice(..);
        let (tx, rx) = std::sync::mpsc::channel();
        slice.map_async(wgpu::MapMode::Read, move |res| {
            let _ = tx.send(res);
        });
        self.sync()?;
        rx.recv()
            .context("Readback channel closed")?
            .context("Buffer map_async failed")?;

        let data = slice
            .get_mapped_range()
            .context("Failed to read mapped GPU buffer")?;
        let out: Vec<T> = bytemuck::cast_slice(&data).to_vec();
        drop(data);
        staging.unmap();
        Ok(out)
    }

    /// Run Gram + Cyclic Jacobi Eigensolver on GPU and return `(G, V, lam)` for
    /// accuracy verification against the CPU f64 reference.
    pub fn debug_eigen_batch(
        &self,
        a_mats: &[f32],
        m: usize,
        n: usize,
        num_channels: usize,
        max_sweeps: u32,
    ) -> Result<(Vec<f32>, Vec<f32>, Vec<f32>)> {
        ensure!(
            (2..=128).contains(&n) && n.is_multiple_of(2),
            "n must be even in 2..=128"
        );
        ensure!(a_mats.len() == num_channels * m * n);

        let a_buf = self
            .device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("a_mats"),
                contents: bytemuck::cast_slice(a_mats),
                usage: wgpu::BufferUsages::STORAGE,
            });
        let y_dummy = self
            .device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("y_dummy"),
                contents: bytemuck::cast_slice(&[0.0_f32; 4]),
                usage: wgpu::BufferUsages::STORAGE,
            });
        let g_bytes = (num_channels * n * n * 4) as u64;
        let g_buf = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("g_mats"),
            size: g_bytes,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        let a_work_buf = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("a_work"),
            size: g_bytes,
            usage: wgpu::BufferUsages::STORAGE,
            mapped_at_creation: false,
        });
        let v_buf = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("v_mats"),
            size: g_bytes,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        let lam_buf = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("lam_vecs"),
            size: (num_channels * n * 4) as u64,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        let b_dummy = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("b_dummy"),
            size: 16,
            usage: wgpu::BufferUsages::STORAGE,
            mapped_at_creation: false,
        });
        let ynorm_dummy = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("ynorm_dummy"),
            size: 16,
            usage: wgpu::BufferUsages::STORAGE,
            mapped_at_creation: false,
        });

        let gram_params = self
            .device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("gram_params"),
                contents: bytemuck::bytes_of(&GramParams {
                    m: m as u32,
                    n: n as u32,
                    num_channels: num_channels as u32,
                    num_symbols: 0,
                    syms_per_channel: 1,
                    _pad0: 0,
                    _pad1: 0,
                    _pad2: 0,
                }),
                usage: wgpu::BufferUsages::UNIFORM,
            });
        let eig_params = self
            .device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("eig_params"),
                contents: bytemuck::bytes_of(&EigParams {
                    n: n as u32,
                    num_channels: num_channels as u32,
                    max_sweeps,
                    _pad0: 0,
                }),
                usage: wgpu::BufferUsages::UNIFORM,
            });

        let gram_bg = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("gram_bg"),
            layout: &self.gram_pipeline.get_bind_group_layout(0),
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: gram_params.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: a_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: g_buf.as_entire_binding(),
                },
            ],
        });
        let _ = (&y_dummy, &b_dummy, &ynorm_dummy);
        let eig_pipe = if n <= 64 {
            &self.eig_lds_pipeline
        } else {
            &self.eig_pipeline
        };
        let eig_bg = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("eig_bg"),
            layout: &eig_pipe.get_bind_group_layout(0),
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: eig_params.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: g_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: a_work_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: v_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 4,
                    resource: lam_buf.as_entire_binding(),
                },
            ],
        });

        let mut enc = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("debug-eigen"),
            });
        {
            let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor::default());
            pass.set_pipeline(&self.gram_pipeline);
            pass.set_bind_group(0, &gram_bg, &[]);
            pass.dispatch_workgroups(num_channels as u32, 1, 1);

            pass.set_pipeline(eig_pipe);
            pass.set_bind_group(0, &eig_bg, &[]);
            pass.dispatch_workgroups(num_channels as u32, 1, 1);
        }
        self.queue.submit(Some(enc.finish()));
        self.sync()?;

        let g = self.readback_vec::<f32>(&g_buf, num_channels * n * n)?;
        let v = self.readback_vec::<f32>(&v_buf, num_channels * n * n)?;
        let lam = self.readback_vec::<f32>(&lam_buf, num_channels * n)?;
        Ok((g, v, lam))
    }

    /// Run BOTH GPU MMSE and GPU VAMP+Local-ML+Soft-LLR on the exact same
    /// uploaded channel & symbol batch (reusing `G, V, lam, b, y_norm_sq`).
    ///
    /// - `a_mats`: `[num_channels, m, n]` f32 row-major real-equivalent channels
    /// - `y_vecs`: `[num_symbols, m]` f32 received vectors (`num_symbols == num_channels * syms_per_channel`)
    #[allow(clippy::too_many_arguments)]
    pub fn run_batch_both(
        &self,
        a_mats: &[f32],
        y_vecs: &[f32],
        m: usize,
        n: usize,
        num_channels: usize,
        syms_per_channel: usize,
        sigma_w2: f32,
        constellation: Constellation,
        subcube_k: u32,
        warmup: bool,
    ) -> Result<(GpuBatchOutput, GpuBatchOutput)> {
        let num_symbols = num_channels * syms_per_channel;
        ensure!(
            (2..=128).contains(&n) && n.is_multiple_of(2),
            "n must be even in 2..=128"
        );
        ensure!(
            num_symbols <= 65_535 && num_channels <= 65_535,
            "batch exceeds 65,535 workgroups per dispatch"
        );
        ensure!(a_mats.len() == num_channels * m * n);
        ensure!(y_vecs.len() == num_symbols * m);

        let bpr = constellation.bits_per_real();
        let total_bits = num_symbols * n * bpr;

        // Upload inputs once
        let a_buf = self
            .device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("a_mats"),
                contents: bytemuck::cast_slice(a_mats),
                usage: wgpu::BufferUsages::STORAGE,
            });
        let y_buf = self
            .device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("y_vecs"),
                contents: bytemuck::cast_slice(y_vecs),
                usage: wgpu::BufferUsages::STORAGE,
            });

        let g_bytes = (num_channels * n * n * 4) as u64;
        let g_buf = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("g_mats"),
            size: g_bytes,
            usage: wgpu::BufferUsages::STORAGE,
            mapped_at_creation: false,
        });
        let a_work_buf = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("a_work"),
            size: g_bytes,
            usage: wgpu::BufferUsages::STORAGE,
            mapped_at_creation: false,
        });
        let v_buf = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("v_mats"),
            size: g_bytes,
            usage: wgpu::BufferUsages::STORAGE,
            mapped_at_creation: false,
        });
        let lam_buf = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("lam_vecs"),
            size: (num_channels * n * 4) as u64,
            usage: wgpu::BufferUsages::STORAGE,
            mapped_at_creation: false,
        });
        let b_buf = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("b_vecs"),
            size: (num_symbols * n * 4) as u64,
            usage: wgpu::BufferUsages::STORAGE,
            mapped_at_creation: false,
        });
        let ynorm_buf = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("y_norms"),
            size: (num_symbols * 4) as u64,
            usage: wgpu::BufferUsages::STORAGE,
            mapped_at_creation: false,
        });

        let out_bytes = (total_bits * 4) as u64;
        let mmse_bits_buf = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("mmse_bits"),
            size: out_bytes,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        let mmse_llrs_buf = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("mmse_llrs"),
            size: out_bytes,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        let vamp_bits_buf = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("vamp_bits"),
            size: out_bytes,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        let vamp_llrs_buf = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("vamp_llrs"),
            size: out_bytes,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });

        let gram_params = self
            .device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("gram_params"),
                contents: bytemuck::bytes_of(&GramParams {
                    m: m as u32,
                    n: n as u32,
                    num_channels: num_channels as u32,
                    num_symbols: num_symbols as u32,
                    syms_per_channel: syms_per_channel as u32,
                    _pad0: 0,
                    _pad1: 0,
                    _pad2: 0,
                }),
                usage: wgpu::BufferUsages::UNIFORM,
            });
        let eig_params = self
            .device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("eig_params"),
                contents: bytemuck::bytes_of(&EigParams {
                    n: n as u32,
                    num_channels: num_channels as u32,
                    max_sweeps: 8,
                    _pad0: 0,
                }),
                usage: wgpu::BufferUsages::UNIFORM,
            });
        let det_params = self
            .device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("det_params"),
                contents: bytemuck::bytes_of(&DetectParams {
                    m: m as u32,
                    n: n as u32,
                    num_symbols: num_symbols as u32,
                    syms_per_channel: syms_per_channel as u32,
                    constellation_id: constellation.gpu_id(),
                    subcube_k: subcube_k.min(10),
                    sigma_w2,
                    _pad0: 0,
                }),
                usage: wgpu::BufferUsages::UNIFORM,
            });

        // Bind groups (auto-layout binds only referenced bindings per entry point)
        let gram_bg = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("gram_bg"),
            layout: &self.gram_pipeline.get_bind_group_layout(0),
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: gram_params.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: a_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: g_buf.as_entire_binding(),
                },
            ],
        });
        let rhs_bg = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("rhs_bg"),
            layout: &self.rhs_pipeline.get_bind_group_layout(0),
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: gram_params.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: a_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: y_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 4,
                    resource: b_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 5,
                    resource: ynorm_buf.as_entire_binding(),
                },
            ],
        });
        let eig_pipe = if n <= 64 {
            &self.eig_lds_pipeline
        } else {
            &self.eig_pipeline
        };
        let eig_bg = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("eig_bg"),
            layout: &eig_pipe.get_bind_group_layout(0),
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: eig_params.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: g_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: a_work_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: v_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 4,
                    resource: lam_buf.as_entire_binding(),
                },
            ],
        });
        let mmse_bg = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("mmse_bg"),
            layout: &self.mmse_pipeline.get_bind_group_layout(0),
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: det_params.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: v_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: lam_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: b_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 4,
                    resource: mmse_bits_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 5,
                    resource: mmse_llrs_buf.as_entire_binding(),
                },
            ],
        });
        let vamp_bg = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("vamp_bg"),
            layout: &self.vamp_ml_pipeline.get_bind_group_layout(0),
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: det_params.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: g_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: v_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: lam_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 4,
                    resource: b_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 5,
                    resource: ynorm_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 6,
                    resource: vamp_bits_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 7,
                    resource: vamp_llrs_buf.as_entire_binding(),
                },
            ],
        });

        let dispatch_precompute = || -> Result<Duration> {
            let t0 = Instant::now();
            let mut enc = self
                .device
                .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                    label: Some("precompute-pass"),
                });
            {
                let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor::default());
                pass.set_pipeline(&self.gram_pipeline);
                pass.set_bind_group(0, &gram_bg, &[]);
                pass.dispatch_workgroups(num_channels as u32, 1, 1);

                pass.set_pipeline(eig_pipe);
                pass.set_bind_group(0, &eig_bg, &[]);
                pass.dispatch_workgroups(num_channels as u32, 1, 1);
            }
            self.queue.submit(Some(enc.finish()));
            self.sync()?;
            Ok(t0.elapsed())
        };

        let dispatch_mmse = || -> Result<Duration> {
            let t0 = Instant::now();
            let mut enc = self
                .device
                .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                    label: Some("mmse-pass"),
                });
            {
                let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor::default());
                pass.set_pipeline(&self.rhs_pipeline);
                pass.set_bind_group(0, &rhs_bg, &[]);
                pass.dispatch_workgroups(num_symbols as u32, 1, 1);

                pass.set_pipeline(&self.mmse_pipeline);
                pass.set_bind_group(0, &mmse_bg, &[]);
                pass.dispatch_workgroups(num_symbols as u32, 1, 1);
            }
            self.queue.submit(Some(enc.finish()));
            self.sync()?;
            Ok(t0.elapsed())
        };

        let dispatch_vamp = || -> Result<Duration> {
            let t0 = Instant::now();
            let mut enc = self
                .device
                .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                    label: Some("vamp-pass"),
                });
            {
                let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor::default());
                pass.set_pipeline(&self.rhs_pipeline);
                pass.set_bind_group(0, &rhs_bg, &[]);
                pass.dispatch_workgroups(num_symbols as u32, 1, 1);

                pass.set_pipeline(&self.vamp_ml_pipeline);
                pass.set_bind_group(0, &vamp_bg, &[]);
                pass.dispatch_workgroups(num_symbols as u32, 1, 1);
            }
            self.queue.submit(Some(enc.finish()));
            self.sync()?;
            Ok(t0.elapsed())
        };

        if warmup {
            let _ = dispatch_precompute()?;
            let _ = dispatch_mmse()?;
            let _ = dispatch_vamp()?;
        }

        let precompute_time = dispatch_precompute()?;
        let mmse_time = dispatch_mmse()?;
        let vamp_time = dispatch_vamp()?;

        let tr0 = Instant::now();
        let mmse_bits_u32 = self.readback_vec::<u32>(&mmse_bits_buf, total_bits)?;
        let mmse_llrs = self.readback_vec::<f32>(&mmse_llrs_buf, total_bits)?;
        let mmse_rb = tr0.elapsed();

        let tr1 = Instant::now();
        let vamp_bits_u32 = self.readback_vec::<u32>(&vamp_bits_buf, total_bits)?;
        let vamp_llrs = self.readback_vec::<f32>(&vamp_llrs_buf, total_bits)?;
        let vamp_rb = tr1.elapsed();

        let mmse_out = GpuBatchOutput {
            bits: mmse_bits_u32.into_iter().map(|b| (b & 1) as u8).collect(),
            llrs: mmse_llrs,
            precompute_time,
            detect_time: mmse_time,
            readback_time: mmse_rb,
        };
        let vamp_out = GpuBatchOutput {
            bits: vamp_bits_u32.into_iter().map(|b| (b & 1) as u8).collect(),
            llrs: vamp_llrs,
            precompute_time,
            detect_time: vamp_time,
            readback_time: vamp_rb,
        };
        Ok((mmse_out, vamp_out))
    }

    /// Run matrix-free GPU CG-MMSE and GPU Lanczos-PCG-VAMP+Local-ML+Soft-LLR
    /// on the exact same batch. Zero O(N^3) eigendecomposition; supports ANY
    /// real dimension `n` in `2..=256` (up to 128x128 complex MIMO) and 256-QAM.
    #[allow(clippy::too_many_arguments)]
    pub fn run_batch_cg_both(
        &self,
        a_mats: &[f32],
        y_vecs: &[f32],
        m: usize,
        n: usize,
        num_channels: usize,
        syms_per_channel: usize,
        sigma_w2: f32,
        constellation: Constellation,
        subcube_k: u32,
        warmup: bool,
    ) -> Result<(GpuBatchOutput, GpuBatchOutput)> {
        let num_symbols = num_channels * syms_per_channel;
        ensure!((2..=256).contains(&n), "n must be in 2..=256");
        ensure!(
            num_symbols <= 65_535 && num_channels <= 65_535,
            "batch exceeds 65,535 workgroups per dispatch"
        );
        ensure!(a_mats.len() == num_channels * m * n);
        ensure!(y_vecs.len() == num_symbols * m);

        let bpr = constellation.bits_per_real();
        let total_bits = num_symbols * n * bpr;

        let a_buf = self
            .device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("cg_a_mats"),
                contents: bytemuck::cast_slice(a_mats),
                usage: wgpu::BufferUsages::STORAGE,
            });
        let y_buf = self
            .device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("cg_y_vecs"),
                contents: bytemuck::cast_slice(y_vecs),
                usage: wgpu::BufferUsages::STORAGE,
            });

        let g_buf = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("cg_g_mats"),
            size: (num_channels * n * n * 4) as u64,
            usage: wgpu::BufferUsages::STORAGE,
            mapped_at_creation: false,
        });
        let lanczos_buf = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("cg_lanczos"),
            size: (num_channels * 224 * 4) as u64,
            usage: wgpu::BufferUsages::STORAGE,
            mapped_at_creation: false,
        });
        let b_buf = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("cg_b_vecs"),
            size: (num_symbols * n * 4) as u64,
            usage: wgpu::BufferUsages::STORAGE,
            mapped_at_creation: false,
        });
        let ynorm_buf = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("cg_y_norms"),
            size: (num_symbols * 4) as u64,
            usage: wgpu::BufferUsages::STORAGE,
            mapped_at_creation: false,
        });

        let out_bytes = (total_bits * 4) as u64;
        let mmse_bits_buf = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("cg_mmse_bits"),
            size: out_bytes,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        let mmse_llrs_buf = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("cg_mmse_llrs"),
            size: out_bytes,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        let vamp_bits_buf = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("cg_vamp_bits"),
            size: out_bytes,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        let vamp_llrs_buf = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("cg_vamp_llrs"),
            size: out_bytes,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });

        let gram_params = self
            .device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("cg_gram_params"),
                contents: bytemuck::bytes_of(&GramParams {
                    m: m as u32,
                    n: n as u32,
                    num_channels: num_channels as u32,
                    num_symbols: num_symbols as u32,
                    syms_per_channel: syms_per_channel as u32,
                    _pad0: 0,
                    _pad1: 0,
                    _pad2: 0,
                }),
                usage: wgpu::BufferUsages::UNIFORM,
            });
        let lanczos_params = self
            .device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("cg_lanczos_params"),
                contents: bytemuck::bytes_of(&LanczosParams {
                    n: n as u32,
                    num_channels: num_channels as u32,
                    _pad0: 0,
                    _pad1: 0,
                }),
                usage: wgpu::BufferUsages::UNIFORM,
            });
        let det_params = self
            .device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("cg_det_params"),
                contents: bytemuck::bytes_of(&DetectParams {
                    m: m as u32,
                    n: n as u32,
                    num_symbols: num_symbols as u32,
                    syms_per_channel: syms_per_channel as u32,
                    constellation_id: constellation.gpu_id(),
                    subcube_k: subcube_k.min(10),
                    sigma_w2,
                    _pad0: 0,
                }),
                usage: wgpu::BufferUsages::UNIFORM,
            });

        let gram_bg = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("cg_gram_bg"),
            layout: &self.gram_pipeline.get_bind_group_layout(0),
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: gram_params.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: a_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: g_buf.as_entire_binding(),
                },
            ],
        });
        let rhs_bg = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("cg_rhs_bg"),
            layout: &self.rhs_pipeline.get_bind_group_layout(0),
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: gram_params.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: a_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: y_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 4,
                    resource: b_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 5,
                    resource: ynorm_buf.as_entire_binding(),
                },
            ],
        });
        let lanczos_bg = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("cg_lanczos_bg"),
            layout: &self.lanczos_pipeline.get_bind_group_layout(0),
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: lanczos_params.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: g_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: lanczos_buf.as_entire_binding(),
                },
            ],
        });
        let mmse_cg_bg = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("cg_mmse_bg"),
            layout: &self.mmse_cg_pipeline.get_bind_group_layout(0),
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: det_params.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: g_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: lanczos_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: b_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 5,
                    resource: mmse_bits_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 6,
                    resource: mmse_llrs_buf.as_entire_binding(),
                },
            ],
        });
        let cg_vamp_bg = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("cg_vamp_bg"),
            layout: &self.cg_vamp_ml_pipeline.get_bind_group_layout(0),
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: det_params.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: g_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: lanczos_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: b_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 4,
                    resource: ynorm_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 5,
                    resource: vamp_bits_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 6,
                    resource: vamp_llrs_buf.as_entire_binding(),
                },
            ],
        });

        let dispatch_pre = || -> Result<Duration> {
            let t0 = Instant::now();
            let mut enc = self
                .device
                .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                    label: Some("cg-pre"),
                });
            {
                let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor::default());
                pass.set_pipeline(&self.gram_pipeline);
                pass.set_bind_group(0, &gram_bg, &[]);
                pass.dispatch_workgroups(num_channels as u32, 1, 1);

                pass.set_pipeline(&self.lanczos_pipeline);
                pass.set_bind_group(0, &lanczos_bg, &[]);
                pass.dispatch_workgroups(num_channels as u32, 1, 1);
            }
            self.queue.submit(Some(enc.finish()));
            self.sync()?;
            Ok(t0.elapsed())
        };

        let dispatch_mmse = || -> Result<Duration> {
            let t0 = Instant::now();
            let mut enc = self
                .device
                .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                    label: Some("cg-mmse"),
                });
            {
                let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor::default());
                pass.set_pipeline(&self.rhs_pipeline);
                pass.set_bind_group(0, &rhs_bg, &[]);
                pass.dispatch_workgroups(num_symbols as u32, 1, 1);

                pass.set_pipeline(&self.mmse_cg_pipeline);
                pass.set_bind_group(0, &mmse_cg_bg, &[]);
                pass.dispatch_workgroups(num_symbols as u32, 1, 1);
            }
            self.queue.submit(Some(enc.finish()));
            self.sync()?;
            Ok(t0.elapsed())
        };

        let dispatch_vamp = || -> Result<Duration> {
            let t0 = Instant::now();
            let mut enc = self
                .device
                .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                    label: Some("cg-vamp"),
                });
            {
                let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor::default());
                pass.set_pipeline(&self.rhs_pipeline);
                pass.set_bind_group(0, &rhs_bg, &[]);
                pass.dispatch_workgroups(num_symbols as u32, 1, 1);

                pass.set_pipeline(&self.cg_vamp_ml_pipeline);
                pass.set_bind_group(0, &cg_vamp_bg, &[]);
                pass.dispatch_workgroups(num_symbols as u32, 1, 1);
            }
            self.queue.submit(Some(enc.finish()));
            self.sync()?;
            Ok(t0.elapsed())
        };

        if warmup {
            let _ = dispatch_pre()?;
            let _ = dispatch_mmse()?;
            let _ = dispatch_vamp()?;
        }

        let precompute_time = dispatch_pre()?;
        let mmse_time = dispatch_mmse()?;
        let vamp_time = dispatch_vamp()?;

        let tr0 = Instant::now();
        let mmse_bits_u32 = self.readback_vec::<u32>(&mmse_bits_buf, total_bits)?;
        let mmse_llrs = self.readback_vec::<f32>(&mmse_llrs_buf, total_bits)?;
        let mmse_rb = tr0.elapsed();

        let tr1 = Instant::now();
        let vamp_bits_u32 = self.readback_vec::<u32>(&vamp_bits_buf, total_bits)?;
        let vamp_llrs = self.readback_vec::<f32>(&vamp_llrs_buf, total_bits)?;
        let vamp_rb = tr1.elapsed();

        Ok((
            GpuBatchOutput {
                bits: mmse_bits_u32.into_iter().map(|b| (b & 1) as u8).collect(),
                llrs: mmse_llrs,
                precompute_time,
                detect_time: mmse_time,
                readback_time: mmse_rb,
            },
            GpuBatchOutput {
                bits: vamp_bits_u32.into_iter().map(|b| (b & 1) as u8).collect(),
                llrs: vamp_llrs,
                precompute_time,
                detect_time: vamp_time,
                readback_time: vamp_rb,
            },
        ))
    }

    /// Production single-detector call (no MMSE baseline overhead) used by the C ABI / Python API.
    #[allow(clippy::too_many_arguments)]
    pub fn detect_batch(
        &self,
        a_mats: &[f32],
        y_vecs: &[f32],
        m: usize,
        n: usize,
        num_channels: usize,
        syms_per_channel: usize,
        sigma_w2: f32,
        constellation: Constellation,
        subcube_k: u32,
        backend: SolverBackend,
    ) -> Result<GpuBatchOutput> {
        match backend {
            SolverBackend::EigenVamp => {
                let (_, vamp) = self.run_batch_both(
                    a_mats,
                    y_vecs,
                    m,
                    n,
                    num_channels,
                    syms_per_channel,
                    sigma_w2,
                    constellation,
                    subcube_k,
                    false,
                )?;
                Ok(vamp)
            }
            SolverBackend::CgVamp => {
                let num_symbols = num_channels * syms_per_channel;
                ensure!((2..=256).contains(&n), "n must be in 2..=256");
                ensure!(
                    num_symbols <= 65_535 && num_channels <= 65_535,
                    "batch exceeds 65,535 workgroups"
                );
                ensure!(a_mats.len() == num_channels * m * n);
                ensure!(y_vecs.len() == num_symbols * m);

                let bpr = constellation.bits_per_real();
                let total_bits = num_symbols * n * bpr;

                let a_buf = self
                    .device
                    .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                        label: Some("det_a"),
                        contents: bytemuck::cast_slice(a_mats),
                        usage: wgpu::BufferUsages::STORAGE,
                    });
                let y_buf = self
                    .device
                    .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                        label: Some("det_y"),
                        contents: bytemuck::cast_slice(y_vecs),
                        usage: wgpu::BufferUsages::STORAGE,
                    });
                let g_buf = self.device.create_buffer(&wgpu::BufferDescriptor {
                    label: Some("det_g"),
                    size: (num_channels * n * n * 4) as u64,
                    usage: wgpu::BufferUsages::STORAGE,
                    mapped_at_creation: false,
                });
                let lanczos_buf = self.device.create_buffer(&wgpu::BufferDescriptor {
                    label: Some("det_lanczos"),
                    size: (num_channels * 224 * 4) as u64,
                    usage: wgpu::BufferUsages::STORAGE,
                    mapped_at_creation: false,
                });
                let b_buf = self.device.create_buffer(&wgpu::BufferDescriptor {
                    label: Some("det_b"),
                    size: (num_symbols * n * 4) as u64,
                    usage: wgpu::BufferUsages::STORAGE,
                    mapped_at_creation: false,
                });
                let ynorm_buf = self.device.create_buffer(&wgpu::BufferDescriptor {
                    label: Some("det_ynorm"),
                    size: (num_symbols * 4) as u64,
                    usage: wgpu::BufferUsages::STORAGE,
                    mapped_at_creation: false,
                });
                let out_bytes = (total_bits * 4) as u64;
                let vamp_bits_buf = self.device.create_buffer(&wgpu::BufferDescriptor {
                    label: Some("det_bits"),
                    size: out_bytes,
                    usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
                    mapped_at_creation: false,
                });
                let vamp_llrs_buf = self.device.create_buffer(&wgpu::BufferDescriptor {
                    label: Some("det_llrs"),
                    size: out_bytes,
                    usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
                    mapped_at_creation: false,
                });

                let gram_params =
                    self.device
                        .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                            label: Some("det_gp"),
                            contents: bytemuck::bytes_of(&GramParams {
                                m: m as u32,
                                n: n as u32,
                                num_channels: num_channels as u32,
                                num_symbols: num_symbols as u32,
                                syms_per_channel: syms_per_channel as u32,
                                _pad0: 0,
                                _pad1: 0,
                                _pad2: 0,
                            }),
                            usage: wgpu::BufferUsages::UNIFORM,
                        });
                let lanczos_params =
                    self.device
                        .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                            label: Some("det_lp"),
                            contents: bytemuck::bytes_of(&LanczosParams {
                                n: n as u32,
                                num_channels: num_channels as u32,
                                _pad0: 0,
                                _pad1: 0,
                            }),
                            usage: wgpu::BufferUsages::UNIFORM,
                        });
                let det_params =
                    self.device
                        .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                            label: Some("det_dp"),
                            contents: bytemuck::bytes_of(&DetectParams {
                                m: m as u32,
                                n: n as u32,
                                num_symbols: num_symbols as u32,
                                syms_per_channel: syms_per_channel as u32,
                                constellation_id: constellation.gpu_id(),
                                subcube_k: subcube_k.min(10),
                                sigma_w2,
                                _pad0: 0,
                            }),
                            usage: wgpu::BufferUsages::UNIFORM,
                        });

                let gram_bg = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some("det_gbg"),
                    layout: &self.gram_pipeline.get_bind_group_layout(0),
                    entries: &[
                        wgpu::BindGroupEntry {
                            binding: 0,
                            resource: gram_params.as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 1,
                            resource: a_buf.as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 3,
                            resource: g_buf.as_entire_binding(),
                        },
                    ],
                });
                let rhs_bg = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some("det_rbg"),
                    layout: &self.rhs_pipeline.get_bind_group_layout(0),
                    entries: &[
                        wgpu::BindGroupEntry {
                            binding: 0,
                            resource: gram_params.as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 1,
                            resource: a_buf.as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 2,
                            resource: y_buf.as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 4,
                            resource: b_buf.as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 5,
                            resource: ynorm_buf.as_entire_binding(),
                        },
                    ],
                });
                let lanczos_bg = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some("det_lbg"),
                    layout: &self.lanczos_pipeline.get_bind_group_layout(0),
                    entries: &[
                        wgpu::BindGroupEntry {
                            binding: 0,
                            resource: lanczos_params.as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 1,
                            resource: g_buf.as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 2,
                            resource: lanczos_buf.as_entire_binding(),
                        },
                    ],
                });
                let cg_vamp_bg = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some("det_vbg"),
                    layout: &self.cg_vamp_ml_pipeline.get_bind_group_layout(0),
                    entries: &[
                        wgpu::BindGroupEntry {
                            binding: 0,
                            resource: det_params.as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 1,
                            resource: g_buf.as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 2,
                            resource: lanczos_buf.as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 3,
                            resource: b_buf.as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 4,
                            resource: ynorm_buf.as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 5,
                            resource: vamp_bits_buf.as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 6,
                            resource: vamp_llrs_buf.as_entire_binding(),
                        },
                    ],
                });

                let t0 = Instant::now();
                let mut enc = self
                    .device
                    .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                        label: Some("det-all"),
                    });
                {
                    let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor::default());
                    pass.set_pipeline(&self.gram_pipeline);
                    pass.set_bind_group(0, &gram_bg, &[]);
                    pass.dispatch_workgroups(num_channels as u32, 1, 1);

                    pass.set_pipeline(&self.lanczos_pipeline);
                    pass.set_bind_group(0, &lanczos_bg, &[]);
                    pass.dispatch_workgroups(num_channels as u32, 1, 1);

                    pass.set_pipeline(&self.rhs_pipeline);
                    pass.set_bind_group(0, &rhs_bg, &[]);
                    pass.dispatch_workgroups(num_symbols as u32, 1, 1);

                    pass.set_pipeline(&self.cg_vamp_ml_pipeline);
                    pass.set_bind_group(0, &cg_vamp_bg, &[]);
                    pass.dispatch_workgroups(num_symbols as u32, 1, 1);
                }
                self.queue.submit(Some(enc.finish()));
                self.sync()?;
                let compute_time = t0.elapsed();

                let tr = Instant::now();
                let bits_u32 = self.readback_vec::<u32>(&vamp_bits_buf, total_bits)?;
                let llrs = self.readback_vec::<f32>(&vamp_llrs_buf, total_bits)?;
                let readback_time = tr.elapsed();

                Ok(GpuBatchOutput {
                    bits: bits_u32.into_iter().map(|b| (b & 1) as u8).collect(),
                    llrs,
                    precompute_time: Duration::ZERO,
                    detect_time: compute_time,
                    readback_time,
                })
            }
        }
    }
}
