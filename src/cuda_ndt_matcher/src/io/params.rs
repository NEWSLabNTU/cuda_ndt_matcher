//! NDT scan matcher parameters

use anyhow::{Context, Result};
use rclrs::Node;
use std::sync::Arc;

/// Frame configuration
#[derive(Clone)]
pub(crate) struct FrameParams {
    pub(crate) base_frame: String,
    pub(crate) ndt_base_frame: String,
    pub(crate) map_frame: String,
}

/// Sensor points configuration
#[derive(Clone)]
pub(crate) struct SensorPointsParams {
    #[allow(dead_code)] // Loaded from ROS config; reserved for future timeout validation
    pub(crate) timeout_sec: f64,
    /// Minimum max distance required (for validation, not filtering)
    pub(crate) required_distance: f32,
}

/// NDT algorithm configuration
#[derive(Clone)]
pub(crate) struct NdtAlgorithmParams {
    pub(crate) trans_epsilon: f64,
    pub(crate) step_size: f64,
    pub(crate) resolution: f64,
    pub(crate) max_iterations: i32,
    #[allow(dead_code)] // Loaded from ROS config; reserved for CPU thread pool configuration
    pub(crate) num_threads: i32,
    pub(crate) use_line_search: bool,
}

/// Initial pose estimation configuration
#[derive(Clone)]
pub(crate) struct InitialPoseParams {
    pub(crate) particles_num: i32,
    pub(crate) n_startup_trials: i32,
    /// Yaw weight sigma for biasing toward initial yaw (degrees)
    /// Smaller values give stronger bias toward the initial yaw
    #[allow(dead_code)] // Loaded from ROS config; reserved for yaw-weighted particle sampling
    pub(crate) yaw_weight_sigma: f64,
}

/// Validation configuration
#[derive(Clone)]
pub(crate) struct ValidationParams {
    pub(crate) initial_pose_timeout_sec: f64,
    pub(crate) initial_pose_distance_tolerance_m: f64,
    #[allow(dead_code)] // Loaded from ROS config; reserved for initial-to-result distance gating
    pub(crate) initial_to_result_distance_tolerance_m: f64,
    #[allow(dead_code)] // Loaded from ROS config; reserved for execution time monitoring
    pub(crate) critical_upper_bound_exe_time_ms: f64,
    /// Consecutive unpublished scans at which `scan_matching_status` goes
    /// ERROR (divergence detector 1, as upstream). 0 or less disables.
    pub(crate) skipping_publish_num: i32,
}

/// No-ground points configuration for score estimation
#[derive(Clone)]
pub(crate) struct NoGroundPointsParams {
    /// Enable no-ground scoring (computes scores excluding ground points)
    pub(crate) enable: bool,
    /// Z threshold for ground removal: points with z - base_link_z <= threshold are ground
    pub(crate) z_margin_for_ground_removal: f32,
}

/// Divergence detector 2 (median NVTL window). Detector 1 uses
/// `validation.skipping_publish_num`. See `io::divergence`.
#[derive(Clone)]
pub(crate) struct DivergenceParams {
    /// Scans in the NVTL window.
    pub(crate) nvtl_window_size: usize,
    /// ERROR when the window's median NVTL is below this. Per map and per
    /// input; 0.0 (the default) disables.
    pub(crate) nvtl_median_gate: f64,
}

/// Score estimation configuration
#[derive(Clone)]
pub(crate) struct ScoreParams {
    pub(crate) converged_param_type: i32,
    pub(crate) converged_param_transform_probability: f64,
    pub(crate) converged_param_nearest_voxel_transformation_likelihood: f64,
    /// Score the scan at the *initial* pose as well, for the `*_before`
    /// diagnostic fields. Costs two extra full scoring passes per scan.
    pub(crate) compute_before_scores: bool,
    /// No-ground scoring parameters
    pub(crate) no_ground_points: NoGroundPointsParams,
}

/// Covariance estimation type
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(i32)]
pub(crate) enum CovarianceEstimationType {
    /// Use fixed covariance matrix
    Fixed = 0,
    /// Use Laplace approximation (inverse of Hessian)
    LaplaceApproximation = 1,
    /// Use multi-NDT (multiple alignments from offset poses)
    MultiNdt = 2,
    /// Use multi-NDT with score-based weighting (faster than MultiNdt)
    MultiNdtScore = 3,
}

impl CovarianceEstimationType {
    pub(crate) fn from_i32(value: i32) -> Self {
        match value {
            0 => Self::Fixed,
            1 => Self::LaplaceApproximation,
            2 => Self::MultiNdt,
            3 => Self::MultiNdtScore,
            _ => Self::Fixed, // Default to fixed for unknown values
        }
    }
}

/// Covariance estimation sub-parameters
#[derive(Clone)]
pub(crate) struct CovarianceEstimationParams {
    /// Initial pose offset model X coordinates (meters)
    pub(crate) initial_pose_offset_model_x: Vec<f64>,
    /// Initial pose offset model Y coordinates (meters)
    pub(crate) initial_pose_offset_model_y: Vec<f64>,
    /// Softmax temperature for MULTI_NDT_SCORE (lower = sharper weights)
    pub(crate) temperature: f64,
    /// Scale factor for estimated covariance
    pub(crate) scale_factor: f64,
}

impl Default for CovarianceEstimationParams {
    fn default() -> Self {
        Self {
            // Default offsets matching Autoware reference
            initial_pose_offset_model_x: vec![0.0, 0.0, 0.5, -0.5, 1.0, -1.0],
            initial_pose_offset_model_y: vec![0.5, -0.5, 0.0, 0.0, 0.0, 0.0],
            temperature: 0.05,
            scale_factor: 1.0,
        }
    }
}

/// Covariance configuration
#[derive(Clone)]
pub(crate) struct CovarianceParams {
    /// Static 6x6 covariance matrix (used for FIXED mode and as fallback)
    pub(crate) output_pose_covariance: [f64; 36],
    /// Covariance estimation type
    pub(crate) covariance_estimation_type: CovarianceEstimationType,
    /// Estimation parameters for dynamic modes
    pub(crate) estimation: CovarianceEstimationParams,
}

/// Dynamic map loading configuration
#[derive(Clone)]
pub(crate) struct DynamicMapParams {
    pub(crate) update_distance: f64,
    pub(crate) map_radius: f64,
    pub(crate) lidar_radius: f64,
    /// Publish debug/loaded_pointcloud_map on each map update (Autoware's
    /// publish_loaded_map, default false). The whole loaded map, several million
    /// points, converted and published on the alignment path.
    pub(crate) publish_loaded_map: bool,
}

/// GNSS regularization configuration
#[derive(Clone)]
pub(crate) struct RegularizationParams {
    /// Enable regularization (penalizes deviation from GNSS pose)
    pub(crate) enabled: bool,
    /// Scale factor for regularization term (higher = more weight to GNSS)
    pub(crate) scale_factor: f64,
}

/// Batch processing configuration for GPU parallel alignment
#[derive(Clone)]
pub(crate) struct BatchParams {
    /// Enable batch processing (default: false)
    pub(crate) enabled: bool,
    /// Maximum scans in queue before dropping oldest (default: 8)
    pub(crate) max_queue_depth: i32,
    /// Maximum scan age in milliseconds before dropping (default: 100)
    pub(crate) max_scan_age_ms: i32,
    /// Number of scans to trigger batch processing (default: 4)
    pub(crate) batch_trigger: i32,
    /// Timeout in milliseconds to process partial batch (default: 20)
    pub(crate) timeout_ms: i32,
}

/// All NDT parameters
#[derive(Clone)]
pub(crate) struct NdtParams {
    pub(crate) frame: FrameParams,
    pub(crate) sensor_points: SensorPointsParams,
    pub(crate) ndt: NdtAlgorithmParams,
    pub(crate) initial_pose: InitialPoseParams,
    pub(crate) validation: ValidationParams,
    pub(crate) score: ScoreParams,
    pub(crate) covariance: CovarianceParams,
    pub(crate) dynamic_map: DynamicMapParams,
    pub(crate) regularization: RegularizationParams,
    pub(crate) batch: BatchParams,
    pub(crate) divergence: DivergenceParams,
}

impl NdtParams {
    /// Load parameters from ROS node
    pub(crate) fn from_node(node: &Node) -> Result<Self> {
        Ok(Self {
            frame: FrameParams {
                base_frame: node
                    .declare_parameter::<Arc<str>>("frame.base_frame")
                    .default("base_link".into())
                    .mandatory()?
                    .get()
                    .to_string(),
                ndt_base_frame: node
                    .declare_parameter::<Arc<str>>("frame.ndt_base_frame")
                    .default("ndt_base_link".into())
                    .mandatory()?
                    .get()
                    .to_string(),
                map_frame: node
                    .declare_parameter::<Arc<str>>("frame.map_frame")
                    .default("map".into())
                    .mandatory()?
                    .get()
                    .to_string(),
            },
            sensor_points: SensorPointsParams {
                timeout_sec: node
                    .declare_parameter("sensor_points.timeout_sec")
                    .default(1.0)
                    .mandatory()?
                    .get(),
                required_distance: node
                    .declare_parameter("sensor_points.required_distance")
                    .default(10.0)
                    .mandatory()?
                    .get() as f32,
            },
            ndt: NdtAlgorithmParams {
                trans_epsilon: node
                    .declare_parameter("ndt.trans_epsilon")
                    .default(0.01)
                    .mandatory()?
                    .get(),
                step_size: node
                    .declare_parameter("ndt.step_size")
                    .default(0.1)
                    .mandatory()?
                    .get(),
                resolution: node
                    .declare_parameter("ndt.resolution")
                    .default(2.0)
                    .mandatory()?
                    .get(),
                max_iterations: node
                    .declare_parameter("ndt.max_iterations")
                    .default(30)
                    .mandatory()?
                    .get()
                    .try_into()
                    .context("ndt.max_iterations out of i32 range")?,
                num_threads: node
                    .declare_parameter("ndt.num_threads")
                    .default(4)
                    .mandatory()?
                    .get()
                    .try_into()
                    .context("ndt.num_threads out of i32 range")?,
                use_line_search: node
                    .declare_parameter("ndt.use_line_search")
                    .default(false)
                    .mandatory()?
                    .get(),
            },
            initial_pose: InitialPoseParams {
                particles_num: node
                    .declare_parameter("initial_pose_estimation.particles_num")
                    .default(200)
                    .mandatory()?
                    .get()
                    .try_into()
                    .context("initial_pose_estimation.particles_num out of i32 range")?,
                n_startup_trials: node
                    .declare_parameter("initial_pose_estimation.n_startup_trials")
                    .default(100)
                    .mandatory()?
                    .get()
                    .try_into()
                    .context("initial_pose_estimation.n_startup_trials out of i32 range")?,
                yaw_weight_sigma: node
                    .declare_parameter("initial_pose_estimation.yaw_weight_sigma")
                    .default(30.0) // 30 degrees - moderate bias toward initial yaw
                    .mandatory()?
                    .get(),
            },
            validation: ValidationParams {
                initial_pose_timeout_sec: node
                    .declare_parameter("validation.initial_pose_timeout_sec")
                    .default(1.0)
                    .mandatory()?
                    .get(),
                initial_pose_distance_tolerance_m: node
                    .declare_parameter("validation.initial_pose_distance_tolerance_m")
                    .default(10.0)
                    .mandatory()?
                    .get(),
                initial_to_result_distance_tolerance_m: node
                    .declare_parameter("validation.initial_to_result_distance_tolerance_m")
                    .default(3.0)
                    .mandatory()?
                    .get(),
                critical_upper_bound_exe_time_ms: node
                    .declare_parameter("validation.critical_upper_bound_exe_time_ms")
                    .default(100.0)
                    .mandatory()?
                    .get(),
                skipping_publish_num: node
                    .declare_parameter("validation.skipping_publish_num")
                    .default(5)
                    .mandatory()?
                    .get()
                    .try_into()
                    .context("validation.skipping_publish_num out of i32 range")?,
            },
            score: ScoreParams {
                converged_param_type: node
                    .declare_parameter("score_estimation.converged_param_type")
                    .default(1)
                    .mandatory()?
                    .get()
                    .try_into()
                    .context("score_estimation.converged_param_type out of i32 range")?,
                converged_param_transform_probability: node
                    .declare_parameter("score_estimation.converged_param_transform_probability")
                    .default(3.0)
                    .mandatory()?
                    .get(),
                compute_before_scores: node
                    .declare_parameter("score_estimation.compute_before_scores")
                    .default(false)
                    .mandatory()?
                    .get(),
                converged_param_nearest_voxel_transformation_likelihood: node
                    .declare_parameter(
                        "score_estimation.converged_param_nearest_voxel_transformation_likelihood",
                    )
                    .default(2.3)
                    .mandatory()?
                    .get(),
                no_ground_points: NoGroundPointsParams {
                    enable: node
                        .declare_parameter("score_estimation.no_ground_points.enable")
                        .default(false)
                        .mandatory()?
                        .get(),
                    z_margin_for_ground_removal: node
                        .declare_parameter(
                            "score_estimation.no_ground_points.z_margin_for_ground_removal",
                        )
                        .default(0.8)
                        .mandatory()?
                        .get() as f32,
                },
            },
            covariance: CovarianceParams {
                output_pose_covariance: default_covariance(),
                covariance_estimation_type: CovarianceEstimationType::from_i32(
                    node.declare_parameter(
                        "covariance.covariance_estimation.covariance_estimation_type",
                    )
                    .default(0)
                    .mandatory()?
                    .get()
                    .try_into()
                    .context("covariance_estimation_type out of i32 range")?,
                ),
                estimation: CovarianceEstimationParams {
                    initial_pose_offset_model_x: node
                        .declare_parameter::<Arc<[f64]>>(
                            "covariance.covariance_estimation.initial_pose_offset_model_x",
                        )
                        .default(Arc::from([0.0, 0.0, 0.5, -0.5, 1.0, -1.0]))
                        .mandatory()?
                        .get()
                        .to_vec(),
                    initial_pose_offset_model_y: node
                        .declare_parameter::<Arc<[f64]>>(
                            "covariance.covariance_estimation.initial_pose_offset_model_y",
                        )
                        .default(Arc::from([0.5, -0.5, 0.0, 0.0, 0.0, 0.0]))
                        .mandatory()?
                        .get()
                        .to_vec(),
                    temperature: node
                        .declare_parameter("covariance.covariance_estimation.temperature")
                        .default(0.05)
                        .mandatory()?
                        .get(),
                    scale_factor: node
                        .declare_parameter("covariance.covariance_estimation.scale_factor")
                        .default(1.0)
                        .mandatory()?
                        .get(),
                },
            },
            dynamic_map: DynamicMapParams {
                update_distance: node
                    .declare_parameter("dynamic_map_loading.update_distance")
                    .default(20.0)
                    .mandatory()?
                    .get(),
                map_radius: node
                    .declare_parameter("dynamic_map_loading.map_radius")
                    .default(150.0)
                    .mandatory()?
                    .get(),
                lidar_radius: node
                    .declare_parameter("dynamic_map_loading.lidar_radius")
                    .default(100.0)
                    .mandatory()?
                    .get(),
                publish_loaded_map: node
                    .declare_parameter("dynamic_map_loading.publish_loaded_map")
                    .default(false)
                    .mandatory()?
                    .get(),
            },
            regularization: RegularizationParams {
                enabled: node
                    .declare_parameter("ndt.regularization.enable")
                    .default(false)
                    .mandatory()?
                    .get(),
                scale_factor: node
                    .declare_parameter("ndt.regularization.scale_factor")
                    .default(0.01)
                    .mandatory()?
                    .get(),
            },
            batch: BatchParams {
                enabled: node
                    .declare_parameter("batch.enabled")
                    .default(false)
                    .mandatory()?
                    .get(),
                max_queue_depth: node
                    .declare_parameter("batch.max_queue_depth")
                    .default(8)
                    .mandatory()?
                    .get()
                    .try_into()
                    .context("batch.max_queue_depth out of i32 range")?,
                max_scan_age_ms: node
                    .declare_parameter("batch.max_scan_age_ms")
                    .default(100)
                    .mandatory()?
                    .get()
                    .try_into()
                    .context("batch.max_scan_age_ms out of i32 range")?,
                batch_trigger: node
                    .declare_parameter("batch.batch_trigger")
                    .default(4)
                    .mandatory()?
                    .get()
                    .try_into()
                    .context("batch.batch_trigger out of i32 range")?,
                timeout_ms: node
                    .declare_parameter("batch.timeout_ms")
                    .default(20)
                    .mandatory()?
                    .get()
                    .try_into()
                    .context("batch.timeout_ms out of i32 range")?,
            },
            divergence: DivergenceParams {
                nvtl_window_size: node
                    .declare_parameter("divergence.nvtl_window_size")
                    .default(10)
                    .mandatory()?
                    .get()
                    .try_into()
                    .context("divergence.nvtl_window_size must be non-negative")?,
                nvtl_median_gate: node
                    .declare_parameter("divergence.nvtl_median_gate")
                    .default(0.0)
                    .mandatory()?
                    .get(),
            },
        })
    }
}

impl NdtParams {
    /// Thresholds for `io::divergence::DivergenceMonitor`.
    pub(crate) fn divergence_config(&self) -> crate::io::divergence::DivergenceConfig {
        crate::io::divergence::DivergenceConfig {
            max_consecutive_skips: self.validation.skipping_publish_num,
            nvtl_window_size: self.divergence.nvtl_window_size,
            nvtl_median_gate: self.divergence.nvtl_median_gate,
        }
    }
}

/// Default 6x6 covariance matrix (diagonal)
fn default_covariance() -> [f64; 36] {
    [
        0.0225, 0.0, 0.0, 0.0, 0.0, 0.0, // row 0
        0.0, 0.0225, 0.0, 0.0, 0.0, 0.0, // row 1
        0.0, 0.0, 0.0225, 0.0, 0.0, 0.0, // row 2
        0.0, 0.0, 0.0, 0.000625, 0.0, 0.0, // row 3
        0.0, 0.0, 0.0, 0.0, 0.000625, 0.0, // row 4
        0.0, 0.0, 0.0, 0.0, 0.0, 0.000625, // row 5
    ]
}
