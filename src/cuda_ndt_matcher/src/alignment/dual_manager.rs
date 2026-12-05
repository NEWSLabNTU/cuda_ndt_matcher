//! Dual NDT manager for non-blocking map updates.
//!
//! This module implements a dual-NDT architecture where map updates happen
//! in the background without blocking the main alignment loop:
//!
//! - Two `NdtScanMatcher` instances are maintained: active and updating
//! - When map tiles change, the updating instance rebuilds its voxel grid in a background thread
//! - When the update completes, the instances are atomically swapped
//! - Alignment calls always use the active instance, never blocking
//!
//! ## Autoware Compatibility
//!
//! This matches Autoware's `ndt_scan_matcher` behavior which uses a secondary NDT
//! instance for non-blocking map updates.

use super::manager::{AlignResult, NdtManager};
use crate::io::params::NdtParams;
use anyhow::Result;
use geometry_msgs::msg::Pose;
#[cfg(feature = "debug-output")]
use ndt_cuda::AlignmentDebug;
use parking_lot::{Mutex, RwLock};
use rclrs::{log_debug, log_info};
use std::{
    sync::{
        Arc,
        atomic::{AtomicBool, Ordering},
    },
    thread::{self, JoinHandle},
};

const LOGGER_NAME: &str = "ndt_scan_matcher.dual_ndt_manager";

/// Status of a background map update.
#[derive(Debug, Clone, Default)]
pub(crate) struct UpdateStatus {
    /// Whether an update is currently in progress
    pub(crate) in_progress: bool,
    /// Number of points in the pending update
    pub(crate) pending_points: usize,
    /// Number of completed swaps
    pub(crate) swap_count: usize,
    /// Last update duration in milliseconds
    pub(crate) last_update_ms: f64,
}

/// Dual NDT manager for non-blocking map updates.
///
/// Maintains two NDT instances and performs map updates in the background.
#[allow(dead_code)]
pub(crate) struct DualNdtManager {
    /// Active NDT manager used for alignment
    active: Arc<RwLock<NdtManager>>,

    /// Updating NDT manager being rebuilt in background
    /// None when no update is in progress
    updating: Arc<Mutex<Option<NdtManager>>>,

    /// Background thread handle
    update_thread: Arc<Mutex<Option<JoinHandle<Result<NdtManager>>>>>,

    /// Flag indicating update is in progress
    update_in_progress: Arc<AtomicBool>,

    /// Points waiting to be set on the updating manager
    pending_points: Arc<Mutex<Option<Vec<[f32; 3]>>>>,

    /// NDT parameters for creating new managers
    params: NdtParams,

    /// Update statistics
    status: Arc<RwLock<UpdateStatus>>,

    /// Fingerprint of the points the active (or in-flight) target was built
    /// from, so an update that would rebuild the SAME grid can be skipped.
    ///
    /// Rebuilding is not cheap: 6.6M points takes ~9.9s to voxelise. The align
    /// service asks for a map update before estimating a pose, matching
    /// upstream's service_ndt_align_main() ordering, and on the first call
    /// MapUpdateModule reports `updated` simply because it has no previous
    /// position. Acting on that re-voxelises the map the map callback already
    /// installed at startup, and the rebuild competes with the alignment for
    /// the same GPU, so /localization/initialize times out and the node never
    /// activates.
    target_fingerprint: Arc<Mutex<Option<PointsFingerprint>>>,
}

/// Cheap identity for a point cloud used as an NDT target.
///
/// Length plus the first and last point. Deliberately not a hash of all
/// 6.6M points: this runs on the align path, and the case it must catch is
/// "the very same Vec we already built from", not an adversarial collision.
#[derive(Clone, Copy, PartialEq, Debug)]
pub(crate) struct PointsFingerprint {
    len: usize,
    first: [f32; 3],
    last: [f32; 3],
}

impl PointsFingerprint {
    fn of(points: &[[f32; 3]]) -> Option<Self> {
        Some(Self {
            len: points.len(),
            first: *points.first()?,
            last: *points.last()?,
        })
    }
}

#[allow(dead_code)]
impl DualNdtManager {
    /// Create a new dual NDT manager.
    pub(crate) fn new(params: NdtParams) -> Result<Self> {
        let manager = NdtManager::new(&params)?;

        Ok(Self {
            active: Arc::new(RwLock::new(manager)),
            updating: Arc::new(Mutex::new(None)),
            update_thread: Arc::new(Mutex::new(None)),
            update_in_progress: Arc::new(AtomicBool::new(false)),
            pending_points: Arc::new(Mutex::new(None)),
            params,
            status: Arc::new(RwLock::new(UpdateStatus::default())),
            target_fingerprint: Arc::new(Mutex::new(None)),
        })
    }

    /// Check if a background update is in progress.
    pub(crate) fn is_update_in_progress(&self) -> bool {
        self.update_in_progress.load(Ordering::SeqCst)
    }

    /// Get the current update status.
    pub(crate) fn get_status(&self) -> UpdateStatus {
        self.status.read().clone()
    }

    /// Start a background map update with the given points.
    ///
    /// This method returns immediately. The update runs in a background thread.
    /// Call `swap_if_ready()` to check if the update completed and swap the instances.
    ///
    /// If an update is already in progress, the new points are queued and will be
    /// applied after the current update completes.
    ///
    /// # Arguments
    /// * `points` - The new map points to set as the NDT target
    ///
    /// # Returns
    /// * `true` if background update was started
    /// * `false` if an update is already in progress (points queued for next update)
    pub(crate) fn start_background_update(&self, points: Vec<[f32; 3]>) -> bool {
        // Already built from exactly these points: rebuilding would burn ~9.9s
        // of GPU on 6.6M points to arrive at the grid we are already using.
        // See the target_fingerprint field for why the align path asks for this.
        let fingerprint = PointsFingerprint::of(&points);
        if fingerprint.is_some() && *self.target_fingerprint.lock() == fingerprint {
            log_info!(
                LOGGER_NAME,
                "Map update skipped: target already built from these {} points",
                points.len()
            );
            return false;
        }

        // If update already in progress, queue the points for next update
        if self.update_in_progress.swap(true, Ordering::SeqCst) {
            log_debug!(
                LOGGER_NAME,
                "Update already in progress, queuing {} points for next update",
                points.len()
            );
            *self.pending_points.lock() = Some(points);
            return false;
        }

        let num_points = points.len();
        *self.target_fingerprint.lock() = fingerprint;
        log_info!(
            LOGGER_NAME,
            "Starting background map update with {num_points} points"
        );

        // Update status
        {
            let mut status = self.status.write();
            status.in_progress = true;
            status.pending_points = num_points;
        }

        // Clone what we need for the background thread
        let params = self.params.clone();
        let updating = Arc::clone(&self.updating);
        let status = Arc::clone(&self.status);

        // Spawn background thread
        let handle = thread::spawn(move || {
            let start = std::time::Instant::now();

            // Create a new NDT manager
            let mut manager = NdtManager::new(&params)?;

            // Set the target (this is the expensive operation)
            manager.set_target(&points)?;

            let elapsed_ms = start.elapsed().as_secs_f64() * 1000.0;
            log_info!(
                LOGGER_NAME,
                "Background update complete: {num_points} points, {elapsed_ms:.1}ms"
            );

            // Store the updated manager
            *updating.lock() = Some(manager);

            // Update status
            {
                let mut s = status.write();
                s.last_update_ms = elapsed_ms;
            }

            // Clear in-progress flag (swap_if_ready will set it false after swap)
            // Note: We don't clear it here because we want swap_if_ready to detect completion
            NdtManager::new(&params) // Dummy return, actual manager is in `updating`
        });

        *self.update_thread.lock() = Some(handle);

        true
    }

    /// Check if a background update has completed and swap instances if so.
    ///
    /// This should be called periodically (e.g., in the main loop or timer callback).
    ///
    /// # Returns
    /// * `true` if instances were swapped
    /// * `false` if no update was pending or not yet complete
    pub(crate) fn swap_if_ready(&self) -> bool {
        // Check if there's a completed update waiting
        let mut updating_guard = self.updating.lock();
        if updating_guard.is_none() {
            return false;
        }

        // Check if the thread has completed
        let mut thread_guard = self.update_thread.lock();
        if let Some(handle) = thread_guard.take() {
            if handle.is_finished() {
                // Thread completed, perform the swap
                if let Some(new_manager) = updating_guard.take() {
                    // Swap the managers
                    let mut active = self.active.write();
                    *active = new_manager;

                    // Update status
                    {
                        let mut status = self.status.write();
                        status.in_progress = false;
                        status.pending_points = 0;
                        status.swap_count += 1;
                    }

                    // Clear in-progress flag
                    self.update_in_progress.store(false, Ordering::SeqCst);

                    log_info!(
                        LOGGER_NAME,
                        "NDT instances swapped (non-blocking update complete)"
                    );

                    // Check if there are queued points for the next update
                    let pending = self.pending_points.lock().take();
                    if let Some(points) = pending {
                        log_debug!(
                            LOGGER_NAME,
                            "Processing queued update with {} points",
                            points.len()
                        );
                        drop(active);
                        drop(updating_guard);
                        drop(thread_guard);
                        self.start_background_update(points);
                    }

                    return true;
                }
            } else {
                // Thread still running, put handle back
                *thread_guard = Some(handle);
            }
        }

        false
    }

    /// Wait until no background update is in progress, swapping each finished one in,
    /// up to `timeout`. Returns whether the active target is then the newest. For the
    /// align service: Autoware's NDT sets the target synchronously there, so an
    /// align right after a map load searches the new map, not an empty or old one.
    pub(crate) fn wait_for_update(&self, timeout: std::time::Duration) -> bool {
        let start = std::time::Instant::now();
        while self.is_update_in_progress() {
            if self.swap_if_ready() {
                continue; // a queued update may have started: wait for it too
            }
            if start.elapsed() > timeout {
                return false;
            }
            std::thread::sleep(std::time::Duration::from_millis(5));
        }
        true
    }

    /// Set the NDT target (blocking, for initial setup).
    ///
    /// This is a blocking operation that sets the target on the active manager.
    /// Use `start_background_update()` for non-blocking updates during operation.
    pub(crate) fn set_target(&self, points: &[[f32; 3]]) -> Result<()> {
        // Recorded here too, so the startup path through the map callback makes
        // the align path's redundant update detectable rather than only the
        // background path knowing what it built.
        *self.target_fingerprint.lock() = PointsFingerprint::of(points);
        let mut active = self.active.write();
        active.set_target(points)
    }

    /// Check if the active manager has a target set.
    pub(crate) fn has_target(&self) -> bool {
        self.active.read().has_target()
    }

    /// Perform NDT alignment using the active manager.
    ///
    /// This never blocks on map updates - it always uses the current active manager.
    pub(crate) fn align(
        &self,
        source_points: &[[f32; 3]],
        target_points: &[[f32; 3]],
        initial_pose: &Pose,
    ) -> Result<AlignResult> {
        // Check for ready swap before alignment
        self.swap_if_ready();

        let mut active = self.active.write();
        active.align(source_points, target_points, initial_pose)
    }

    /// Perform NDT alignment with debug output using the active manager.
    ///
    /// Only available with the `debug-output` feature.
    #[cfg(feature = "debug-output")]
    pub(crate) fn align_with_debug(
        &self,
        source_points: &[[f32; 3]],
        target_points: &[[f32; 3]],
        initial_pose: &Pose,
        timestamp_ns: u64,
    ) -> Result<(AlignResult, AlignmentDebug)> {
        // Check for ready swap before alignment
        self.swap_if_ready();

        let mut active = self.active.write();
        active.align_with_debug(source_points, target_points, initial_pose, timestamp_ns)
    }

    /// Evaluate NVTL score at a given pose.
    pub(crate) fn evaluate_nvtl(
        &self,
        source_points: &[[f32; 3]],
        target_points: &[[f32; 3]],
        pose: &Pose,
        outlier_ratio: f64,
    ) -> Result<f64> {
        let active = self.active.read();
        active.evaluate_nvtl(source_points, target_points, pose, outlier_ratio)
    }

    /// Evaluate NVTL at multiple poses in parallel.
    pub(crate) fn evaluate_nvtl_batch(
        &mut self,
        source_points: &[[f32; 3]],
        poses: &[Pose],
    ) -> Result<Vec<f64>> {
        let mut active = self.active.write();
        active.evaluate_nvtl_batch(source_points, poses)
    }

    /// Align from multiple initial poses in parallel.
    pub(crate) fn align_batch(
        &self,
        source_points: &[[f32; 3]],
        initial_poses: &[Pose],
    ) -> Result<Vec<AlignResult>> {
        let active = self.active.read();
        active.align_batch(source_points, initial_poses)
    }

    /// Set the GNSS regularization pose.
    pub(crate) fn set_regularization_pose(&self, pose: &Pose) {
        let mut active = self.active.write();
        active.set_regularization_pose(pose);
    }

    /// Clear the GNSS regularization pose.
    pub(crate) fn clear_regularization_pose(&self) {
        let mut active = self.active.write();
        active.clear_regularization_pose();
    }

    /// Check if GNSS regularization is enabled.
    pub(crate) fn is_regularization_enabled(&self) -> bool {
        let active = self.active.read();
        active.is_regularization_enabled()
    }

    /// Get a read lock on the active manager for direct access.
    ///
    /// This is needed for covariance estimation which requires a reference to the manager.
    pub(crate) fn lock(&self) -> parking_lot::RwLockWriteGuard<'_, NdtManager> {
        // Check for ready swap before returning lock
        self.swap_if_ready();
        self.active.write()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::io::params::{
        BatchParams, CovarianceEstimationParams, CovarianceEstimationType, CovarianceParams,
        DynamicMapParams, FrameParams, InitialPoseParams, NdtAlgorithmParams, NdtParams,
        RegularizationParams, ScoreParams, SensorPointsParams, ValidationParams,
    };

    fn make_test_params() -> NdtParams {
        NdtParams {
            frame: FrameParams {
                base_frame: "base_link".to_string(),
                ndt_base_frame: "ndt_base_link".to_string(),
                map_frame: "map".to_string(),
            },
            sensor_points: SensorPointsParams {
                timeout_sec: 1.0,
                required_distance: 10.0,
            },
            ndt: NdtAlgorithmParams {
                trans_epsilon: 0.01,
                step_size: 0.1,
                resolution: 2.0,
                max_iterations: 30,
                num_threads: 4,
                use_line_search: false,
            },
            initial_pose: InitialPoseParams {
                particles_num: 200,
                n_startup_trials: 100,
                yaw_weight_sigma: 30.0,
            },
            validation: ValidationParams {
                initial_pose_timeout_sec: 1.0,
                initial_pose_distance_tolerance_m: 10.0,
                initial_to_result_distance_tolerance_m: 3.0,
                critical_upper_bound_exe_time_ms: 100.0,
                skipping_publish_num: 5,
            },
            score: ScoreParams {
                converged_param_type: 1,
                converged_param_transform_probability: 3.0,
                converged_param_nearest_voxel_transformation_likelihood: 2.3,
                compute_before_scores: false,
                no_ground_points: crate::io::params::NoGroundPointsParams {
                    enable: false,
                    z_margin_for_ground_removal: 0.8,
                },
            },
            covariance: CovarianceParams {
                output_pose_covariance: [0.0; 36],
                covariance_estimation_type: CovarianceEstimationType::Fixed,
                estimation: CovarianceEstimationParams::default(),
            },
            regularization: RegularizationParams {
                enabled: false,
                scale_factor: 0.01,
            },
            dynamic_map: DynamicMapParams {
                update_distance: 20.0,
                map_radius: 150.0,
                lidar_radius: 100.0,
                publish_loaded_map: false,
            },
            batch: BatchParams {
                enabled: false,
                max_queue_depth: 8,
                max_scan_age_ms: 100,
                batch_trigger: 4,
                timeout_ms: 20,
            },
            divergence: crate::io::params::DivergenceParams {
                nvtl_window_size: 10,
                nvtl_median_gate: 0.0,
            },
        }
    }

    #[test]
    fn test_dual_ndt_manager_creation() {
        let params = make_test_params();
        let manager = DualNdtManager::new(params).unwrap();

        assert!(!manager.is_update_in_progress());
        assert!(!manager.has_target());
    }

    #[test]
    fn test_blocking_set_target() {
        let params = make_test_params();
        let manager = DualNdtManager::new(params).unwrap();

        // Create some test points
        let points: Vec<[f32; 3]> = (0..100).map(|i| [i as f32 * 0.1, 0.0, 0.0]).collect();

        manager.set_target(&points).unwrap();
        assert!(manager.has_target());
    }

    #[test]
    fn test_background_update() {
        let params = make_test_params();
        let manager = DualNdtManager::new(params).unwrap();

        // Create some test points
        let points: Vec<[f32; 3]> = (0..100).map(|i| [i as f32 * 0.1, 0.0, 0.0]).collect();

        // Start background update
        let started = manager.start_background_update(points.clone());
        assert!(started);
        assert!(manager.is_update_in_progress());

        // Wait for update to complete
        std::thread::sleep(std::time::Duration::from_millis(100));

        // Check if swap is ready
        let swapped = manager.swap_if_ready();
        // May or may not be ready depending on timing
        if swapped {
            assert!(!manager.is_update_in_progress());
            assert!(manager.has_target());
        }
    }
}
