import os
import cv2
import time
import rclpy
import orbslam3
import numpy as np
from collections import deque
from rclpy.node import Node
from scipy.optimize import curve_fit  # pyrefly: ignore[untyped-import]
from scipy.spatial.transform import Rotation
from nav_msgs.msg import Path
from cv_bridge import CvBridge
from sensor_msgs_py import point_cloud2
from std_msgs.msg import Header, Float32
from sensor_msgs.msg import Image, PointCloud2
from geometry_msgs.msg import Point, Pose, PoseStamped, Quaternion
from rclpy.executors import ExternalShutdownException
from ament_index_python.packages import get_package_share_directory
from scipy.spatial.transform import Rotation as R  # pyrefly: ignore[untyped-import]

# change of basis from the OpenCV camera body convention (x right, y down, z forward) to ROS (x forward, y left, z up)
CV_TO_ROS = np.array([
    [0.0, 0.0, 1.0],
    [-1.0, 0.0, 0.0],
    [0.0, -1.0, 0.0],
])

# change of basis from the aruco tag convention (x right, y up the marker, z out of its face) to ROS
# (x out of the face, y to the tag's left, z up the marker)
ARUCO_TO_ROS = np.array([
    [0.0, 0.0, 1.0],
    [1.0, 0.0, 0.0],
    [0.0, 1.0, 0.0],
])

# rotate SLAM path output by this
CAMERA_ROTATION = Rotation.from_euler('xyz', [0, 8, 0], degrees=True).as_matrix()

def interpolate_trajectory(keyframes, frames):
    """keyframe poses unchanged, with the tracked frames between each pair of keyframes bent to meet them

    keyframes and frames are lists of (timestamp, 3x4 camera-to-world pose, row major) from orbslam. a frame's pose
    is tracked relative to its reference keyframe, the one sharing the most map points and often an older one, so
    frames don't see later BA / loop closure changes to the keyframes after it and jump when the next one arrives.
    each segment keeps its frames' motion but is rotated about its first keyframe and shifted, a fraction growing
    linearly in time, so that it lands on the next keyframe. frames after the last keyframe are left as tracked.
    returns time ordered timestamps (n,) and poses (n, 3, 4)"""
    if not keyframes:
        return np.empty(0), np.empty((0, 3, 4))
    keyframes = np.asarray(keyframes, dtype=np.float64)
    frames = np.asarray(frames, dtype=np.float64).reshape(-1, 13)
    keyframes = keyframes[np.argsort(keyframes[:, 0], kind='stable')]
    kf_t, kf_T = keyframes[:, 0], keyframes[:, 1:].reshape(-1, 3, 4)

    # the frame a keyframe was made from has it as reference, so shares its pose: keep the keyframe. frames before
    # the first keyframe belong to no segment
    frames = frames[(frames[:, 0] > kf_t[0]) & ~np.isin(frames[:, 0], kf_t)]
    if not len(frames):
        return kf_t, kf_T
    f_t, f_T = frames[:, 0], frames[:, 1:].reshape(-1, 3, 4)
    seg = np.searchsorted(kf_t, f_t, side='right') - 1  # keyframe starting each frame's segment
    is_closed = seg < len(kf_t) - 1  # segment ends on a keyframe

    # per segment correction: rotation vector about the starting keyframe, then a shift
    rotvec = np.zeros((len(kf_t), 3))
    shift = np.zeros((len(kf_t), 3))
    segments, first = np.unique(seg, return_index=True)
    last = np.append(first[1:], len(seg)) - 1
    closed = segments < len(kf_t) - 1
    segments, first, last = segments[closed], first[closed], last[closed]
    if len(segments):
        # predict the pose at the next keyframe from the last frame, at the velocity from the frame (or starting
        # keyframe) before it, at most one frame step ahead (normally the keyframe is the very next frame)
        has_prev = last > first
        prev = np.maximum(last - 1, 0)
        prev_T = np.where(has_prev[:, None, None], f_T[prev], kf_T[segments])
        prev_t = np.where(has_prev, f_t[prev], kf_t[segments])
        step = np.clip((kf_t[segments + 1] - f_t[last]) / (f_t[last] - prev_t), 0.0, 1.0)
        R_last, p_last = f_T[last, :, :3], f_T[last, :, 3]
        R_prev, p_prev = prev_T[:, :, :3], prev_T[:, :, 3]
        delta_rotvec = R.from_matrix(R_prev.transpose(0, 2, 1) @ R_last).as_rotvec()
        delta_p = np.einsum('nji,nj->ni', R_prev, p_last - p_prev)  # in the previous camera frame
        R_pred = R_last @ R.from_rotvec(step[:, None] * delta_rotvec).as_matrix()
        p_pred = p_last + np.einsum('nij,nj->ni', R_last, step[:, None] * delta_p)

        # rotate the segment about its starting keyframe to the next keyframe's orientation, shift the remainder
        start_p, end_T = kf_T[segments, :, 3], kf_T[segments + 1]
        R_err = end_T[:, :, :3] @ R_pred.transpose(0, 2, 1)
        rotvec[segments] = R.from_matrix(R_err).as_rotvec()
        shift[segments] = end_T[:, :, 3] - start_p - np.einsum('nij,nj->ni', R_err, p_pred - start_p)

    # apply the growing fraction of each segment's correction to its frames
    start_t = kf_t[seg]
    duration = np.where(is_closed, kf_t[np.minimum(seg + 1, len(kf_t) - 1)] - start_t, 1.0)
    fraction = np.where(is_closed, (f_t - start_t) / duration, 0.0)
    R_frac = R.from_rotvec(fraction[:, None] * rotvec[seg]).as_matrix()
    start_p = kf_T[seg, :, 3]
    corrected = np.empty_like(f_T)
    corrected[:, :, :3] = R_frac @ f_T[:, :, :3]
    corrected[:, :, 3] = start_p + np.einsum('nij,nj->ni', R_frac, f_T[:, :, 3] - start_p) + fraction[:, None] * shift[seg]

    timestamps = np.concatenate([kf_t, f_t])
    poses = np.concatenate([kf_T, corrected])
    order = np.argsort(timestamps, kind='stable')
    return timestamps[order], poses[order]

def smooth_trajectory(timestamps, poses, anchor_times, sigma):
    """smooth the poses between anchors (keyframes), which keep their poses exactly

    timestamps (n,) are time ordered, poses (n, 3, 4) camera-to-world. every pose is replaced by a gaussian weighted
    (sigma seconds) local linear fit over its neighbours in time, which follows constant velocity motion without lag,
    including at the newest pose where only past neighbours exist. the fit's error at each anchor is then removed,
    linearly interpolated in time between anchors (held after the last one), so anchors stay exact and the path
    stays continuous through them"""
    n = len(timestamps)
    is_anchor = np.isin(timestamps, anchor_times)
    if sigma <= 0 or n < 3 or not is_anchor.any():
        return poses
    # furthest index offset to a neighbour within 3 sigma
    reach = int(np.max(np.searchsorted(timestamps, timestamps + 3 * sigma, side='right') - np.arange(n))) - 1
    if reach < 1:
        return poses

    # rotations as quaternions, each flipped into the previous one's hemisphere so neighbours can be averaged
    positions = poses[:, :, 3]
    quats = R.from_matrix(poses[:, :, :3]).as_quat()
    quats[1:] *= np.cumprod(np.where(np.sum(quats[1:] * quats[:-1], axis=1) < 0, -1.0, 1.0))[:, None]
    values = np.hstack([positions, quats])

    # weighted sums for a straight line fit around each pose: s* over weights, v* over values, by time offset power
    s0, s1, s2 = np.zeros(n), np.zeros(n), np.zeros(n)
    v0, v1 = np.zeros((n, 7)), np.zeros((n, 7))
    for offset in range(-reach, reach + 1):
        dst = np.arange(max(0, -offset), min(n, n - offset))
        src = dst + offset
        dt = timestamps[src] - timestamps[dst]
        w = np.exp(-0.5 * (dt / sigma) ** 2) * (np.abs(dt) <= 3 * sigma)
        s0[dst] += w
        s1[dst] += w * dt
        s2[dst] += w * dt * dt
        v0[dst] += w[:, None] * values[src]
        v1[dst] += (w * dt)[:, None] * values[src]
    # line value at dt = 0, or the weighted mean where the times don't span a line (a lone pose across a gap)
    det = s0 * s2 - s1 * s1
    spans = det > 1e-9 * s0 * s0 * sigma * sigma
    fit = np.where(spans[:, None], (s2[:, None] * v0 - s1[:, None] * v1) / np.where(spans, det, 1.0)[:, None], v0 / s0[:, None])
    smooth_p, smooth_R = fit[:, :3], R.from_quat(fit[:, 3:])

    # pin the anchors: subtract the smoothing error at the surrounding anchors, interpolated in time
    anchor_t = timestamps[is_anchor]
    err_p = positions[is_anchor] - smooth_p[is_anchor]
    err_r = (R.from_matrix(poses[is_anchor, :, :3]) * smooth_R[is_anchor].inv()).as_rotvec()
    lerp = lambda err: np.stack([np.interp(timestamps, anchor_t, err[:, i]) for i in range(3)], axis=1)
    smoothed = np.empty_like(poses)
    smoothed[:, :, :3] = (R.from_rotvec(lerp(err_r)) * smooth_R).as_matrix()
    smoothed[:, :, 3] = smooth_p + lerp(err_p)
    smoothed[is_anchor] = poses[is_anchor]
    return smoothed

def fit_gaussian(samples, min_samples=20, bins=40):
    """least squares gaussian fit to the histogram of samples, as (peak density per unit, centre, sigma), or None

    the histogram spans the median +- 5 robust sigmas (from the median absolute deviation), so far outliers are left
    out and nearer ones barely pull the fit, unlike a mean. None with too few samples, no spread, or a failed fit"""
    samples = np.asarray(samples, dtype=np.float64)
    if len(samples) < min_samples:
        return None
    median = float(np.median(samples))
    spread = 1.4826 * float(np.median(np.abs(samples - median)))  # equals sigma for gaussian samples
    if not spread > 0:
        return None
    counts, edges = np.histogram(samples, bins=np.linspace(median - 5 * spread, median + 5 * spread, bins + 1))
    width = edges[1] - edges[0]
    centres = edges[:-1] + width / 2
    gaussian = lambda x, peak, centre, sigma: peak * np.exp(-0.5 * ((x - centre) / sigma) ** 2)
    try:
        peak, centre, sigma = curve_fit(gaussian, centres, counts, p0=(counts.max(), median, spread))[0]
    except (RuntimeError, ValueError):  # no convergence
        return None
    sigma = abs(sigma)
    if not (np.isfinite([peak, centre, sigma]).all() and peak > 0 and edges[0] <= centre <= edges[-1]):
        return None
    return float(peak / width), float(centre), float(sigma)

class ScaleDistributionPlot:
    """live histogram of the scale samples on ax, with the scale in use and the samples' median marked, and the
    gaussian fit from fit_gaussian drawn over it

    cheap enough to call update() on every frame: the axes are built once, and the changing artists are blitted over
    a cached background, with a full redraw only when the y axis steps (to the next 1, 2, 5 x 10^n) or the window
    changes. the x axis is fixed (0 to 3 by default), the count of samples outside it is noted in the title"""

    def __init__(self, ax, low=0.0, high=3.0, bin_width=0.025):
        from matplotlib.collections import PolyCollection
        self.ax = ax
        self.canvas = ax.figure.canvas
        self.edges = np.arange(low, high + bin_width / 2, bin_width)
        self.bin_width = bin_width
        self.curve_x = np.linspace(low, high, 600)
        ax.set_xlabel('scale (metres per slam unit)', color='#666666')
        ax.set_ylabel('samples', color='#666666')
        ax.tick_params(colors='#666666', length=0)
        ax.grid(axis='y', color='#e5e5e5', linewidth=0.8)
        ax.set_axisbelow(True)
        for side in ('top', 'right', 'left'):
            ax.spines[side].set_visible(False)
        ax.spines['bottom'].set_color('#b3b3b3')

        # all bars as one collection (far quicker to draw than a patch each), surface coloured edges leave a gap
        # between neighbouring bars
        self.bars = ax.add_collection(PolyCollection([], facecolor='#257de0', edgecolor='#ffffff'))
        self.curve, = ax.plot([], [], color='#f47230', linewidth=2)
        self.curve_label = ax.text(0, 0, '', color='#191919', fontsize=9, ha='left', va='bottom', clip_on=True)
        # labels sit on opposite sides of their lines so they don't overlap when the two values are close
        self.markers = [
            (ax.axvline(np.nan, color='#191919', linestyle=style, linewidth=1.5),
             ax.text(0, 0, '', color='#191919', fontsize=9, ha=align, va='top', clip_on=True), name, align)
            for name, style, align in (('median', '--', 'left'), ('in use', '-', 'right'))
        ]
        self.title = ax.set_title('', color='#191919', loc='left')
        ax.set_xlim(low, high)
        ax.set_ylim(0, 10)

        # changing artists are left out of full redraws and drawn over the cached background instead
        self.dynamic = [self.bars, self.curve, self.curve_label, self.title]
        for line, label, _, _ in self.markers:
            self.dynamic += [line, label]
        for artist in self.dynamic:
            artist.set_animated(True)
        self.background = None
        self.canvas.mpl_connect('draw_event', self.on_draw)
        self.update([], 1.0)

    def on_draw(self, _event):
        """after a full redraw, cache it as the background and draw the changing artists over it"""
        self.background = self.canvas.copy_from_bbox(self.ax.figure.bbox)
        self.draw_dynamic()

    def draw_dynamic(self):
        for artist in self.dynamic:
            self.ax.draw_artist(artist)

    def update(self, samples, scale, fit=None):
        """show these samples, scale in use and fit (peak density, centre, sigma) or None"""
        samples = np.asarray(samples, dtype=np.float64)
        counts = np.histogram(samples, self.edges)[0]
        left, right = self.edges[:-1], self.edges[1:]
        bottom = np.zeros_like(left)
        self.bars.set_verts(np.stack([np.stack(corner, axis=1) for corner in
                                      ((left, bottom), (left, counts), (right, counts), (right, bottom))], axis=1))
        self.bars.set_linewidth(np.where(counts > 0, 1.0, 0.0))  # empty bins would draw an edge along the axis

        if fit is not None:  # as expected samples per histogram bin
            density, centre, sigma = fit
            peak = density * self.bin_width
            self.curve.set_data(self.curve_x, peak * np.exp(-0.5 * ((self.curve_x - centre) / sigma) ** 2))
            self.curve_label.set_position((centre + sigma, peak * np.exp(-0.5)))
            self.curve_label.set_text(f' gaussian fit, sigma {sigma:.4f}')
        else:
            peak = 0.0
            self.curve.set_data([], [])
            self.curve_label.set_text('')

        # y axis top at the next 1, 2 or 5 x 10^n above the tallest bar, so it changes only now and then
        needed = 1.1 * max(10.0, counts.max(), peak)
        magnitude = 10.0 ** np.floor(np.log10(needed))
        ymax = next(step * magnitude for step in (1, 2, 5, 10) if step * magnitude >= needed)
        rescaled = ymax != self.ax.get_ylim()[1]
        if rescaled:
            self.ax.set_ylim(0, ymax)

        values = (float(np.median(samples)), scale) if len(samples) else (np.nan, np.nan)
        for (line, label, name, align), value in zip(self.markers, values):
            line.set_xdata([value, value])
            label.set_position((value if np.isfinite(value) else 0, ymax))
            label.set_text('' if not np.isfinite(value) else f' {name} {value:.4f}' if align == 'left' else f'{name} {value:.4f} ')

        outside = len(samples) - int(counts.sum())
        low, high = self.edges[0], self.edges[-1]
        self.title.set_text('scale samples: waiting for tag sightings' if not len(samples) else
                            f'scale samples: {len(samples)}' + (f', {outside} outside {low:g} to {high:g}' if outside else ''))

        # full redraw (which recaches the background) when the axis changed or there's no background yet
        if rescaled or self.background is None or not self.canvas.supports_blit:
            self.background = None
            self.canvas.draw_idle()
        else:
            self.canvas.restore_region(self.background)
            self.draw_dynamic()
            self.canvas.blit(self.ax.figure.bbox)

class ScaledOrbNode(Node):
    def __init__(self):
        super().__init__('scaled_orb_node')
        self.bridge = CvBridge()

        # node params live in the same settings file orb-slam3 uses
        settings_file = os.path.join(get_package_share_directory('aruco_orbslam'), 'config', 'config.yaml')
        fs = cv2.FileStorage(settings_file, cv2.FILE_STORAGE_READ) # pyrefly: ignore[bad-argument-count]

        def real(key, default=0.0) -> float:
            node = fs.getNode(key)
            return default if node.empty() else node.real()

        def string(key) -> str:
            return fs.getNode(key).string()

        # camera calibration (full resolution)
        self.camera_matrix = np.array([
            [real('Camera.fx'), 0.0, real('Camera.cx')],
            [0.0, real('Camera.fy'), real('Camera.cy')],
            [0.0, 0.0, 1.0],
        ])
        self.dist_coeffs = np.array([real(k) for k in ('Camera.k1', 'Camera.k2', 'Camera.p1', 'Camera.p2', 'Camera.k3')])
        self.image_scale = real('Camera.imageScale', 1.0)

        # point cloud
        self.pointcloud_min_observations = int(real('PointCloud.minObservations'))
        self.pointcloud_period = 1.0 / real('PointCloud.rate')
        self.last_pointcloud_time = 0.0

        # aruco detector and each tag's corners in its own frame, keyed by tag id
        dictionary = cv2.aruco.getPredefinedDictionary(getattr(cv2.aruco, string('Aruco.dictionary'))) # pyrefly: ignore[missing-attribute]
        self.detector = cv2.aruco.ArucoDetector(dictionary, cv2.aruco.DetectorParameters()) # pyrefly: ignore[missing-attribute]
        self.tag_corners = {}
        tags = fs.getNode('Aruco.tags')
        for tag in (tags.at(i) for i in range(tags.size())):
            half = tag.getNode('size').real() / 2.0
            self.tag_corners[int(tag.getNode('id').real())] = half * np.array([[-1, 1, 0], [1, 1, 0], [1, -1, 0], [-1, -1, 0]], dtype=np.float32)

        # anchor tag: published poses and points are moved so it sits at its configured pose, averaged over a
        # rolling history of sightings and published once there are enough of them. with anchoring disabled the
        # output starts at the origin instead, in the first camera pose's frame
        self.anchor_id = int(real('Anchor.id', -1)) if real('Anchor.use_anchor', 1.0) else None
        if self.anchor_id is None:
            self.get_logger().info('anchoring disabled, odometry starts at the origin')
        elif self.anchor_id not in self.tag_corners:
            if self.anchor_id >= 0:
                self.get_logger().warning(f'anchor tag {self.anchor_id} has no size in Aruco.tags, anchoring disabled')
            self.anchor_id = None
        self.anchor_position = np.array([real('Anchor.px'), real('Anchor.py'), real('Anchor.pz')])
        self.anchor_rotation = R.from_euler('xyz', [real('Anchor.rx'), real('Anchor.ry'), real('Anchor.rz')], degrees=True).as_matrix()
        self.anchor_min_observations = max(1, int(real('Anchor.observations')))
        self.anchor_samples = deque(maxlen=max(self.anchor_min_observations, int(real('Anchor.history'))))

        # metric scale is the centre of a gaussian fit to a rolling history of samples
        self.scale = 1.0
        self.scale_fit = None
        self.scale_samples = deque(maxlen=int(real('Scale.history')))
        self.map_start = None

        # live histogram of the scale samples, redrawn every camera frame
        self.scale_plot = None
        if real('Scale.plot', 0.0):
            import matplotlib.pyplot as plt  # only needed (and only needs a display) when plotting
            plt.ion()
            figure, axes = plt.subplots(num='scale samples', figsize=(7, 4))
            self.scale_plot = ScaleDistributionPlot(axes)
            figure.show()

        # gaussian smoothing (seconds) of the published path between keyframes, 0 to disable
        self.smoothing = real('Trajectory.smoothing', 0.0)

        # orb-slam3
        self.slam = orbslam3.System(string('ORB.vocabulary'), settings_file, orbslam3.Sensor.MONOCULAR)
        self.slam.set_use_viewer(string('Viewer.UseViewer') == 'True')
        self.slam.initialize()

        # pub sub blub blub
        self.frame_id = string('Topics.frameId')
        self.cam_sub = self.create_subscription(Image, string('Topics.video'), self.camera_cb, 1)
        self.trajectory_publisher = self.create_publisher(Path, string('Topics.trajectory'), 1)
        self.keyframe_publisher = self.create_publisher(Path, string('Topics.keyframes') or string('Topics.trajectory') + '/keyframes', 1)
        self.pose_publisher = self.create_publisher(PoseStamped, string('Topics.pose'), 1)
        self.pointcloud_publisher = self.create_publisher(PointCloud2, string('Topics.pointcloud'), 1)
        self.scale_publisher = self.create_publisher(Float32, string('Topics.scale'), 1)
        fs.release()

    def camera_cb(self, msg: Image):
        frame = self.bridge.imgmsg_to_cv2(msg, 'bgr8')

        # update orbslam using downscaled image
        slam_frame = frame
        if self.image_scale != 1.0:
            slam_frame = cv2.resize(frame, None, fx=self.image_scale, fy=self.image_scale, interpolation=cv2.INTER_AREA) # pyrefly: ignore[bad-argument-type]
        timestamp = time.monotonic()
        tracked = self.slam.process_image_mono(slam_frame, timestamp)

        # SLAM trajectory: keyframe poses with the tracked frames between them, 3x4 camera-to-world poses
        keyframes = self.slam.get_keyframe_points()
        self.check_map_reset(keyframes[0][0] if keyframes else None)
        timestamps, poses = interpolate_trajectory(keyframes, self.slam.get_trajectory_points())

        # sample scale and anchor from frames that were localized (so the latest trajectory entry is their pose)
        localized = tracked and len(timestamps) > 0 and timestamps[-1] == timestamp
        if localized:
            detections = self.detect_tags(frame)
            if detections:
                self.update_scale(frame, detections, poses[-1])
                self.update_anchor(detections, timestamps[-1], poses[-1])

        # publish SLAM trajectory, current pose and pointcloud, once anchored if anchoring is enabled
        if len(timestamps) and (self.anchor_id is None or self.anchored()):
            rotation, translation = self.alignment(timestamps, poses)
            header = Header(stamp=msg.header.stamp, frame_id=self.frame_id)
            smoothed = smooth_trajectory(timestamps, poses, np.asarray(keyframes, dtype=np.float64)[:, 0], self.smoothing)
            self.publish_trajectory(header, smoothed, rotation, translation, localized)
            self.publish_keyframes(header, np.asarray(keyframes, dtype=np.float64)[:, 1:].reshape(-1, 3, 4), rotation, translation)
            self.publish_pointcloud(header, rotation, translation)

        self.scale_publisher.publish(Float32(data=self.scale))
        self.plot_scale()

    def check_map_reset(self, map_start):
        """detect orbslam restarts by a change of first keyframe (never culled), scale and anchor belong to the old map"""
        if map_start == self.map_start:
            return
        if self.scale_samples or self.anchor_samples:
            self.get_logger().info('slam map reset, restarting scale estimation and anchor search')
        self.map_start = map_start
        self.scale = 1.0
        self.scale_fit = None
        self.scale_samples.clear()
        self.anchor_samples.clear()

    def detect_tags(self, frame):
        """pose of every visible known tag in the camera frame (CV convention, metres), keyed by tag id"""
        corners, ids, _ = self.detector.detectMarkers(frame)
        if ids is None:
            return {}
        detections = {}
        for marker_corners, marker_id in zip(corners, ids.flatten()):
            object_points = self.tag_corners.get(int(marker_id))
            if object_points is None:
                continue
            ok, rvec, tvec = cv2.solvePnP(object_points, marker_corners[0], self.camera_matrix, self.dist_coeffs, flags=cv2.SOLVEPNP_IPPE_SQUARE)
            if ok:
                detections[int(marker_id)] = (marker_corners[0], rvec.reshape(3), tvec.reshape(3))
        return detections

    def update_scale(self, frame, detections, current_pose):
        """add a scale sample from known aruco tag sizes, scale is the centre of a gaussian fit to the recent samples"""
        # calculate image mask where detected tags hold their estimated distance using known sizes
        distance_mask = np.zeros(frame.shape[:2], dtype=np.float32)
        for marker_corners, _, tvec in detections.values():
            cv2.fillConvexPoly(distance_mask, marker_corners.astype(np.int32), float(np.linalg.norm(tvec))) # pyrefly: ignore[bad-argument-type]

        # get tracked features (u, v, x, y, z) in the 2D input image
        features = np.array(self.slam.get_tracked_features(), dtype=np.float64).reshape(-1, 5)
        height, width = distance_mask.shape
        xs = np.clip(np.round(features[:, 0] / self.image_scale).astype(int), 0, width - 1)
        ys = np.clip(np.round(features[:, 1] / self.image_scale).astype(int), 0, height - 1)

        # calculate ratio of aruco and orbslam distances for all features within aruco masks
        metric_distances = distance_mask[ys, xs]
        on_tag = metric_distances > 0
        if not on_tag.any():
            return
        camera_position = current_pose[:, 3]
        slam_distances = np.linalg.norm(features[on_tag, 2:5] - camera_position, axis=1)
        ratio = np.min(metric_distances[on_tag] / slam_distances)
        if np.isfinite(ratio):
            self.scale_samples.append(ratio)
            # the centre of a gaussian fit to the samples, the median until there are enough of them to fit
            self.scale_fit = fit_gaussian(self.scale_samples)
            self.scale = self.scale_fit[1] if self.scale_fit else float(np.median(self.scale_samples))

    def plot_scale(self):
        """redraw the scale sample histogram, called from the camera callback on the spinning (main) thread as
        matplotlib's gui needs"""
        if self.scale_plot is None:
            return
        import matplotlib.pyplot as plt
        figure = self.scale_plot.ax.figure
        if not plt.fignum_exists(figure.number):  # window closed: stop plotting
            self.scale_plot = None
            return
        self.scale_plot.update(self.scale_samples, self.scale, self.scale_fit)
        figure.canvas.flush_events()  # let the window paint and respond

    def anchored(self):
        return self.anchor_id is not None and len(self.anchor_samples) >= self.anchor_min_observations

    def update_anchor(self, detections, current_time, current_pose):
        """add a sighting of the anchor tag, the oldest one drops out once the history is full"""
        if self.anchor_id not in detections:
            return
        was_anchored = self.anchored()
        _, rvec, tvec = detections[self.anchor_id]
        # keep the frame's timestamp so its pose can be looked up again after bundle adjustment / loop closure,
        # and the tag offset in metres so the anchor follows the scale estimate
        self.anchor_samples.append((
            current_time,
            current_pose,
            cv2.Rodrigues(rvec)[0] @ ARUCO_TO_ROS.T,
            tvec,
        ))
        if not was_anchored and self.anchored():
            self.get_logger().info(f'anchor tag {self.anchor_id} seen {self.anchor_min_observations} times, aligning output to it')

    def alignment(self, timestamps, poses):
        """rotation and translation taking scaled slam world points to the published frame"""
        if not self.anchored():
            # first camera pose becomes the origin, with its body axes in ROS convention (x forward, z up)
            rotation = CV_TO_ROS @ poses[0, :, :3].T
            return rotation, -self.scale * rotation @ poses[0, :, 3]

        # camera pose at each sighting, refined by orbslam where that frame is still in the (time ordered) trajectory
        sample_times, camera_poses, tag_rotations, tag_translations = (np.array(column) for column in zip(*self.anchor_samples))
        index = np.minimum(np.searchsorted(timestamps, sample_times), len(timestamps) - 1)
        found = timestamps[index] == sample_times
        camera_poses[found] = poses[index[found]]
        camera_rotations, camera_positions = camera_poses[:, :, :3], camera_poses[:, :, 3]

        # average anchor tag pose in the scaled slam world
        tag_rotation = R.from_matrix(camera_rotations @ tag_rotations).mean().as_matrix()
        tag_position = np.mean(self.scale * camera_positions + np.einsum('nij,nj->ni', camera_rotations, tag_translations), axis=0)

        # move the tag onto its configured pose: T_out = T_anchor * inv(T_tag)
        rotation = self.anchor_rotation @ tag_rotation.T
        return rotation, self.anchor_position - rotation @ tag_position

    def to_path(self, header, poses, rotation, translation):
        """slam camera-to-world poses as a path in the published frame, with camera body axes in ROS convention"""
        positions = (self.scale * poses[:, :, 3] @ rotation.T + translation) @ CAMERA_ROTATION.T
        quaternions = R.from_matrix(CAMERA_ROTATION @ rotation @ poses[:, :, :3] @ CV_TO_ROS.T).as_quat()  # x, y, z, w
        return Path(header=header, poses=[
            PoseStamped(header=header, pose=Pose(position=Point(x=x, y=y, z=z), orientation=Quaternion(x=qx, y=qy, z=qz, w=qw)))
            for (x, y, z), (qx, qy, qz, qw) in zip(positions.tolist(), quaternions.tolist())
        ])

    def publish_keyframes(self, header, poses, rotation, translation):
        """Publish the keyframe-only trajectory, transformed like the full one, to compare against it"""
        self.keyframe_publisher.publish(self.to_path(header, poses, rotation, translation))

    def publish_trajectory(self, header, poses, rotation, translation, localized):
        """Publish the camera trajectory, and the latest pose if it is this frame's"""
        path = self.to_path(header, poses, rotation, translation)
        self.trajectory_publisher.publish(path)
        if localized:
            self.pose_publisher.publish(path.poses[-1])

    def publish_pointcloud(self, header, rotation, translation):
        """Publish the slam map in the same frame as the trajectory"""
        now = time.monotonic()
        if now - self.last_pointcloud_time < self.pointcloud_period:
            return
        self.last_pointcloud_time = now

        points = np.array(self.slam.get_map_points(self.pointcloud_min_observations), dtype=np.float64).reshape(-1, 3)
        points = self.scale * points @ rotation.T + translation
        self.pointcloud_publisher.publish(point_cloud2.create_cloud_xyz32(header, points.astype(np.float32)))

def main(args=None):
    rclpy.init(args=args)
    node = ScaledOrbNode()
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()
