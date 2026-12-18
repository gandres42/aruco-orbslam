A ROS2 node that runs monocular ORB-SLAM3 and uses Aruco tags to provide metric-accurate scale, and uses a single tag with a known pose to anchor reconstruction/poses.

## Installation
The included devcontainer does the following:
1. Install dependencies
```
sudo apt install -y libgl1 ros-lyrical-cv-bridge libboost-all-dev libcppunit-dev libepoxy-dev python3-scipy python3-open3d
```
2. Install Pangolin from https://github.com/stevenlovegrove/Pangolin

3. Install ORB-SLAM3 from https://github.com/gandres42/ORB_SLAM3.git

4. Install ORB-SLAM3 PythonBindings from https://github.com/gandres42/ORB_SLAM-PythonBindings.git

5. Add the package to your workspace and build away
```
mkdir -p aruco_ws/src && cd aruco_ws/src
git clone https://github.com/gandres42/aruco-orbslam.git
cd ../..
colcon build
source install/setup.bash
```

## Setup
### Camera Configuration
Set the input video topic using `Topics.video`, by default this is `/BlueROV2/video`.

### Aruco Configuration
Update `Aruco.dictionary` to the correct dictionary and `Aruco.tags` to include the sizes of tags by their IDS.  The current configuration is set up for the Hinsdale 2025 dataset.  These are only used for scale recovery.

### Anchor Configuration
A single tag is used as an anchor to place SLAM outputs in a set frame.  Update `Anchor` settings to provide the real position and rotation of a single tag.  The current configuration is set up for the Hinsdale 2025 dataset.

Set `Anchor.use_anchor: 0` to disable anchoring.  Odometry then starts at the origin: the first camera pose is placed at (0, 0, 0) with identity orientation (x forward, y left, z up), and outputs are published immediately instead of waiting for anchor sightings.

### SLAM Configuration
Toggle ORB-SLAM3's Pangolin visualization using `Viewer.UseViewer`

## Usage
Start the node by running `ros2 run aruco_orbslam slam`.  3D map points, poses, and paths are published according to `Topics.*` in config.yaml.  By default, these are:

`/aruco/path`: Path

`/aruco/pose`: PoseStamped

`/aruco/pointcloud`: PointCloud2

`/aruco/scale`: Float32

Paths, poses and the point cloud are published unscaled, in ORB-SLAM's own units.  Multiply positions by the value on `/aruco/scale` (metres per SLAM unit) to get metres.  With anchoring enabled, the anchor's configured position is divided by the current scale, so scaled output puts the anchor tag at its configured pose.

### Running over a dataset
`ros2 run aruco_orbslam rescale_bag <input bag>` starts the node, plays the input bag into it, and records `/aruco/path`, `/aruco/scale` and the sensor topics to a bag in `~/aruco_ws/bags/`.  When playback ends, it writes a copy of the bag with every `/aruco/path` message multiplied by the final `/aruco/scale` estimate, so that path is in metres.  Use `-o` to choose the output bag, `-r` to slow playback if the node can't keep up, `--keep-raw` to keep the unscaled recording, and `--rescale-only` to treat the input bag as an existing recording and only rescale it.
