"""run the slam node over a recorded dataset, record its output alongside the sensor topics, then rescale the path

1. starts `ros2 run aruco_orbslam slam` and `ros2 bag record`, and once both are listening plays the dataset bag
   (only the sensor topics below, started paused and resumed so no message is missed)
2. when playback ends and the node has caught up, stops the recorder and node, then writes a copy of the recorded bag
   with every /aruco/path message's positions multiplied by the final /aruco/scale estimate (metres per slam unit)

the raw recording is written next to the output as <output>_raw and removed afterwards unless --keep-raw is given.
with --rescale-only, step 1 is skipped and the input bag is taken as an existing recording to rescale"""

import os
import time
import shutil
import signal
import argparse
import subprocess
from datetime import datetime

import rclpy
import rosbag2_py
from rclpy.node import Node
from rclpy.serialization import deserialize_message, serialize_message
from nav_msgs.msg import Path
from std_msgs.msg import Float32
from rosbag2_interfaces.srv import Resume

DEFAULT_OUTPUT_DIR = '~/aruco_ws/bags'

PATH_TOPIC = '/aruco/path'
SCALE_TOPIC = '/aruco/scale'
VIDEO_TOPIC = '/BlueROV2/video'

# sensor topics played from the dataset (and recorded), plus the slam node's outputs (recorded)
PLAYED_TOPICS = [
    VIDEO_TOPIC,
    '/mavros/global_position/rel_alt',
    '/mavros/imu/data',
    '/oculus/drawn_sonar',
    '/oculus/drawn_sonar_rect',
]
SLAM_TOPICS = [PATH_TOPIC, SCALE_TOPIC]
RECORDED_TOPICS = SLAM_TOPICS + PLAYED_TOPICS

SLAM_NODE = 'scaled_orb_node'
RECORDER_NODE = 'rosbag2_recorder'
PLAYER_RESUME_SERVICE = '/rosbag2_player/resume'


def log(text):
    print(f'[rescale_bag] {text}', flush=True)


def start(command):
    """start a command in its own process group, so an interrupt reaches `ros2 run`'s child too"""
    log('starting: ' + ' '.join(command))
    return subprocess.Popen(command, start_new_session=True)


def stop(process, name, timeout=20.0):
    """interrupt a process group (as ctrl-c would) and wait for it, escalating if it doesn't exit"""
    if process is None or process.poll() is not None:
        return
    log(f'stopping {name}')
    for sig, wait in ((signal.SIGINT, timeout), (signal.SIGTERM, 5.0), (signal.SIGKILL, 5.0)):
        try:
            os.killpg(process.pid, sig)
        except ProcessLookupError:
            return
        try:
            process.wait(wait)
            return
        except subprocess.TimeoutExpired:
            log(f'{name} still running after {sig.name}')


class Watcher(Node):
    """checks who is subscribed to what, and resumes the paused player"""

    def __init__(self):
        super().__init__('rescale_bag_watcher')
        self.resume_client = self.create_client(Resume, PLAYER_RESUME_SERVICE)

    def subscribed(self, node_name, topics):
        return all(any(info.node_name == node_name for info in self.get_subscriptions_info_by_topic(topic))
                   for topic in topics)

    def wait_until(self, condition, what, timeout, processes=()):
        """spin until condition() holds, failing on timeout or when a needed process exits"""
        log(f'waiting for {what}')
        deadline = time.monotonic() + timeout
        while not condition():
            for name, process in processes:
                if process.poll() is not None:
                    raise RuntimeError(f'{name} exited (code {process.returncode}) while waiting for {what}')
            if time.monotonic() > deadline:
                raise RuntimeError(f'timed out after {timeout:.0f}s waiting for {what}')
            rclpy.spin_once(self, timeout_sec=0.2)

    def resume_player(self, timeout=10.0):
        if not self.resume_client.wait_for_service(timeout_sec=timeout):
            raise RuntimeError(f'player resume service {PLAYER_RESUME_SERVICE} not available')
        future = self.resume_client.call_async(Resume.Request())
        rclpy.spin_until_future_complete(self, future, timeout_sec=timeout)
        response = future.result()
        if response is None or response.return_code != Resume.Response.RETURN_CODE_SUCCESS:
            raise RuntimeError(f'resuming the player failed: {response.error_string if response else "no response"}')


def record(input_bag, raw_bag, rate, startup_timeout, settle):
    """run the slam node over input_bag, recording RECORDED_TOPICS to raw_bag"""
    slam = recorder = player = None
    rclpy.init()
    watcher = Watcher()
    try:
        # the node loads the orb vocabulary before it subscribes to the video, which can take a while
        slam = start(['ros2', 'run', 'aruco_orbslam', 'slam'])
        watcher.wait_until(lambda: watcher.subscribed(SLAM_NODE, [VIDEO_TOPIC]), 'the slam node to subscribe to the video',
                           startup_timeout, [('slam node', slam)])

        recorder = start(['ros2', 'bag', 'record', '-s', 'mcap', '-o', raw_bag, '--topics', *RECORDED_TOPICS])
        watcher.wait_until(lambda: watcher.subscribed(RECORDER_NODE, SLAM_TOPICS), 'the recorder to subscribe to the slam topics',
                           30.0, [('slam node', slam), ('recorder', recorder)])

        # paused, so the recorder can discover the played topics before any message goes out
        player = start(['ros2', 'bag', 'play', input_bag, '--start-paused', '--disable-keyboard-controls',
                        '-r', str(rate), '--topics', *PLAYED_TOPICS])
        watcher.wait_until(lambda: watcher.subscribed(RECORDER_NODE, PLAYED_TOPICS), 'the recorder to subscribe to the played topics',
                           30.0, [('slam node', slam), ('recorder', recorder), ('player', player)])
        watcher.resume_player()
        log('playing')

        while player.poll() is None:
            for name, process in (('slam node', slam), ('recorder', recorder)):
                if process.poll() is not None:
                    raise RuntimeError(f'{name} exited (code {process.returncode}) during playback')
            rclpy.spin_once(watcher, timeout_sec=0.5)
        if player.returncode != 0:
            raise RuntimeError(f'bag play exited with code {player.returncode}')

        # let the node finish the last frames before the recording stops
        log(f'playback finished, waiting {settle:g}s for the slam node to catch up')
        time.sleep(settle)
    finally:
        stop(player, 'player')
        stop(recorder, 'recorder')  # first, so it finalizes the bag while the node is still publishing
        stop(slam, 'slam node')
        watcher.destroy_node()
        rclpy.try_shutdown()


def open_reader(bag, topics=None):
    reader = rosbag2_py.SequentialReader()
    reader.open(rosbag2_py.StorageOptions(uri=bag), rosbag2_py.ConverterOptions('', ''))
    if topics:
        reader.set_filter(rosbag2_py.StorageFilter(topics=topics))
    return reader


def final_scale(bag):
    """the last scale estimate published in the bag"""
    reader = open_reader(bag, [SCALE_TOPIC])
    scale = None
    while reader.has_next():
        data = reader.read_next_ext()[1]
        scale = deserialize_message(data, Float32).data
    reader.close()
    if scale is None:
        raise RuntimeError(f'no {SCALE_TOPIC} messages in {bag}')
    return float(scale)


def rescale(raw_bag, output_bag):
    """copy raw_bag to output_bag with every path message's positions multiplied by the final scale"""
    scale = final_scale(raw_bag)
    log(f'final scale {scale:.6f} metres per slam unit')
    if scale == 1.0:
        log('warning: a scale of exactly 1.0 is the value before any tag sighting, the path is probably not metric')

    reader = open_reader(raw_bag)
    writer = rosbag2_py.SequentialWriter()
    writer.open(rosbag2_py.StorageOptions(uri=output_bag, storage_id='mcap'), rosbag2_py.ConverterOptions('cdr', 'cdr'))
    for topic in reader.get_all_topics_and_types():
        writer.create_topic(topic)

    paths = 0
    while reader.has_next():
        topic, data, recv_timestamp, send_timestamp = reader.read_next_ext()
        if topic == PATH_TOPIC:
            path = deserialize_message(data, Path)
            for stamped in path.poses:
                position = stamped.pose.position
                position.x, position.y, position.z = scale * position.x, scale * position.y, scale * position.z
            data = serialize_message(path)
            paths += 1
        writer.write(topic, data, recv_timestamp, send_timestamp)
    writer.close()  # writes the bag's metadata
    if not paths:
        log(f'warning: no {PATH_TOPIC} messages in {raw_bag} (the anchor tag may never have been seen enough)')
    log(f'rescaled {paths} path messages into {output_bag}')


def main(args=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('input', help='dataset bag to play, or with --rescale-only the recording to rescale')
    parser.add_argument('-o', '--output', help=f'rescaled bag to write (default {DEFAULT_OUTPUT_DIR}/<dataset>_<time>)')
    parser.add_argument('-r', '--rate', type=float, default=1.0, help='playback rate (default 1.0)')
    parser.add_argument('--keep-raw', action='store_true', help='keep the unscaled recording, <output>_raw')
    parser.add_argument('--rescale-only', action='store_true', help='skip running, rescale the input recording (default output <input>_scaled)')
    parser.add_argument('--startup-timeout', type=float, default=180.0, help='seconds to wait for the slam node to start (default 180)')
    parser.add_argument('--settle', type=float, default=3.0, help='seconds to keep recording after playback ends (default 3)')
    options = parser.parse_args(args)

    input_bag = os.path.expanduser(options.input).rstrip('/')
    if not os.path.exists(input_bag):
        parser.error(f'{input_bag} does not exist')
    if options.output:
        output_bag = os.path.expanduser(options.output)
    elif options.rescale_only:
        output_bag = input_bag + '_scaled'
    else:
        dataset = '_'.join(input_bag.split('/')[-2:])  # e.g. r2_front
        output_bag = os.path.join(os.path.expanduser(DEFAULT_OUTPUT_DIR), f'{dataset}_{datetime.now():%Y%m%d_%H%M%S}')
    raw_bag = input_bag if options.rescale_only else output_bag + '_raw'

    for bag in (output_bag,) if options.rescale_only else (output_bag, raw_bag):
        if os.path.exists(bag):
            parser.error(f'{bag} already exists')
    os.makedirs(os.path.dirname(output_bag) or '.', exist_ok=True)

    try:
        if not options.rescale_only:
            record(input_bag, raw_bag, options.rate, options.startup_timeout, options.settle)
        rescale(raw_bag, output_bag)
    except (RuntimeError, KeyboardInterrupt) as error:
        log(f'failed: {error or "interrupted"}' + (f', recording left at {raw_bag}' if os.path.exists(raw_bag) else ''))
        raise SystemExit(1)

    if not options.rescale_only and not options.keep_raw:
        shutil.rmtree(raw_bag)
        log(f'removed {raw_bag}')
    log(f'done: {output_bag}')


if __name__ == '__main__':
    main()
