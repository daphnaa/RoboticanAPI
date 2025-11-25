#!/usr/bin/env python3
import rclpy
from rclpy.node import Node
from rclpy.client import Client

from video_handler_interfaces.srv import SetVideoMode
from std_msgs.msg import Bool

import numpy as np
import cv2
from gi.repository import Gst, GstVideo

Gst.init(None)


class VideoExample(Node):
    def __init__(self):
        super().__init__("video_example")
        self.id = "R2"
        self.i = 0
        # ---- ROS2: service + keep-alive,----
        self.set_video_mode_srv: Client = self.create_client(
            srv_type=SetVideoMode,
            srv_name=f"/{self.id}/video_handler/set_video_mode",
        )

        self.gcs_keep_alive_publisher = self.create_publisher(
            Bool, f"/{self.id}/gcs_keep_alive", 10
        )
        self.gcs_keep_alive_timer = self.create_timer(
            1.0, self.gcs_keep_alive_timer_callback
        )

        self.video_on_timer = self.create_timer(
            3.0, self.video_on_timer_callback
        )

        # ---- GStreamer pipeline with appsink ----
        gst_pipeline = (
            "udpsrc port=5001 "
            "caps=application/x-rtp,media=(string)video,clock-rate=(int)90000,"
            "encoding-name=(string)H264,payload=(int)96 ! "
            "rtph264depay ! "
            "decodebin ! "
            "videoconvert ! "
            "video/x-raw,format=BGR ! "
            "appsink name=mysink emit-signals=true sync=false max-buffers=1 drop=true"
        )

        self.get_logger().info(f"Creating GStreamer pipeline:\n{gst_pipeline}")

        self.pipeline = Gst.parse_launch(gst_pipeline)
        self.appsink = self.pipeline.get_by_name("mysink")
        if self.appsink is None:
            self.get_logger().error("Failed to get appsink from pipeline")
            return

        # connect callback that will be called on every new frame
        self.appsink.connect("new-sample", self.on_new_sample)

        # optional: listen to bus errors
        bus = self.pipeline.get_bus()
        bus.add_signal_watch()
        bus.connect("message::error", self.on_gst_error)

        # start the pipeline
        ret = self.pipeline.set_state(Gst.State.PLAYING)
        if ret == Gst.StateChangeReturn.FAILURE:
            self.get_logger().error("Failed to set GStreamer pipeline to PLAYING")

    # ---------- ROS2 timers ----------

    def gcs_keep_alive_timer_callback(self):
        msg = Bool()
        msg.data = True
        self.gcs_keep_alive_publisher.publish(msg)

    def video_on_timer_callback(self):
        # run only once
        self.video_on_timer.cancel()

        req = SetVideoMode.Request()
        req.camera_id = 0
        req.playing = True
        req.port = 5001
        req.host = "127.0.0.1"
        HIGH_RESO = 640
        req.resolution_width = HIGH_RESO
        req.resolution_height = int(HIGH_RESO * 9 / 16)
        req.recording = False
        req.bitrate = SetVideoMode.Request.BITRATE_1500000
        req.fps = 0

        self.get_logger().info(
            f"send {self.set_video_mode_srv.srv_name} [{req}]"
        )

        future = self.set_video_mode_srv.call_async(req)

        def set_video_mode_cb(fut: rclpy.client.Future):
            result = fut.result()
            self.get_logger().info(f"{self.id}: set_video_mode_cb: {result.success}")

        future.add_done_callback(set_video_mode_cb)

    # ---------- GStreamer callbacks ----------

    def on_gst_error(self, bus, msg):
        err, debug = msg.parse_error()
        self.get_logger().error(f"GStreamer error: {err} (debug: {debug})")

    def on_new_sample(self, sink):
        """
        Called by GStreamer streaming thread whenever a new frame arrives.
        We convert GstSample → numpy array (BGR) and hand it to process_frame().
        """
        print("on_new_sample")
        sample = sink.emit("pull-sample")
        if sample is None:
            return Gst.FlowReturn.ERROR

        buf = sample.get_buffer()
        caps = sample.get_caps()

        # Get video info (width/height)
        info = GstVideo.VideoInfo()
        info.from_caps(caps)
        width, height = info.width, info.height

        success, map_info = buf.map(Gst.MapFlags.READ)
        if not success:
            self.get_logger().warn("Failed to map buffer")
            return Gst.FlowReturn.ERROR

        try:
            # data is in BGR interleaved, 3 channels
            frame = np.frombuffer(map_info.data, dtype=np.uint8)
            frame = frame.reshape((height, width, 3))
            print("Here is Frame")
            # IMPORTANT: copy if you plan to keep the frame after returning
            frame = frame.copy()

        finally:
            buf.unmap(map_info)

        # now we can use the frame in our own code
        self.process_frame(frame)

        return Gst.FlowReturn.OK

    # ---------- your logic on each frame ----------

    def process_frame(self, frame: np.ndarray):
        """
        frame is a numpy array, shape (H, W, 3), BGR.
        Plug your ORB-SLAM / VLM / ROS publishing logic here.
        """
        h, w, _ = frame.shape
        self.get_logger().info(f"Got frame: {w}x{h}")
        self.i+=1
        if np.mod(self.i, 100) == 0:
            cv2.imwrite(f"{self.id}_{self.i}.png", frame)
        # Example for VLM / Torch:
        # import torch
        # tensor = torch.from_numpy(frame).permute(2, 0, 1).unsqueeze(0)  # NCHW
        # tensor = tensor.to("cuda", non_blocking=True).float() / 255.0
        # result = your_vlm(tensor)

        # Example for ORB-SLAM3:
        # - convert to gray if needed
        # gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        # - wrap with cv_bridge and publish as sensor_msgs/Image to your SLAM node

    # ---------- cleanup ----------

    def destroy_node(self):
        # stop pipeline
        if hasattr(self, "pipeline") and self.pipeline is not None:
            self.pipeline.set_state(Gst.State.NULL)
        super().destroy_node()


def main(args=None):
    rclpy.init(args=args)
    node = VideoExample()
    try:
        rclpy.spin(node)
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
