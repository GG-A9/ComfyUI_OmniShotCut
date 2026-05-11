import json
from fractions import Fraction
from comfy_api.latest._input_impl.video_types import VideoFromFile


class OmniShotCutVideoSplitter:
    @classmethod
    def INPUT_TYPES(s):
        return {
            "required": {
                "video": ("VIDEO",),
                "shots_json": ("STRING", {"forceInput": True}),
                "index": ("INT", {"default": 0, "min": 0, "max": 10000}),
            },
        }

    RETURN_TYPES = ("VIDEO",)
    RETURN_NAMES = ("video",)
    FUNCTION = "split_video"
    CATEGORY = "comfyui_OmniShotCut"

    def split_video(self, video, shots_json, index):
        if video is None:
            return (None,)

        try:
            # ── 1. 解析 JSON，取出 pred_ranges
            data = json.loads(shots_json) if isinstance(shots_json, str) else shots_json
            if isinstance(data, list) and len(data) > 0:
                data = data[0]

            ranges = data.get("pred_ranges", [])
            if not ranges:
                print("[OmniShotCut VideoSplitter] pred_ranges 为空，返回原视频")
                return (video,)

            # ── 2. 边界保护
            index = max(0, min(index, len(ranges) - 1))
            start_frame, end_frame = ranges[index]

            # ── 3. 获取帧率，把帧号换算成时间（秒）
            fps = float(video.get_frame_rate())   # VideoFromFile.get_frame_rate() -> Fraction
            if fps <= 0:
                fps = 24.0

            total_frames = video.get_frame_count()
            start_frame  = max(0, start_frame)
            end_frame    = min(total_frames - 1, end_frame)  # pred_ranges 是闭区间

            start_time = start_frame / fps
            # end_frame 是闭区间，持续时间 = (end_frame - start_frame + 1) 帧
            duration   = (end_frame - start_frame + 1) / fps

            print(f"[OmniShotCut VideoSplitter] index={index}, "
                  f"frames=[{start_frame}, {end_frame}], "
                  f"fps={fps:.3f}, start={start_time:.3f}s, duration={duration:.3f}s")

            # ── 4. 用 as_trimmed() 切割，返回新的 VideoFromFile
            clipped = VideoFromFile(
                video.get_stream_source(),
                start_time=start_time,
                duration=duration,
            )
            return (clipped,)

        except Exception as e:
            import traceback
            traceback.print_exc()
            print(f"[OmniShotCut VideoSplitter] 切割失败: {e}，返回原视频")
            return (video,)


NODE_CLASS_MAPPINGS = {
    "OmniShotCutVideoSplitter": OmniShotCutVideoSplitter
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "OmniShotCutVideoSplitter": "OmniShotCut VideoSplitter"
}
