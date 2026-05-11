import os
import json
import torch
import numpy as np
from PIL import Image
import folder_paths

class OmniShotCutDetector:
    def __init__(self):
        pass

    @classmethod
    def INPUT_TYPES(s):
        return {
            "required": {
                "model": ("OMNI_MODEL",), 
                "video": ("VIDEO",), # 保持 VIDEO 类型
                "mode": (["clean_shot", "default"], {"default": "clean_shot"}),
                "num_context_frames": ("INT", {"default": 5, "min": 1, "max": 100}),
                "preview_max_pages": ("INT", {"default": 4, "min": 1, "max": 10}),
                "preview_frames_per_page": ("INT", {"default": 264, "min": 1, "max": 1000}),
            }
        }

    RETURN_TYPES = ("STRING", "IMAGE")
    RETURN_NAMES = ("shots_json", "preview")
    FUNCTION = "detect_shots"
    CATEGORY = "comfyui_OmniShotCut"

    def detect_shots(self, model, video, mode, num_context_frames, preview_max_pages, preview_frames_per_page):
        if model is None:
            return ("Error: Model input is empty", torch.zeros(1, 64, 64, 3))

        # --- 强力路径解析逻辑 ---
        video_path = ""

        # 1. 如果输入直接是字符串路径
        if isinstance(video, str):
            video_path = video
        # 2. 适配 ComfyUI 原生 VideoFromFile 对象（comfy_api.latest._input_impl.video_types）
        #    该对象提供 get_stream_source() 方法，返回文件路径字符串或 BytesIO
        elif hasattr(video, "get_stream_source"):
            import io
            source = video.get_stream_source()
            if isinstance(source, str):
                video_path = source
            elif isinstance(source, io.BytesIO):
                # BytesIO 无法直接作为文件路径，需先写入临时文件
                import tempfile
                suffix = ".mp4"
                tmp = tempfile.NamedTemporaryFile(delete=False, suffix=suffix)
                source.seek(0)
                tmp.write(source.read())
                tmp.flush()
                tmp.close()
                video_path = tmp.name
        # 3. 适配 Video Helper Suite / VHS 节点的字典输出
        elif isinstance(video, dict):
            for key in ("video", "path", "filename", "url"):
                if key in video and isinstance(video[key], str) and video[key]:
                    video_path = video[key]
                    break
            if not video_path and "video_info" in video:
                video_path = video["video_info"].get("main_video", "")
        # 4. 适配列表/元组输出（VHS 有时返回 (path, metadata) 元组）
        elif isinstance(video, (list, tuple)) and len(video) > 0:
            first = video[0]
            if isinstance(first, str):
                video_path = first
            elif isinstance(first, dict):
                video_path = first.get("filename", first.get("path", ""))
        # 5. 兜底：尝试从任意对象上读取常见属性
        else:
            for attr in ("filename", "path", "video_path", "video"):
                val = getattr(video, attr, None)
                if val and isinstance(val, str):
                    video_path = val
                    break

        # 调试打印原始获取到的路径
        print(f"## [OmniShotCut] Detector 原始解析路径: repr={repr(video_path)}, video type={type(video)}")

        # 如果拿到的只是文件名而不是绝对路径，尝试在 input 文件夹找
        if video_path and not os.path.isabs(video_path):
            input_dir = folder_paths.get_input_directory()
            potential_path = os.path.join(input_dir, video_path)
            if os.path.exists(potential_path):
                video_path = potential_path
            else:
                # 也尝试在 output 文件夹中查找
                output_dir = folder_paths.get_output_directory()
                potential_path2 = os.path.join(output_dir, video_path)
                if os.path.exists(potential_path2):
                    video_path = potential_path2

        # 只有当 video_path 非空且指向真实文件时才转绝对路径
        # 避免空串或目录路径被 abspath 解析为当前工作目录
        if video_path and os.path.exists(video_path) and not os.path.isdir(video_path):
            video_path = os.path.abspath(video_path)
        elif video_path and not os.path.exists(video_path):
            # 路径不为空但文件不存在，保持原值以便后续给出准确错误
            pass

        # 调试打印最终路径
        print(f"## [OmniShotCut] Detector 最终解析到的路径: {video_path}")

        if not video_path or not os.path.exists(video_path) or os.path.isdir(video_path):
            print(f"OmniShotCut Error: 路径无效或是一个文件夹 -> {repr(video_path)}")
            print(f"OmniShotCut Error: 收到的 video 对象类型: {type(video)}, 值: {repr(video)}")
            return (f"Path Error: {video_path}", torch.zeros(1, 64, 64, 3))

        try:
            # 执行推理
            results_json, vis_images = model.run_inference(
                input_video_path=video_path,
                mode=mode,
                num_context_frames=num_context_frames
            )

            # 预览图转换
            output_images = []
            for img in vis_images[:preview_max_pages]:
                img_rgb = img.convert("RGB")
                img_tensor = self.pil2tensor(img_rgb)
                output_images.append(img_tensor)
            
            preview_batch = torch.cat(output_images, dim=0) if output_images else torch.zeros(1, 64, 64, 3)

            return (json.dumps(results_json, ensure_ascii=False, indent=4), preview_batch)

        except Exception as e:
            import traceback
            traceback.print_exc() # 打印完整堆栈，方便排查
            return (f"Detection Failed: {str(e)}", torch.zeros(1, 64, 64, 3))

    def pil2tensor(self, image):
        return torch.from_numpy(np.array(image).astype(np.float32) / 255.0).unsqueeze(0)

NODE_CLASS_MAPPINGS = {"OmniShotCutDetector": OmniShotCutDetector}
NODE_DISPLAY_NAME_MAPPINGS = {"OmniShotCutDetector": "OmniShotCut Detector"}