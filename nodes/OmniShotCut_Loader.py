import os
import sys
import torch

# ---------- 路径常量（用 __file__ 定位，与运行环境无关）----------
current_dir  = os.path.dirname(os.path.abspath(__file__))   # .../nodes/
plugin_root  = os.path.dirname(current_dir)                  # .../ComfyUI_OmniShotCut/
CKPT_DIR     = os.path.join(plugin_root, "checkpoints")      # .../checkpoints/

# ---------- 确保 checkpoints 目录存在 ----------
os.makedirs(CKPT_DIR, exist_ok=True)

# ---------- sys.path：插件根目录置顶，避免与外部同名 config.py 冲突 ----------
if plugin_root in sys.path:
    sys.path.remove(plugin_root)
sys.path.insert(0, plugin_root)

# ---------- 清理可能被错误缓存的同名系统包（config、datasets 等）----------
for _mod_name in list(sys.modules.keys()):
    if (
        _mod_name == "config"   or _mod_name.startswith("config.")   or
        _mod_name == "datasets" or _mod_name.startswith("datasets.")
    ):
        del sys.modules[_mod_name]


def _scan_checkpoints():
    """扫描 checkpoints 目录，返回 .pth 文件名列表；目录为空时返回提示项。"""
    if not os.path.isdir(CKPT_DIR):
        return ["[checkpoints 目录不存在]"]
    names = sorted(
        f for f in os.listdir(CKPT_DIR)
        if f.endswith(".pth") and os.path.isfile(os.path.join(CKPT_DIR, f))
    )
    return names if names else ["[未找到 .pth 文件，请将模型放入 checkpoints 目录]"]


class OmniShotCutLoader:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "model_name": (_scan_checkpoints(),),
            }
        }

    RETURN_TYPES  = ("OMNI_MODEL",)
    RETURN_NAMES  = ("model",)
    FUNCTION      = "load_model"
    CATEGORY      = "comfyui_OmniShotCut"

    def load_model(self, model_name):
        # 延迟导入，避免启动时触发重型依赖
        from test_code.inference import OmniShotCutDetector
        import comfy.model_management as mm

        # 用插件内置 checkpoints 目录构建绝对路径
        ckpt_path = os.path.join(CKPT_DIR, model_name)
        if not os.path.isfile(ckpt_path):
            raise FileNotFoundError(
                f"[OmniShotCut] 未找到模型文件: {ckpt_path}\n"
                f"请将 .pth 文件放入: {CKPT_DIR}"
            )

        # 统一为正斜杠（兼容 Linux / Windows / Docker）
        ckpt_path = ckpt_path.replace("\\", "/")

        # 通过 ComfyUI 模型管理器获取推荐设备（会自动处理显存限制、CPU offload 等）
        device = str(mm.get_torch_device())

        print(f"## [OmniShotCut] 正在加载: {ckpt_path}  device={device}")
        model_instance = OmniShotCutDetector(checkpoint_path=ckpt_path, device=device)

        return (model_instance,)


NODE_CLASS_MAPPINGS       = {"OmniShotCutLoader": OmniShotCutLoader}
NODE_DISPLAY_NAME_MAPPINGS = {"OmniShotCutLoader": "OmniShotCut Loader"}