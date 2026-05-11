import json

class OmniShotCutShortCount:
    @classmethod
    def INPUT_TYPES(s):
        return {
            "required": {
                "shots_json": ("STRING", {"forceInput": True}),
            },
        }

    RETURN_TYPES = ("INT",)
    RETURN_NAMES = ("count",)
    FUNCTION = "parse_shots"
    CATEGORY = "utils"

    def parse_shots(self, shots_json):
        try:
            # 处理可能的字符串输入或路径，这里假设输入的是 JSON 字符串
            # 如果输入的是上游节点传递的 list/dict 对象，直接读取
            if isinstance(shots_json, str):
                data = json.loads(shots_json)
            else:
                data = shots_json

            # 兼容您提供的列表嵌套格式
            if isinstance(data, list) and len(data) > 0:
                target_data = data[0]
            else:
                target_data = data

            # 获取 pred_ranges 的长度
            ranges = target_data.get("pred_ranges", [])
            count = len(ranges)
            
            return (count,)
        except Exception as e:
            print(f"Error parsing shots_json: {e}")
            return (0,)

NODE_CLASS_MAPPINGS = {
    "OmniShotCutShortCount": OmniShotCutShortCount
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "OmniShotCutShortCount": "OmniShotCut ShortCount"
}