"""Registration entry point for the ComfyUI custom node pack."""
from .comfy_bridge import install_comfy_fitq
from .spec import CODE_SPECS

install_comfy_fitq()


class FITQInfo:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {}}

    RETURN_TYPES = ("STRING",)
    FUNCTION = "info"
    CATEGORY = "FITQ"

    def info(self):
        return ("Supported FITQ codes: " + ", ".join(CODE_SPECS),)


NODE_CLASS_MAPPINGS = {"FITQInfo": FITQInfo}
