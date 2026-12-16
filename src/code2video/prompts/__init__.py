# prompts/__init__.py
from code2video.prompts.base_class import base_class
from code2video.prompts.stage1 import get_prompt1_outline
from code2video.prompts.stage2 import get_prompt2_storyboard, get_prompt_download_assets, get_prompt_place_assets
from code2video.prompts.stage3 import get_prompt3_code, get_regenerate_note
from code2video.prompts.stage4 import get_feedback_improve_code, get_feedback_list_prefix, get_prompt4_layout_feedback
from code2video.prompts.stage5_eva import get_prompt_aes
from code2video.prompts.stage5_unlearning import get_unlearning_prompt, get_unlearning_and_video_learning_prompt

__all__ = [
    "base_class",
    "get_prompt1_outline",
    "get_prompt2_storyboard",
    "get_prompt_download_assets",
    "get_prompt_place_assets",
    "get_prompt3_code",
    "get_feedback_list_prefix",
    "get_feedback_improve_code",
    "get_regenerate_note",
    "get_prompt4_layout_feedback",
    "get_prompt_aes",
    "get_unlearning_prompt",
    "get_unlearning_and_video_learning_prompt",
]
