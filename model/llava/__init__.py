# InternVL3 pipeline compatibility patch.
# We only keep access to LLaVA conversation templates.
# Do NOT import/register old LlavaLlamaForCausalLM here, because
# newer Transformers already has a built-in "llava" config name.

try:
    from . import conversation
except Exception:
    conversation = None

__all__ = ["conversation"]
