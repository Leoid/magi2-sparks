"""The release's own formula, if the flash-attn package happens to be installed here."""
try:
    from inference.infra.attn import _flash as flash_reference
    import flash_attn  # noqa: F401
except ImportError:
    flash_reference = None
