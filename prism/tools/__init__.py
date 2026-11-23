"""Expert tools for the PRISM restoration loop.

Default pool (9 tools):
  DN — bm3d, nlm, swinir_dn
  DC — wiener, rl, usrnet
  SR — bicubic, tv_upsample, edsr
"""
from prism.tools.registry import build_default_tool_registry

__all__ = ["build_default_tool_registry"]
