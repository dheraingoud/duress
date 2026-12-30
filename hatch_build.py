"""Marks the wheel as Windows-only, because it ships a Windows engine."""
from hatchling.builders.hooks.plugin.interface import BuildHookInterface


class WindowsWheel(BuildHookInterface):
    def initialize(self, version, build_data):
        build_data["tag"] = "py3-none-win_amd64"
