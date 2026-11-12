"""Test package. The whole suite runs with FEA_NO_GUI=1 so that a native file
picker (osascript / tkinter) can never open during a test: a test that reaches
one without a mock fails loudly (cli.step_picker_refusal) instead of popping a
dialog on someone's screen."""

import os

os.environ["FEA_NO_GUI"] = "1"
