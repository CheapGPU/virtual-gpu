"""Model expectations and cases shared by the local CUDA guest and host verifier."""

CUDA_MODELS = {
    "gb100": ("B200", (10, 0)),
    "gb102": ("B300", (10, 3)),
    "gh100": ("H100", (9, 0)),
    "h100-pcie": ("H100PCIe", (9, 0)),
    "h200-sxm": ("H200", (9, 0)),
    "gr100": ("GR100", (10, 7)),
    "gb202": ("RTX5090", (12, 0)),
    "rtx-pro-6000-server": ("RTX_PRO_6000_SERVER", (12, 0)),
    "rtx-pro-6000-workstation": ("RTX_PRO_6000_WORKSTATION", (12, 0)),
}

FABRIC_CUDA_MODELS = {
    "hgx-h100": "gh100",
    "hgx-h200": "h200-sxm",
    "hgx-b200": "gb100",
    "hgx-b300": "gb102",
    "gr100-nvlink": "gr100",
}

LAUNCH_CASES = (
    ("2D", (2, 3, 1), (7, 5, 1)),
    ("Z", (2, 1, 3), (3, 1, 4)),
    ("3D", (2, 3, 2), (3, 4, 3)),
)
LOCAL_COPY_LENGTHS = (64 * 1024, 64 * 1024 - 4)
