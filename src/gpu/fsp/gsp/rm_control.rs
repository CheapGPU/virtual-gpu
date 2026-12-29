/* SPDX-License-Identifier: MIT */

use sha2::{Digest, Sha384};

mod mig;

use crate::dma::DmaMappings;
use crate::fabric::{GpuEndpoint, InbandSendError, MulticastSend, NVLINK_UNCONTAINED_ERROR_MASK};
use crate::gpu::bar2::{Bar2, VirtualDirectory};
use crate::gpu::Model;
use crate::pci::{
    nvidia_bar_sizes, PciIdentity, ACCESS_COUNTER_ENTRIES, NVIDIA_BAR0_SIZE, PCI_REVISION_ID,
};

use super::copy_channel;
use super::global_va::{self, GlobalDirectory};
use super::nvlink;
use super::rm_alloc::{
    ComputePreemption, RootClient, FAULT_BUFFER_PARAMS_SIZE, GRAPHICS_RUNLIST_ID,
    PROMOTE_CONTEXT_PARAMS_SIZE, SUBCONTEXT_COUNT,
};
use super::{
    double_word, put_word, word, MemoryUpdate, Rpc, INTERNAL_CLIENT, INTERNAL_DEVICE,
    INTERNAL_SUBDEVICE, NV_ERR_INVALID_ADDRESS, NV_ERR_INVALID_ARGUMENT, NV_ERR_INVALID_CLIENT,
    NV_ERR_INVALID_DATA, NV_ERR_INVALID_OBJECT_HANDLE, NV_ERR_INVALID_STATE, NV_ERR_NOT_SUPPORTED,
    NV_OK, PAGE, RPC_SEQUENCE,
};

const CE_GET_PHYSICAL_CAPS: u32 = 0x2080_2a07;
const CE_GET_ALL_PHYSICAL_CAPS: u32 = 0x2080_2a0b;
const CE_CAPS_TABLE_SIZE: usize = 64 * 2;
const CE_ALL_CAPS_SIZE: usize = CE_CAPS_TABLE_SIZE + 8;
// ctrl2080ce.h defines bit 0 as a copy engine sharing the GR runlist.
const CE_CAP_GRCE: u8 = 1;
const CE_CAP_SYSMEM_READ: u8 = 1 << 2;
const CE_CAP_SYSMEM_WRITE: u8 = 1 << 3;
const CE_CAP_NVLINK_P2P: u8 = 1 << 4;
const CE_CAP_SYSMEM: u8 = 1 << 5;
const CE_CAP_P2P: u8 = 1 << 6;
// R580 clock and performance queries in the 0x90 and 0xa0 categories
// identified by ctrl2080base.h.
const CLK_DOMAIN_SELECT: u32 = 0x2080_9001;
const CLK_DOMAIN_MASK: u32 = 0x2080_9009;
const CLK_LEGACY_REQUEST: u32 = 0x2080_9038;
const CLK_DOMAIN_DATA: u32 = 0x2080_9064;
const CLOCK_DOMAINS: u32 = 1 | 4;
const CLOCK_DOMAIN_CAPACITY: usize = 32;
const CLOCK_DOMAIN_ENTRY_SIZE: usize = 16;
const CLK_DOMAIN_DATA_HEADER_SIZE: usize = 8;
const CLK_DOMAIN_DATA_SIZE: usize =
    CLK_DOMAIN_DATA_HEADER_SIZE + CLOCK_DOMAIN_CAPACITY * CLOCK_DOMAIN_ENTRY_SIZE;
const PERF_CLOCK_INFO: u32 = 0x2080_a026;
const PERF_CLOCK_INFO_HEADER_SIZE: usize = 20;
const PERF_CLOCK_INFO_SIZE: usize =
    PERF_CLOCK_INFO_HEADER_SIZE + CLOCK_DOMAIN_CAPACITY * CLOCK_DOMAIN_ENTRY_SIZE;
const PERF_CLOCK_STATIC_LIMITS: u32 = 0x400;
const PERF_CLOCK_CAPABILITIES: u32 = 0x2080_a084;
const GRAPHICS_COPY_ENGINE_INSTANCE: u32 = 0;
pub(super) const GRAPHICS_COPY_ENGINE_MASK: u32 = 1 << GRAPHICS_COPY_ENGINE_INSTANCE;
const GRAPHICS_COPY_PCE_MASK: u32 = 1 << 1;
const GRAPHICS_RUNLIST_PRI_BASE: u32 = 0x0032_0000;
pub(super) const GRAPHICS_CHRAM_PRI_BASE: u32 = 0x0033_0000;
const GRAPHICS_PBDMA_FAULT_ID: u32 = COPY_PBDMA_FAULT_ID + 1;

const FB_GET_INFO_V2: u32 = 0x2080_1303;
const FB_INFO_ENTRIES: usize = 128;
const FB_INFO_V2_SIZE: usize = 4 + FB_INFO_ENTRIES * 8;
const FB_INFO_BUS_WIDTH: u32 = 0x0b;
const FB_INFO_RAM_TYPE: u32 = 0x0d;
const FB_INFO_FBP_COUNT: u32 = 0x19;
const FB_INFO_FBP_MASK: u32 = 0x1a;
const FB_INFO_LTC_COUNT: u32 = 0x22;
const FB_INFO_LTS_COUNT: u32 = 0x23;
const FB_INFO_L2_CACHE_SIZE: u32 = 0x1b;

const GROUP_PROMOTE_FAULT_METHOD_BUFFERS: u32 = 0xa06c_010a;
const PERF_BOOST_SET: u32 = 0x2080_0a9a;
const DEVICE_SET_PERF_CUDA_LIMIT: u32 = 0x0080_2009;
const DEVICE_DISABLE_PERF_CUDA_LIMIT: u32 = 0x0080_2004;
const PERF_BOOST_MAX_DURATION: u32 = 3600;
const PERF_BOOST_ALLOWED_FLAGS: u32 = 0x73;
const GPU_GET_BRAND_CAPS: u32 = 0x0080_0294;
const GPU_LEGACY_PEER_CAPS: u32 = 0x2080_8162;
const GPU_LEGACY_FEATURE_QUERY: u32 = 0x2080_8159;
const GPU_LEGACY_FEATURE_QUERY_SIZE: usize = 332;
const GSP_GET_FEATURES: u32 = 0x2080_3601;
const GSP_FEATURES_SIZE: usize = 72;
// ctrl2080gsp.h defines bit 0 as the GSP's UVM capability.
const GSP_FEATURE_UVM: u32 = 1;
// NV2080_CTRL_NVLINK_INBAND_SEND_DATA_PARAMS contains a 5120-byte buffer and its used length.
const NVLINK_INBAND_SEND_DATA: u32 = 0x2080_3040;
const NVLINK_INBAND_BUFFER_SIZE: usize = 5120;
const NVLINK_INBAND_SEND_SIZE: usize = NVLINK_INBAND_BUFFER_SIZE + size_of::<u32>();
const GPU_GET_INFO_V2: u32 = 0x2080_0102;
const BIOS_GET_INFO_V2: u32 = 0x2080_0810;
const BIOS_INFO_V2_SIZE: usize = 4 + 15 * 8;
const MASTER_GET_VIRTUAL_FUNCTION_ERROR_CONT_INTR_MASK: u32 = 0x90e6_0102;
const MASTER_ERROR_CONT_MASK_SIZE: usize = 8;
const GPU_QUERY_ECC_STATUS: u32 = 0x2080_012f;
const GPU_ECC_STATUS_SIZE: usize = 1464;
const GPU_INFO_ENTRIES: usize = 0x46;
const GPU_INFO_V2_SIZE: usize = 4 + GPU_INFO_ENTRIES * 8;
const R620_GPU_INFO_V2_SIZE: usize = 4 + 0x49 * 8;
// CPU-RM sets bit 31 when a value needs to come from GSP-RM.
const GPU_INFO_FORWARD_TO_PHYSICAL: u32 = 1 << 31;
const GET_CHIP_INFO: u32 = 0x2080_0a36;
// R620 reassigns the former chip-info control to NV2080_CTRL_CMD_INTERNAL_GPU_SYNC_FABRIC_PROBE_INFO.
const SYNC_FABRIC_PROBE_INFO: u32 = 0x2080_0a36;
const BINAPI_GET_LICENSABLE_FEATURES: u32 = 0x2081_0108;
const BINAPI_GET_DISPLAY_ACTIVE: u32 = 0x2081_0110;
const BINAPI_LICENSABLE_FEATURES_SIZE: usize = 992;
const BINAPI_FEATURE_COUNT: usize = 0x84;
const BINAPI_HAS_FEATURE_INFO: usize = 0x3d8;
const GET_OEM_BOARD_INFO: u32 = 0x2080_013f;
const GET_USER_REGISTER_ACCESS_MAP: u32 = 0x2080_0a41;
const GET_CONSTRUCTED_FALCON_INFO: u32 = 0x2080_01b0;
const SYNC_EXTERNAL_FABRIC_MANAGEMENT: u32 = 0x013c;
const START_FABRIC_PROBE: u32 = 0x2080_01f5;
const STOP_FABRIC_PROBE: u32 = 0x2080_01f6;
const GET_FABRIC_PROBE_INFO: u32 = 0x2080_01f4;
const FLA_BIND_INSTANCE_BLOCK: u32 = 0x2080_3502;
const NVLINK_FABRIC_ADDRESS: u32 = 0x2080_0aae;
const NVLINK_ENABLE_COMPUTE_PEER: u32 = 0x2080_0aad;
const GET_DEVICE_INFO_TABLE: u32 = 0x2080_0a40;
const FIFO_GET_DEVICE_INFO_TABLE: u32 = 0x2080_1112;
const FIFO_GET_NUM_CHANNELS: u32 = 0x2080_0a61;
const INTR_GET_KERNEL_TABLE: u32 = 0x2080_0a5c;
const UVM_GET_ACCESS_COUNTER_BUFFER_ENABLED: u32 = 0x2080_0a0f;
const UVM_REGISTER_ACCESS_COUNTER_BUFFER: u32 = 0x2080_0a1d;
const UVM_UNREGISTER_ACCESS_COUNTER_BUFFER: u32 = 0x2080_0a1e;
const VIDMEM_ACCESS_BIT_DUMP: u32 = 0xc763_0103;
const VIDMEM_ACCESS_BIT_DUMP_SIZE: usize = 536;
const UVM_REGISTER_ACCESS_COUNTER_BUFFER_SIZE: usize = 8 + 64 * size_of::<u64>();
// dev_access_counter.h defines a 32-byte notification entry.
const ACCESS_COUNTER_BYTES: usize = ACCESS_COUNTER_ENTRIES as usize * 32;
const ACCESS_COUNTER_PAGES: usize = ACCESS_COUNTER_BYTES / PAGE;
const MEMSYS_GET_STATIC_CONFIG: u32 = 0x2080_0a1c;
const GET_PCIE_P2P_CAPS: u32 = 0x2080_0ab8;
const BUS_GET_PCI_BAR_INFO: u32 = 0x2080_1803;
const BUS_GET_INFO_V2: u32 = 0x2080_1823;
const BUS_GET_PCIE_SUPPORTED_GPU_ATOMICS: u32 = 0x2080_182a;
const BUS_GET_C2C_INFO: u32 = 0x2080_182b;
const BUS_PCIE_GPU_ATOMICS_SIZE: usize = 8 + 13 * 8;
const BUS_C2C_INFO_SIZE: usize = 28;
const BUS_INFO_ENTRIES: usize = 52;
const BUS_INFO_V2_SIZE: usize = 4 + BUS_INFO_ENTRIES * 8;
const BUS_INFO_PCIE_GEN: u32 = 0x2d;
const DISPLAY_GET_IP_VERSION: u32 = 0x2080_0a4b;
// The partition and compute instance control ABI is defined in ctrl2080internal.h and ctrlc637.h.
const MIG_SET_PARTITIONING_MODE: u32 = 0x2080_0aa3;
const MIG_CHECK_CTS_ID: u32 = 0x2080_0a46;
const MIG_SET_PARTITIONABLE_MEMORY: u32 = 0x2080_0a51;
const MIG_GET_PARTITIONABLE_ENGINES: u32 = 0x2080_0a65;
const MIG_GET_MEMORY_RANGES: u32 = 0x2080_0a66;
const MIG_GET_MEMORY_CONFIG: u32 = 0x2080_0a67;
const MIG_GET_MEMORY_PARTITION_TABLE: u32 = 0x2080_0a6b;
const MIG_GET_COMPUTE_PROFILES: u32 = 0x2080_0aba;
const MIG_GET_GPU_PROFILES: u32 = 0x2080_0a63;
const MIG_CREATE_COMPUTE_INSTANCE: u32 = 0xc637_0101;
const MIG_DELETE_COMPUTE_INSTANCE: u32 = 0xc637_0102;
const MIG_GET_COMPUTE_INSTANCE: u32 = 0xc637_0103;
const MIG_GET_COMPUTE_IDS: u32 = 0xc637_0104;
const MIG_EXPORT_COMPUTE_INSTANCE: u32 = 0xc637_0105;
// CPU-RM restores persisted instances through these controls after GSP restarts.
// The wire layouts follow ctrlc637.h and ctrl2080internal.h in NVIDIA 580.196.07.
const MIG_IMPORT_COMPUTE_INSTANCE: u32 = 0xc637_0106;
const MIG_COMPUTE_CAPACITY: u32 = 0xc637_01a9;
const MIG_GET_CAPACITY: u32 = 0x2080_0181;
const MIG_SET_GPU_INSTANCE: u32 = 0x2080_0aa5;
const MIG_GET_GPU_INSTANCES: u32 = 0x2080_0aa6;
const MIG_EXPORT_GPU_INSTANCE: u32 = 0x2080_0aa8;
const MIG_IMPORT_GPU_INSTANCE: u32 = 0x2080_0aaa;
const MIG_INSTANCE_SPAN_END: u64 = 7;
const NV_ERR_STATE_IN_USE: u32 = 0x63;
const MIG_ENGINES: u32 = (1 << 1) | (1 << 13);
const GPU_GET_SMC_MODE: u32 = 0x2080_0a4c;
const GPU_SMC_MODE_UNSUPPORTED: u32 = 0;
pub(super) const MIG_VMMU_SEGMENT_SIZE: u64 = 32 * 1024 * 1024;
const CONF_COMPUTE_GET_STATIC_INFO: u32 = 0x2080_0af3;
const BIF_GET_STATIC_INFO: u32 = 0x2080_0aac;
const CE_GET_FAULT_METHOD_BUFFER_SIZE: u32 = 0x2080_2a08;
const CE_GET_LCE_SHIM_INFO: u32 = 0x2080_2a0c;
const CE_GET_PCE_MASK: u32 = 0x2080_2a02;
const CE_UPDATE_CLASS_DB: u32 = 0x2080_2a06;
const CE_UPDATE_PCE_LCE_MAPPINGS: u32 = 0x2080_2a0d;
const CE_GET_HUB_PCE_MASK: u32 = 0x2080_2a0e;
const CE_GET_PCE_CONFIG: u32 = 0x2080_2a0f;
const MIG_CE_GET_PCE_CONFIG: u32 = 0x2080_2a13;
const MIG_CE_UPDATE_PCE_MAPPINGS: u32 = 0x2080_2a14;
const CE_IS_DECOMP_LCE_ENABLED: u32 = 0x2080_2a12;
const INIT_USER_SHARED_DATA: u32 = 0x2080_0afe;
const USER_SHARED_DATA_SET_DATA_POLL: u32 = 0x2080_0aff;
const MC_SERVICE_INTERRUPTS: u32 = 0x2080_1702;
const EVENT_SET_NOTIFICATION: u32 = 0x2080_0301;
const GMMU_GET_STATIC_INFO: u32 = 0x2080_0a59;
const GMMU_REGISTER_FAULT_BUFFER: u32 = 0x2080_0a9b;
const GMMU_UNREGISTER_FAULT_BUFFER: u32 = 0x2080_0a9c;
const GMMU_REGISTER_SHADOW_FAULT_BUFFER: u32 = 0x2080_0a9d;
const GMMU_UNREGISTER_SHADOW_FAULT_BUFFER: u32 = 0x2080_0a9e;
const MEMSYS_L2_INVALIDATE_EVICT: u32 = 0x2080_0a6c;
const BUS_FLUSH_WITH_SYSMEMBAR: u32 = 0x2080_0a70;
const PERF_GPU_BOOST_SYNC_GET_INFO: u32 = 0x2080_0a80;
const GR_GET_FECS_TRACE_HW_ENABLE: u32 = 0x2080_0a38;
const CHANNEL_SCHEDULE: u32 = 0xa06f_0103;
const CHANNEL_STOP: u32 = 0xa06f_0112;
const GROUP_SCHEDULE: u32 = 0xa06c_0101;
const GROUP_SET_TIMESLICE: u32 = 0xa06c_0103;
const GROUP_GET_TIMESLICE: u32 = 0xa06c_0104;
const GROUP_PREEMPT: u32 = 0xa06c_0105;
const DEBUG_SET_EXCEPTION_MASK: u32 = 0x83de_0309;
const DEBUG_READ_ALL_SM_ERROR_STATES: u32 = 0x83de_030c;
const DEBUG_CLEAR_ALL_SM_ERROR_STATES: u32 = 0x83de_0310;
// NV83DE_CTRL_DEBUG_READ_ALL_SM_ERROR_STATES_PARAMS has an 8-byte request
// prefix, 100 48-byte SM records, and a 16-byte fault and index tail.
const DEBUG_READ_ALL_SM_ERROR_STATES_SIZE: usize = 8 + 100 * 48 + 16;
const GROUP_PREEMPT_PARAMS_SIZE: usize = 8;
const GROUP_PREEMPT_MAX_TIMEOUT_US: u32 = 1_000_000;
const CHANNEL_WORK_SUBMIT_TOKEN: u32 = 0xc36f_0301;
const GRMGR_GET_SKYLINE_INFO: u32 = 0x2080_0aa2;
const GRMGR_SKYLINE_INFO_SIZE: usize = 9 * (64 + 4 * 4) + 4;
const GRMGR_GET_GR_FS_INFO: u32 = 0x2080_3801;
const GR_FS_QUERY_COUNT: usize = 96;
const GR_FS_QUERY_SIZE: usize = 20;
const GR_FS_INFO_SIZE: usize = 8 + GR_FS_QUERY_COUNT * GR_FS_QUERY_SIZE;
const GR_FS_QUERY_GPC_COUNT: u32 = 1;
const GR_FS_QUERY_CHIPLET_GPC_MAP: u32 = 2;
const GR_FS_QUERY_TPC_MASK: u32 = 3;
const GR_SET_CTXSW_PREEMPTION_MODE: u32 = 0x2080_1210;
const GR_PREEMPTION_MODE_PARAMS_SIZE: usize = 32;
const GR_GET_SM_ISSUE_RATE_MODIFIER: u32 = 0x2080_0a34;
const GR_GET_FLOORSWEEPING_MASKS: u32 = 0x2080_0a26;
const GR_STATIC_MAX_GPCS: usize = 16;
const R620_GR_STATIC_MAX_GPCS: usize = 64;
const R620_GR_STATIC_INFO_ENTRIES: usize = 63;
const GR_TPC_MASKS: usize = 4;
const GR_TPC_COUNTS: usize = GR_TPC_MASKS + GR_STATIC_MAX_GPCS * 4;
const GR_GET_GLOBAL_SM_ORDER: u32 = 0x2080_0a22;
const GR_GET_CONTEXT_BUFFERS_INFO: u32 = 0x2080_0a32;
const GPU_PROMOTE_CONTEXT: u32 = 0x2080_012b;
const GPU_EVICT_CONTEXT: u32 = 0x2080_012c;
const EVICT_CONTEXT_PARAMS_SIZE: usize = 20;
const GR_CONTEXT_BUFFER_RECORD_SIZE: usize = 8;
const GR_CONTEXT_MAIN: usize = 0;
const GR_CONTEXT_PM: usize = 9;
const GR_CONTEXT_PATCH: usize = 0x10;
const GR_STATIC_SM_RECORD_SIZE: usize = 18;
const GR_STATIC_LOCAL_TPC_ID: usize = 2;
const GR_STATIC_LOCAL_SM_ID: usize = 4;
const GR_STATIC_GLOBAL_TPC_ID: usize = 6;
const GR_STATIC_SM_COUNT_OFFSET: usize = 240 * GR_STATIC_SM_RECORD_SIZE;
const SMS_PER_TPC: u16 = 2;
// Eight SMs admit the released cooperative grid's eight clusters and its
// separate six-block cluster launch while keeping the virtual GPC compact.
const GB202_TPCS_PER_GPC: u16 = 4;

fn tpcs_per_gpc(model: Model) -> u16 {
    if matches!(model, Model::Gb202(_)) {
        GB202_TPCS_PER_GPC
    } else {
        1
    }
}
const GR_INFO_SM_VERSION: usize = 0x0c;
const GR_INFO_MAX_WARPS_PER_SM: usize = 0x0d;
const GR_INFO_MAX_THREADS_PER_WARP: usize = 0x0e;
const GR_INFO_NUM_GPCS: usize = 0x14;
const GR_INFO_NUM_TPC_PER_GPC: usize = 0x17;
const GR_INFO_NUM_SM_PER_TPC: usize = 0x20;
const GR_GET_INFO: u32 = 0x2080_0a2a;
const GR_INFO_MAX_SUBCONTEXT_COUNT: usize = 0x2c;
const GR_INFO_MAX_MIG_ENGINES: usize = 0x35;
const GR_INFO_MAX_PARTITIONABLE_GPCS: usize = 0x36;
const GR_INFO_MIN_SUBCONTEXTS_PER_MIG_ENGINE: usize = 0x37;
const MIG_VEID_COUNT: u32 = SUBCONTEXT_COUNT as u32;
const CCU_GET_SAMPLE_INFO: u32 = 0x2080_0ab2;
const CCU_MAP: u32 = 0x2080_0ab3;
const CCU_UNMAP: u32 = 0x2080_0ab4;
const GPU_GET_VMMU_SEGMENT_SIZE: u32 = 0x2080_017e;
const LOG_OOB_XID: u32 = 0x2080_0a56;
const OOB_XID_SIZE: usize = 92;
const OOB_XID_LENGTH: usize = 88;
const OOB_XID_MESSAGE_SIZE: usize = 81;
const GMMU_COPY_RESERVED_GLOBAL_VA: u32 = 0x2080_0a9f;
const VASPACE_COPY_RESERVED_PDES: u32 = 0x90f1_0106;

// NVIDIA 580.196.07's rpc_gsp_rm_control_v03_00 and flat
// NV2080_CTRL_INTERNAL_GPU_GET_CHIP_INFO_PARAMS layout.
pub(super) const HEADER_SIZE: usize = 40;
const COMMAND: usize = 8;
const CONTROL_STATUS: usize = 12;
const PARAMS_SIZE: usize = 16;
const RPC_FLAGS: usize = 20;
const RPC_FLAGS_SERIALIZED: u32 = 1 << 1;
const CHIP_INFO_SIZE: usize = 88;
const PCI_DEVICE: usize = 12;
const PCI_SUBSYSTEM: usize = 16;
const PCI_REVISION: usize = 20;
const REGISTER_BASES: usize = 24;
const USERMODE_REGISTER_BASE_INDEX: usize = 4;
// Published GB100 dev_vm.h places the host virtual-function window at
// 0xb80000 and its user-mode register block at offset 0x30000.
const USERMODE_REGISTER_BASE: u32 = 0x00bb_0000;
// The flat access map parameters contain two 4096-byte arrays and three u32s.
const REGISTER_MAP_PARAMS_SIZE: usize = 8204;
// ctrl2080gpu.h defines a 32-bit count followed by 64 five-word records.
const FALCON_INFO_SIZE: usize = 1284;
// ctrl2080internal.h defines a 32-bit count followed by 512 48-byte records.
const DEVICE_INFO_TABLE_SIZE: usize = 24580;
// Use GB202's first asynchronous logical copy engine. The architectural
// engines 0 through 3 can be paired with graphics engines.
const LOGICAL_COPY_ENGINE_TYPE: u32 = 0x13;
const COPY_ENGINE_INSTANCE: u32 = 4;
const COPY_ENGINE_DESCRIPTOR: u32 = 0x793c_eb00 | COPY_ENGINE_INSTANCE;
const COPY_ENGINE_TYPE: u32 = copy_channel::ENGINE_TYPE;
const COPY_ENGINE_INDEX: u32 = 15 + COPY_ENGINE_INSTANCE;
const COPY_PBDMA_FAULT_ID: u32 = 85; // NV_PFAULT_MMU_ENG_ID_HOST0
const COPY_RUNLIST_ID: u32 = copy_channel::RUNLIST_ID;
// The runlist and channel RAM windows are selected by the virtual PTOP.
const COPY_RUNLIST_PRI_BASE: u32 = 0x0030_0000;
pub(super) const COPY_CHRAM_PRI_BASE: u32 = 0x0031_0000;
const SCRUB_LCE_TYPE: u32 = 3;
const NVLINK_PEER_LCE_TYPE: u32 = 4;
const SCRUB_PCE_MASK: u32 = 1;
const SCRUB_LCE_MASK: u32 = 1 << COPY_ENGINE_INSTANCE;
const BLACKWELL_COPY_ENGINE_MASK: u32 = (1 << 8) - 1;
// R620 adds 32 entries to the PCE map before these fields.
const R620_CE_MAPPING_EXTRA: usize = 32 * size_of::<u32>();
const CE_MAPPING_EXPOSE_MASK: usize = 144;
const CE_MAPPING_FLAGS: usize = 148;
const CE_MAPPING_SHIM: usize = 152;
const CE_HUB_SHIM: usize = 132;
// The FIFO ABI returns a 12-byte page header and space for 32 100-byte rows.
const FIFO_DEVICE_INFO_SIZE: usize = 3212;
const FIFO_DEVICE_ENTRY_SIZE: usize = 100;
// ctrl2080internal.h defines a u32 runlist ID and a u32 channel count.
const FIFO_NUM_CHANNELS_PARAMS_SIZE: usize = 8;
// The interrupt ABI contains a count, 128 16-byte rows and seven aligned u64 masks.
const KERNEL_INTERRUPT_TABLE_SIZE: usize = 2112;
const INTERRUPT_ENTRY_SIZE: usize = 16;
const INTERRUPT_SUBTREE_MAP_OFFSET: usize = 2056;
// NVIDIA 580.196.07's MC_ENGINE_IDX_GSP and NV_INTR_VECTOR_INVALID.
const GSP_ENGINE_INDEX: u16 = 50;
const REPLAYABLE_FAULT_ENGINE_INDEX: u16 = 59;
const ACCESS_COUNTER_ENGINE_INDEX: u16 = 60;
const INVALID_INTERRUPT_VECTOR: u32 = u32::MAX;
// The GH100 interrupt HAL used by GB202 assigns UVM ownership to subtree 1.
// Each subtree covers 64 vectors. The virtual sources share its first leaf.
const UVM_OWNED_SUBTREE: u32 = 1;
const REPLAYABLE_FAULT_VECTOR: u32 = 64 * UVM_OWNED_SUBTREE;
const ACCESS_COUNTER_VECTOR: u32 = REPLAYABLE_FAULT_VECTOR + 1;
// NV2080_CTRL_INTERNAL_MEMSYS_GET_STATIC_CONFIG_PARAMS in ctrl2080internal.h.
const MEMSYS_STATIC_CONFIG_SIZE: usize = 40;
const MEMSYS_DISABLE_COMPBIT_BACKING: usize = 3;
const MEMSYS_DISABLE_POST_L2_COMPRESSION: usize = 4;
// ctrl2080bus.h defines an aligned header and space for eight 24-byte rows.
const PCI_BAR_INFO_SIZE: usize = 200;
const PCI_BAR_INFO_HEADER_SIZE: usize = 8;
const PCI_BAR_INFO_ROW_SIZE: usize = 24;
// ctrl2080internal.h defines one u32 display IP version.
const DISPLAY_IP_VERSION_SIZE: usize = 4;
// ctrl2080internal.h defines two NvBool flags for trusted BAR1 and PCIe access.
const CONF_COMPUTE_STATIC_INFO_SIZE: usize = 2;
// ctrl2080internal.h defines four NvBool bus-interface flags.
const BIF_STATIC_INFO_SIZE: usize = 4;
// ctrl2080ce.h defines one u32 size in bytes.
const CE_FAULT_METHOD_BUFFER_PARAMS_SIZE: usize = 4;
// CPU-RM requires a positive guest allocation per runqueue. The fixture
// reserves one base page per buffer to keep that allocation bounded.
const CE_FAULT_METHOD_BUFFER_BYTES: u32 = 4096;
// ctrl2080internal.h and cl00de.h in NVIDIA 580.196.07.
const USER_SHARED_DATA_PARAMS_SIZE: usize = 16;
const USER_SHARED_DATA_PHYS_ADDR: usize = 8;
const USER_SHARED_DATA_SIZE: usize = 2608;
const USER_SHARED_DATA_ALIGNMENT: u64 = 8;
// The polling parameters are an aligned u64 mask and a u32 interval.
const USER_SHARED_DATA_POLL_PARAMS_SIZE: usize = 16;
const USER_SHARED_DATA_POLL_FIELDS_SIZE: usize = 12;
// ctrl2080event.h places u32 event and action before the optional state info.
const EVENT_NOTIFICATION_PARAMS_SIZE: usize = 20;
const NOTIFICATION_STATE_END: usize = 9;
const NOTIFICATION_INFO32: usize = 12;
const NOTIFICATION_INFO_END: usize = 18;
// ctrl2080internal.h defines two pairs of fault buffer and shadow metadata sizes.
const GMMU_STATIC_INFO_SIZE: usize = 16;
const NON_REPLAYABLE_FAULT_BUFFER_SIZE: usize = 8;
// ctrl2080internal.h aligns the array of 256 replayable fault pages to eight bytes.
const GMMU_FAULT_PAGE_OFFSET: usize = 16;
const GMMU_REGISTER_FAULT_BUFFER_SIZE: usize = GMMU_FAULT_PAGE_OFFSET + 256 * size_of::<u64>();
const GMMU_SHADOW_FAULT_BUFFER_TYPE: usize = GMMU_FAULT_PAGE_OFFSET + 3000 * size_of::<u64>();
const GMMU_SHADOW_FAULT_BUFFER_SHARED_MEMORY: usize = GMMU_SHADOW_FAULT_BUFFER_TYPE + 8;
const GMMU_REGISTER_SHADOW_FAULT_BUFFER_SIZE: usize = GMMU_SHADOW_FAULT_BUFFER_SHARED_MEMORY + 8;
// ctrl2080internal.h defines one flag word with six valid action bits.
const L2_INVALIDATE_EVICT_PARAMS_SIZE: usize = 4;
const L2_INVALIDATE_EVICT_FLAGS: u32 = 0x3f;
// ctrl2080internal.h aligns the u64 hysteresis interval and two NvBool flags to 8.
const GPU_BOOST_SYNC_INFO_SIZE: usize = 16;
// An aligned GR route (u32 flags and u64 route) followed by one NvBool.
const FECS_TRACE_HW_ENABLE_SIZE: usize = 24;
const CCU_SAMPLE_INFO_SIZE: usize = 4;
const CCU_MAP_ENTRY_SIZE: usize = 16;
const CCU_MAP_SIZE: usize = 9 * CCU_MAP_ENTRY_SIZE;
const CCU_UNMAP_SIZE: usize = 2;
// Match the NVIDIA driver's 16 KiB device-counter block, plus its fixed
// timestamps, power mode and swizzle fields. Sampling remains idle.
const CCU_COUNTER_BLOCK_SIZE: u32 = 16 * 1024;
const CCU_DEVICE_SHARED_SIZE: u32 = CCU_COUNTER_BLOCK_SIZE + 2 * 8 + 4 + 1;
const CCU_SAMPLE_SIZE: u32 = CCU_COUNTER_BLOCK_SIZE / 2 + 8;
const VMMU_SEGMENT_SIZE_PARAMS_SIZE: usize = 8;
const FIFO_DEVICES_PER_PAGE: u32 = 32;
const FIFO_MAX_DEVICES: u32 = 256;
// NVIDIA 580.196.07's ENG_GR(0), RM_ENGINE_TYPE_GR0 and MC_ENGINE_IDX_GR0.
const GRAPHICS_ENGINE_DESCRIPTOR: u32 = 0xd334_df00;
const GRAPHICS_ENGINE_TYPE: u32 = 1;
const GRAPHICS_ENGINE_INDEX: u32 = 84;

// ENG_SW and RM_ENGINE_TYPE_SW in NVIDIA 580.196.07.
const SOFTWARE_ENGINE_DESCRIPTOR: u32 = 0x95a6_f500;
const SOFTWARE_ENGINE_TYPE: u32 = 0x2d;
const BITMAP_SIZE: u32 = (NVIDIA_BAR0_SIZE / 32) as u32;
// One bit per 32-bit register, all cleared. Regenerate with
// `head -c 524288 /dev/zero | gzip -n > gb202-register-access-map.gz`.
const COMPRESSED_REGISTER_MAP: &[u8] = include_bytes!("gb202-register-access-map.gz");

#[derive(Clone, Default)]
struct MigState {
    enabled: bool,
    memory: (u64, u64),
    gpu_uuid: [u8; 16],
    generation: u64,
    gpu_instance: Option<[u8; 16]>,
    compute_instance: Option<[u8; 16]>,
}

#[derive(Clone)]
pub(super) struct State {
    model: Model,
    r620: bool,
    mig: MigState,
    pub(super) fabric_endpoint: Option<GpuEndpoint>,
    pub(super) probe_to_start: Option<u8>,
    pub(super) probe_count: u64,
    pub(super) probe_stopped: bool,
    pub(super) multicast_to_send: Option<MulticastSend>,
    ccu_buffer: Option<u64>,
    compute_peer_enabled: bool,
    externally_managed_fabric: bool,
    nvlink: nvlink::LinkState,
    fla_binding: Option<(u64, u32)>,
    fabric_address: Option<u64>,
    global_directory: Option<GlobalDirectory>,
    replayable_fault_page: Option<u64>,
    shadow_fault_buffers: [Option<(u64, u64)>; 2],
    access_counter_buffers: [Option<[u64; ACCESS_COUNTER_PAGES]>; 2],
}

impl State {
    pub(super) fn supports_mig(&self) -> bool {
        self.fabric_endpoint.is_none()
            && match self.model {
                Model::Gh100(_)
                | Model::Gb100
                | Model::Gb110
                | Model::RTX_PRO_6000_SERVER
                | Model::RTX_PRO_6000_WORKSTATION => true,
                Model::Gr100 => self.r620,
                _ => false,
            }
    }

    pub(super) fn wire_layout(&self) -> (Model, bool) {
        (self.model, self.r620)
    }

    pub(super) fn mig_instance_uuid(&self) -> Option<[u8; 16]> {
        self.mig.gpu_instance
    }

    pub(super) fn mig_compute_instance_uuid(&self) -> Option<[u8; 16]> {
        self.mig.compute_instance
    }

    pub(super) fn set_mig_gpu_uuid(&mut self, uuid: [u8; 16]) {
        self.mig.gpu_uuid = uuid;
    }

    fn next_mig_instance_uuid(&mut self) -> Result<[u8; 16], u32> {
        let Some(generation) = self.mig.generation.checked_add(1) else {
            return Err(super::NV_ERR_INSUFFICIENT_RESOURCES);
        };
        self.mig.generation = generation;
        let mut hash = Sha384::new();
        hash.update(b"virtual-gpu:mig:");
        hash.update(self.mig.gpu_uuid);
        hash.update(generation.to_le_bytes());
        let mut uuid: [u8; 16] = hash.finalize()[..16].try_into().unwrap();
        uuid[6] = (uuid[6] & 0x0f) | 0x80;
        uuid[8] = (uuid[8] & 0x3f) | 0x80;
        Ok(uuid)
    }

    pub(super) fn has_uvm(&self) -> bool {
        matches!(
            self.model,
            Model::Gh100(_) | Model::Gb100 | Model::Gb110 | Model::Gb202(_) | Model::Gr100
        )
    }

    fn has_nvlink_copy_engine(&self) -> bool {
        matches!(self.model, Model::Gb100 | Model::Gb110 | Model::Gr100)
            && self.fabric_endpoint.is_some()
    }

    fn standalone_copy_capabilities(&self) -> u8 {
        let mut capabilities = 0;
        if self.model.is_gb202() || self.has_uvm() {
            // CE4 transfers between framebuffer and guest system memory.
            capabilities |= CE_CAP_SYSMEM | CE_CAP_SYSMEM_READ | CE_CAP_SYSMEM_WRITE;
        }
        if self.has_uvm() {
            // The CE can also address peer mappings if provided by the topology.
            capabilities |= CE_CAP_P2P;
        }
        if self.has_nvlink_copy_engine() {
            capabilities |= CE_CAP_NVLINK_P2P;
        }
        capabilities
    }

    pub(super) fn active_peer_ids(&self) -> u32 {
        if self.compute_peer_enabled {
            self.nvlink.active_peer_ids()
        } else {
            0
        }
    }

    pub(super) fn replayable_fault_page(&self) -> Option<u64> {
        self.replayable_fault_page
    }

    pub(super) fn non_replayable_shadow_queue(&self) -> Option<(u64, u64)> {
        // NV2080_CTRL_FAULT_BUFFER_NON_REPLAYABLE is slot zero.
        self.shadow_fault_buffers[0]
    }

    #[cfg(test)]
    pub(super) fn new(model: Model) -> Self {
        Self::with_wire_layout(model, model == Model::Gr100)
    }

    pub(super) fn with_wire_layout(model: Model, r620: bool) -> Self {
        Self {
            model,
            r620,
            mig: MigState::default(),
            fabric_endpoint: None,
            probe_to_start: None,
            probe_count: 0,
            probe_stopped: false,
            multicast_to_send: None,
            ccu_buffer: None,
            compute_peer_enabled: false,
            externally_managed_fabric: false,
            nvlink: nvlink::LinkState::default(),
            fla_binding: None,
            fabric_address: None,
            global_directory: None,
            replayable_fault_page: None,
            shadow_fault_buffers: [None; 2],
            access_counter_buffers: [None; 2],
        }
    }

    fn prepare_inband_send(&mut self, params: &[u8]) -> u32 {
        let Some(endpoint) = &self.fabric_endpoint else {
            return NV_ERR_NOT_SUPPORTED;
        };
        let size = word(params, NVLINK_INBAND_BUFFER_SIZE) as usize;
        if size > NVLINK_INBAND_BUFFER_SIZE {
            return NV_ERR_INVALID_ARGUMENT;
        }
        match endpoint.prepare_multicast_send(&params[..size]) {
            Ok(send) => {
                self.multicast_to_send = Some(send);
                NV_OK
            }
            Err(InbandSendError::InvalidPacket) => NV_ERR_INVALID_ARGUMENT,
            Err(InbandSendError::Unsupported) => NV_ERR_NOT_SUPPORTED,
            Err(InbandSendError::Busy) => NV_ERR_STATE_IN_USE,
        }
    }

    fn bind_fla(&mut self, params: &[u8], dma: &DmaMappings) -> u32 {
        if self.fabric_endpoint.is_none() {
            return NV_ERR_NOT_SUPPORTED;
        }
        let address = double_word(params, 0);
        let space = word(params, 8);
        match word(params, 12) {
            0 if address.is_multiple_of(PAGE as u64) => {
                let mapped = match space {
                    0 => dma.check_read(address, PAGE).is_ok(),
                    1 => address < self.model.framebuffer_bytes(),
                    _ => return NV_ERR_INVALID_ARGUMENT,
                };
                if !mapped {
                    return NV_ERR_INVALID_ADDRESS;
                }
                self.fla_binding = Some((address, space));
            }
            1 => self.fla_binding = None,
            _ => return NV_ERR_INVALID_ARGUMENT,
        }
        NV_OK
    }

    fn program_fabric_address(&mut self, params: &[u8]) -> u32 {
        if self.fabric_endpoint.is_none() {
            return NV_ERR_NOT_SUPPORTED;
        }
        let address = double_word(params, 8);
        match params[0] {
            0 if address == u64::MAX => self.fabric_address = None,
            // GH100 fabric address mappings use 512 GiB slots.
            0 if address.is_multiple_of(1 << 39) => self.fabric_address = Some(address),
            1 => {}
            _ => return NV_ERR_INVALID_ARGUMENT,
        }
        NV_OK
    }
}

fn clock_query_status(params: &[u8], header_size: usize) -> u32 {
    let count = word(params, header_size - 4) as usize;
    if !(1..=CLOCK_DOMAIN_CAPACITY).contains(&count) {
        return NV_ERR_INVALID_ARGUMENT;
    }
    if params[header_size..]
        .chunks_exact(CLOCK_DOMAIN_ENTRY_SIZE)
        .take(count)
        .all(|entry| matches!(word(entry, 0), 1 | 4))
    {
        NV_OK
    } else {
        NV_ERR_NOT_SUPPORTED
    }
}

pub(super) fn request_length(payload: &[u8]) -> Option<usize> {
    let header = payload.get(..HEADER_SIZE)?;
    HEADER_SIZE.checked_add(word(header, PARAMS_SIZE) as usize)
}

// NV0080_CTRL_DMA_SET_PAGE_DIRECTORY and UNSET_PAGE_DIRECTORY.
const SET_PAGE_DIRECTORY: u32 = 0x0080_1813;
const UNSET_PAGE_DIRECTORY: u32 = 0x0080_1814;

pub(super) fn is_page_directory_control(rpc: &Rpc) -> bool {
    rpc.payload().get(..HEADER_SIZE).is_some_and(|header| {
        matches!(
            word(header, COMMAND),
            SET_PAGE_DIRECTORY | UNSET_PAGE_DIRECTORY
        )
    })
}

pub(super) fn page_directory_reply(
    rpc: &Rpc,
    bar2: &Bar2,
    dma: &DmaMappings,
    root_client: &mut Option<RootClient>,
    model: Model,
    sequence: u32,
) -> (Vec<u8>, u32, Option<MemoryUpdate>) {
    let (header, params) = rpc.payload().split_at(HEADER_SIZE);
    let set = word(header, COMMAND) == SET_PAGE_DIRECTORY;
    let length = if set { 32 } else { 8 };
    let result = (|| {
        if params.len() != length
            || word(header, PARAMS_SIZE) as usize != length
            || word(header, RPC_FLAGS) & RPC_FLAGS_SERIALIZED != 0
        {
            return Err(NV_ERR_INVALID_DATA);
        }
        let root = root_client
            .as_mut()
            .filter(|root| root.handle == word(header, 0))
            .ok_or(NV_ERR_INVALID_CLIENT)?;
        if !set {
            if word(params, 4) > 1 {
                return Err(NV_ERR_INVALID_ARGUMENT);
            }
            root.replace_uvm_directory(word(header, 4), word(params, 0), None)?;
            return Ok(None);
        }

        let address = double_word(params, 0);
        let flags = word(params, 12);
        let aperture = flags & 3;
        if word(params, 8) != 2
            || !matches!(aperture, 0..=2)
            || flags & !7 != 1 << 3
            || !address.is_multiple_of(PAGE as u64)
            || word(params, 20) != 0
            || word(params, 24) > 1
        {
            return Err(NV_ERR_INVALID_ARGUMENT);
        }
        if aperture == 0 {
            Bar2::check_clear_range(model, address, 16).map_err(|_| NV_ERR_INVALID_ADDRESS)?;
        } else {
            dma.check_read(address, 16)
                .map_err(|_| NV_ERR_INVALID_ADDRESS)?;
            dma.check_write(address, 16)
                .map_err(|_| NV_ERR_INVALID_ADDRESS)?;
        }

        let directory = VirtualDirectory::new(address, aperture != 0, 56);
        let previous =
            root.replace_uvm_directory(word(header, 4), word(params, 16), Some(directory))?;
        // On Hopper and Blackwell, the RM-managed half of the VA space is
        // the first entry of the top-level directory. Keep all lower-level
        // tables and leave the UVM-owned entry untouched.
        previous
            .filter(|old| *old != directory)
            .map(|old| {
                bar2.directory_root_entry(old, dma)
                    .map(|entry| MemoryUpdate::DirectoryRoot(directory, entry))
            })
            .transpose()
            .map_err(|_| NV_ERR_INVALID_ADDRESS)
    })();

    let (status, update) = match result {
        Ok(update) => (NV_OK, update),
        Err(status) => (status, None),
    };
    let mut response = vec![0; HEADER_SIZE + length];
    response[..32].copy_from_slice(&header[..32]);
    put_word(&mut response, CONTROL_STATUS, status);
    if status == NV_OK {
        response[HEADER_SIZE..].copy_from_slice(params);
    }
    (rpc.reply(&response, NV_OK, sequence), status, update)
}

pub(super) fn context_control_clients(rpc: &Rpc) -> Option<(u32, u32)> {
    let (header, params) = rpc.payload().split_at_checked(HEADER_SIZE)?;
    let source = word(header, 0);
    let length = match word(header, COMMAND) {
        GPU_PROMOTE_CONTEXT => PROMOTE_CONTEXT_PARAMS_SIZE,
        GPU_EVICT_CONTEXT => EVICT_CONTEXT_PARAMS_SIZE,
        _ => return None,
    };
    if params.len() != length {
        return None;
    }
    let channel_owner = word(params, 12);
    (source != channel_owner).then_some((source, channel_owner))
}

pub(super) fn context_control_reply(
    rpc: &Rpc,
    requester: Option<&RootClient>,
    channel_owner: Option<&mut RootClient>,
    sequence: u32,
) -> (Vec<u8>, u32) {
    let (header, params) = rpc.payload().split_at(HEADER_SIZE);
    let result = (|| {
        if word(header, PARAMS_SIZE) as usize != params.len()
            || word(header, RPC_FLAGS) & RPC_FLAGS_SERIALIZED != 0
        {
            return Err(NV_ERR_INVALID_DATA);
        }
        let requester = requester.ok_or(NV_ERR_INVALID_CLIENT)?;
        if !requester.has_subdevice(word(header, 4)) {
            return Err(NV_ERR_INVALID_OBJECT_HANDLE);
        }
        let generation = requester
            .retained_channel_generation(word(params, 12), word(params, 16))
            .ok_or(NV_ERR_INVALID_OBJECT_HANDLE)?;
        let owner = channel_owner.ok_or(NV_ERR_INVALID_CLIENT)?;
        match word(header, COMMAND) {
            GPU_PROMOTE_CONTEXT => owner.bind_graphics_context(params, generation),
            GPU_EVICT_CONTEXT if word(params, 4) == requester.handle => {
                owner.evict_graphics_context(params, generation)
            }
            _ => Err(NV_ERR_INVALID_ARGUMENT),
        }
    })();
    let status = result.err().unwrap_or(NV_OK);
    if status != NV_OK {
        log::debug!("GSP rejected UVM graphics context control, status {status:#x}");
    }
    let mut response = vec![0; HEADER_SIZE + params.len()];
    response[..32].copy_from_slice(&header[..32]);
    put_word(&mut response, CONTROL_STATUS, status);
    (rpc.reply(&response, NV_OK, sequence), status)
}

pub(super) fn reply(
    rpc: &Rpc,
    pci: PciIdentity,
    bar_offsets: [u64; 3],
    dma: &DmaMappings,
    root_client: &mut Option<RootClient>,
    state: &mut State,
    status_sequence: u32,
) -> Option<(Vec<u8>, u32)> {
    let Some((header, request_params)) = rpc.payload().split_at_checked(HEADER_SIZE) else {
        return Some((
            rpc.reply(&[], NV_ERR_INVALID_DATA, status_sequence),
            NV_ERR_INVALID_DATA,
        ));
    };
    let command = word(header, COMMAND);
    let graphics_query = graphics_static_query(command, state.model, state.r620);
    let nvlink_size = nvlink::size(command, state.r620);
    let params_size = match command {
        BINAPI_GET_LICENSABLE_FEATURES if state.r620 => 1376,
        BINAPI_GET_LICENSABLE_FEATURES if state.model.has_compute_channels() => {
            BINAPI_LICENSABLE_FEATURES_SIZE
        }
        BINAPI_GET_DISPLAY_ACTIVE => 1, // Both R580 and R620 send a one-byte parameter.
        GROUP_PROMOTE_FAULT_METHOD_BUFFERS if state.model.has_compute_channels() => {
            FAULT_BUFFER_PARAMS_SIZE
        }
        GPU_PROMOTE_CONTEXT if state.model.has_compute_channels() => PROMOTE_CONTEXT_PARAMS_SIZE,
        GR_SET_CTXSW_PREEMPTION_MODE if state.model.has_compute_channels() => {
            GR_PREEMPTION_MODE_PARAMS_SIZE
        }
        PERF_BOOST_SET if state.model.has_compute_channels() => 8,
        DEVICE_SET_PERF_CUDA_LIMIT if state.model.has_compute_channels() => 1,
        DEVICE_DISABLE_PERF_CUDA_LIMIT if state.model.has_compute_channels() => 0,
        GPU_GET_BRAND_CAPS => size_of::<u32>(),
        GPU_LEGACY_PEER_CAPS if state.model.has_compute_channels() => 1,
        GPU_LEGACY_FEATURE_QUERY if state.model.has_compute_channels() => {
            GPU_LEGACY_FEATURE_QUERY_SIZE
        }
        GSP_GET_FEATURES if state.model.has_compute_channels() => GSP_FEATURES_SIZE,
        NVLINK_INBAND_SEND_DATA => NVLINK_INBAND_SEND_SIZE,
        GPU_GET_INFO_V2 if state.r620 => R620_GPU_INFO_V2_SIZE,
        GPU_GET_INFO_V2 if state.model.has_compute_channels() => GPU_INFO_V2_SIZE,
        BIOS_GET_INFO_V2 if state.r620 => BIOS_INFO_V2_SIZE,
        CE_GET_PHYSICAL_CAPS => 8,
        CE_GET_ALL_PHYSICAL_CAPS if state.model.has_compute_channels() => CE_ALL_CAPS_SIZE,
        GRMGR_GET_GR_FS_INFO if state.model.has_compute_channels() => GR_FS_INFO_SIZE,
        GRMGR_GET_SKYLINE_INFO if state.r620 => GRMGR_SKYLINE_INFO_SIZE,
        GRMGR_GET_SKYLINE_INFO if state.supports_mig() => 228,
        FB_GET_INFO_V2 if state.model.has_compute_channels() => FB_INFO_V2_SIZE,
        MASTER_GET_VIRTUAL_FUNCTION_ERROR_CONT_INTR_MASK => MASTER_ERROR_CONT_MASK_SIZE,
        GPU_QUERY_ECC_STATUS if state.r620 => 1824,
        GPU_QUERY_ECC_STATUS if state.model.has_compute_channels() => GPU_ECC_STATUS_SIZE,
        CLK_DOMAIN_MASK | CLK_DOMAIN_SELECT if state.model.has_compute_channels() => 8,
        CLK_DOMAIN_DATA if state.model.has_compute_channels() => CLK_DOMAIN_DATA_SIZE,
        PERF_CLOCK_INFO if state.model.has_compute_channels() => PERF_CLOCK_INFO_SIZE,
        PERF_CLOCK_CAPABILITIES if state.model.has_compute_channels() => 4,
        CLK_LEGACY_REQUEST if state.model.is_gh100() => 4,
        SYNC_FABRIC_PROBE_INFO if state.r620 => 24,
        GET_CHIP_INFO => CHIP_INFO_SIZE,
        GET_OEM_BOARD_INFO => 136,
        // R620 expands the compressed map to 16 KiB and adds 4 KiB of profiling ranges.
        GET_USER_REGISTER_ACCESS_MAP if state.r620 => 20_492,
        GET_USER_REGISTER_ACCESS_MAP => REGISTER_MAP_PARAMS_SIZE,
        GET_CONSTRUCTED_FALCON_INFO => FALCON_INFO_SIZE,
        GET_DEVICE_INFO_TABLE => DEVICE_INFO_TABLE_SIZE,
        FIFO_GET_DEVICE_INFO_TABLE if state.r620 => 3468,
        FIFO_GET_DEVICE_INFO_TABLE => FIFO_DEVICE_INFO_SIZE,
        FIFO_GET_NUM_CHANNELS => FIFO_NUM_CHANNELS_PARAMS_SIZE,
        INTR_GET_KERNEL_TABLE if state.r620 => 2128,
        INTR_GET_KERNEL_TABLE => KERNEL_INTERRUPT_TABLE_SIZE,
        nvlink::GET_DEVICE_INFO if state.r620 => 2136,
        UVM_GET_ACCESS_COUNTER_BUFFER_ENABLED if state.r620 => 1,
        UVM_REGISTER_ACCESS_COUNTER_BUFFER => UVM_REGISTER_ACCESS_COUNTER_BUFFER_SIZE,
        UVM_UNREGISTER_ACCESS_COUNTER_BUFFER => size_of::<u32>(),
        VIDMEM_ACCESS_BIT_DUMP if state.model == Model::Gr100 => VIDMEM_ACCESS_BIT_DUMP_SIZE,
        MEMSYS_GET_STATIC_CONFIG => MEMSYS_STATIC_CONFIG_SIZE,
        BUS_GET_PCI_BAR_INFO => PCI_BAR_INFO_SIZE,
        BUS_GET_INFO_V2 if state.model.has_compute_channels() => BUS_INFO_V2_SIZE,
        BUS_GET_PCIE_SUPPORTED_GPU_ATOMICS if state.model.has_compute_channels() => {
            BUS_PCIE_GPU_ATOMICS_SIZE
        }
        BUS_GET_C2C_INFO if state.model.has_compute_channels() => BUS_C2C_INFO_SIZE,
        GET_PCIE_P2P_CAPS if state.r620 => 5,
        GET_PCIE_P2P_CAPS => 3,
        FLA_BIND_INSTANCE_BLOCK | NVLINK_FABRIC_ADDRESS => 16,
        START_FABRIC_PROBE if state.r620 => 4,
        START_FABRIC_PROBE => 2,
        GET_FABRIC_PROBE_INFO => 8,
        STOP_FABRIC_PROBE => 0,
        SYNC_EXTERNAL_FABRIC_MANAGEMENT => 1,
        DISPLAY_GET_IP_VERSION => DISPLAY_IP_VERSION_SIZE,
        GPU_GET_SMC_MODE | MIG_SET_PARTITIONING_MODE => 4,
        MIG_CHECK_CTS_ID => 16,
        MIG_GET_CAPACITY | MIG_COMPUTE_CAPACITY => 280,
        MIG_CREATE_COMPUTE_INSTANCE if state.r620 => 492,
        MIG_CREATE_COMPUTE_INSTANCE => 460,
        MIG_DELETE_COMPUTE_INSTANCE => 36,
        MIG_GET_COMPUTE_INSTANCE if state.r620 => 484,
        MIG_GET_COMPUTE_INSTANCE => 452,
        MIG_GET_COMPUTE_IDS => 364,
        MIG_EXPORT_COMPUTE_INSTANCE if state.r620 => 104,
        MIG_EXPORT_COMPUTE_INSTANCE => 96,
        MIG_IMPORT_COMPUTE_INSTANCE if state.r620 => 104,
        MIG_IMPORT_COMPUTE_INSTANCE => 96,
        MIG_SET_GPU_INSTANCE => 392,
        MIG_GET_GPU_INSTANCES => 1864,
        MIG_EXPORT_GPU_INSTANCE | MIG_IMPORT_GPU_INSTANCE => 80,
        MIG_SET_PARTITIONABLE_MEMORY => 40,
        MIG_GET_PARTITIONABLE_ENGINES => 32,
        MIG_GET_MEMORY_RANGES => 240,
        MIG_GET_MEMORY_CONFIG | MIG_GET_MEMORY_PARTITION_TABLE => 32,
        MIG_GET_COMPUTE_PROFILES => 196,
        MIG_GET_GPU_PROFILES => 6488,
        CONF_COMPUTE_GET_STATIC_INFO => CONF_COMPUTE_STATIC_INFO_SIZE,
        BIF_GET_STATIC_INFO => BIF_STATIC_INFO_SIZE,
        CE_GET_FAULT_METHOD_BUFFER_SIZE => CE_FAULT_METHOD_BUFFER_PARAMS_SIZE,
        CE_GET_LCE_SHIM_INFO if state.r620 => 12,
        CE_GET_PCE_MASK => 8,
        CE_UPDATE_CLASS_DB => 4,
        CE_UPDATE_PCE_LCE_MAPPINGS if state.r620 => 156 + R620_CE_MAPPING_EXTRA,
        CE_UPDATE_PCE_LCE_MAPPINGS => 156,
        CE_GET_HUB_PCE_MASK => 136,
        CE_GET_PCE_CONFIG if state.r620 => 32,
        CE_GET_PCE_CONFIG => 28,
        MIG_CE_GET_PCE_CONFIG => 24,
        MIG_CE_UPDATE_PCE_MAPPINGS => 264,
        CE_IS_DECOMP_LCE_ENABLED => 8,
        INIT_USER_SHARED_DATA => USER_SHARED_DATA_PARAMS_SIZE,
        USER_SHARED_DATA_SET_DATA_POLL => USER_SHARED_DATA_POLL_PARAMS_SIZE,
        EVENT_SET_NOTIFICATION => EVENT_NOTIFICATION_PARAMS_SIZE,
        MC_SERVICE_INTERRUPTS if state.model.has_compute_channels() => 4,
        CHANNEL_SCHEDULE | GROUP_SCHEDULE => 3,
        CHANNEL_STOP if state.has_uvm() => 1,
        GROUP_SET_TIMESLICE | GROUP_GET_TIMESLICE if state.model.has_compute_channels() => {
            size_of::<u64>()
        }
        GROUP_PREEMPT if state.model.has_compute_channels() => GROUP_PREEMPT_PARAMS_SIZE,
        DEBUG_SET_EXCEPTION_MASK if state.model.has_compute_channels() => size_of::<u32>(),
        DEBUG_READ_ALL_SM_ERROR_STATES if state.model.has_compute_channels() => {
            DEBUG_READ_ALL_SM_ERROR_STATES_SIZE
        }
        DEBUG_CLEAR_ALL_SM_ERROR_STATES if state.model.has_compute_channels() => 8,
        CHANNEL_WORK_SUBMIT_TOKEN => 4,
        GMMU_GET_STATIC_INFO => GMMU_STATIC_INFO_SIZE,
        GMMU_REGISTER_FAULT_BUFFER => GMMU_REGISTER_FAULT_BUFFER_SIZE,
        GMMU_UNREGISTER_FAULT_BUFFER => 0,
        GMMU_REGISTER_SHADOW_FAULT_BUFFER => GMMU_REGISTER_SHADOW_FAULT_BUFFER_SIZE,
        GMMU_UNREGISTER_SHADOW_FAULT_BUFFER => size_of::<u32>(),
        MEMSYS_L2_INVALIDATE_EVICT => L2_INVALIDATE_EVICT_PARAMS_SIZE,
        BUS_FLUSH_WITH_SYSMEMBAR | NVLINK_ENABLE_COMPUTE_PEER => 0,
        PERF_GPU_BOOST_SYNC_GET_INFO => GPU_BOOST_SYNC_INFO_SIZE,
        GR_GET_FECS_TRACE_HW_ENABLE => FECS_TRACE_HW_ENABLE_SIZE,
        CCU_GET_SAMPLE_INFO => CCU_SAMPLE_INFO_SIZE,
        CCU_MAP => CCU_MAP_SIZE,
        CCU_UNMAP => CCU_UNMAP_SIZE,
        GPU_GET_VMMU_SEGMENT_SIZE => VMMU_SEGMENT_SIZE_PARAMS_SIZE,
        LOG_OOB_XID if state.has_uvm() => OOB_XID_SIZE,
        GMMU_COPY_RESERVED_GLOBAL_VA | VASPACE_COPY_RESERVED_PDES => global_va::PARAMS_SIZE,
        _ => {
            if let Some(size) = nvlink_size.or(graphics_query.map(|(size, _)| size)) {
                size
            } else {
                let sequence = word(&rpc.data, RPC_SEQUENCE);
                log::debug!(
                    "GSP awaiting handler for RM control {command:#010x}, sequence {sequence}"
                );
                return None;
            }
        }
    };
    if request_params.len() != params_size
        || word(header, PARAMS_SIZE) as usize != params_size
        || word(header, RPC_FLAGS) & RPC_FLAGS_SERIALIZED != 0
    {
        log::debug!(
            "RM control {command:#010x}: expected {params_size} bytes, received {} (declared {}, flags {:#x})",
            request_params.len(), word(header, PARAMS_SIZE), word(header, RPC_FLAGS)
        );
        return Some((
            rpc.reply(&[], NV_ERR_INVALID_DATA, status_sequence),
            NV_ERR_INVALID_DATA,
        ));
    }

    let mut group_timeslice = 0;
    let mut mig_response_uuid = None;
    let status = if command == MASTER_GET_VIRTUAL_FUNCTION_ERROR_CONT_INTR_MASK {
        match root_client
            .as_ref()
            .filter(|root| root.handle == word(header, 0))
        {
            None => NV_ERR_INVALID_CLIENT,
            Some(root) if !root.has_subdevice_master(word(header, 4)) => {
                NV_ERR_INVALID_OBJECT_HANDLE
            }
            Some(_)
                if state
                    .fabric_endpoint
                    .as_ref()
                    .is_none_or(GpuEndpoint::uses_ls10) =>
            {
                NV_ERR_NOT_SUPPORTED
            }
            Some(_) => NV_OK,
        }
    } else if matches!(
        command,
        BINAPI_GET_LICENSABLE_FEATURES | BINAPI_GET_DISPLAY_ACTIVE
    ) {
        match root_client
            .as_ref()
            .filter(|root| root.handle == word(header, 0))
        {
            None => NV_ERR_INVALID_CLIENT,
            Some(root) if !root.has_binary_api(word(header, 4)) => NV_ERR_INVALID_OBJECT_HANDLE,
            // The headless model has no display engine to query.
            Some(_) if command == BINAPI_GET_DISPLAY_ACTIVE => NV_ERR_NOT_SUPPORTED,
            Some(_) => NV_OK,
        }
    } else if command == DEVICE_DISABLE_PERF_CUDA_LIMIT {
        match (word(header, 0), word(header, 4)) {
            (INTERNAL_CLIENT, INTERNAL_DEVICE) => NV_OK,
            (INTERNAL_CLIENT, _) => NV_ERR_INVALID_OBJECT_HANDLE,
            _ => NV_ERR_INVALID_CLIENT,
        }
    } else if matches!(command, DEVICE_SET_PERF_CUDA_LIMIT | GPU_GET_BRAND_CAPS) {
        match root_client
            .as_ref()
            .filter(|root| root.handle == word(header, 0))
        {
            None => NV_ERR_INVALID_CLIENT,
            Some(root) if !root.has_device(word(header, 4)) => NV_ERR_INVALID_OBJECT_HANDLE,
            Some(_) if command == GPU_GET_BRAND_CAPS => NV_OK,
            Some(_) if request_params[0] > 1 => NV_ERR_INVALID_ARGUMENT,
            // The virtual device runs at fixed performance. NVIDIA's virtual
            // perf path also completes this control without changing clocks.
            Some(_) => NV_OK,
        }
    } else if matches!(command, CE_GET_PCE_MASK | CE_GET_LCE_SHIM_INFO)
        && state.model.has_compute_channels()
        && word(header, 0) != INTERNAL_CLIENT
    {
        match root_client
            .as_ref()
            .filter(|root| root.handle == word(header, 0))
        {
            None => NV_ERR_INVALID_CLIENT,
            Some(root) if !root.has_subdevice(word(header, 4)) => NV_ERR_INVALID_OBJECT_HANDLE,
            Some(_) if !(9..17).contains(&word(request_params, 0)) => NV_ERR_INVALID_ARGUMENT,
            Some(_) => NV_OK,
        }
    } else if command == VIDMEM_ACCESS_BIT_DUMP {
        match root_client
            .as_ref()
            .filter(|root| root.handle == word(header, 0))
        {
            None => NV_ERR_INVALID_CLIENT,
            Some(root) if !root.has_access_bit_buffer(word(header, 4)) => {
                NV_ERR_INVALID_OBJECT_HANDLE
            }
            Some(_) if word(request_params, 4) > 2 => NV_ERR_INVALID_ARGUMENT,
            Some(_) if request_params[0] != 0 => NV_ERR_NOT_SUPPORTED,
            Some(_) => NV_OK,
        }
    } else if command == MIG_CHECK_CTS_ID {
        let client = word(header, 0);
        let subdevice = word(header, 4);
        if !state.supports_mig() {
            NV_ERR_NOT_SUPPORTED
        } else if request_params[4] > 1 {
            NV_ERR_INVALID_ARGUMENT
        } else if (client, subdevice) == (INTERNAL_CLIENT, INTERNAL_SUBDEVICE)
            && request_params[4] == 0
        {
            NV_OK
        } else {
            match root_client.as_ref().filter(|root| root.handle == client) {
                None => NV_ERR_INVALID_CLIENT,
                Some(root) if !root.has_subdevice(subdevice) => NV_ERR_INVALID_OBJECT_HANDLE,
                Some(root)
                    if request_params[4] == 1
                        && !root.has_mig_subscription(state.mig.gpu_instance) =>
                {
                    NV_ERR_INVALID_OBJECT_HANDLE
                }
                Some(_) => NV_OK,
            }
        }
    } else if matches!(
        command,
        MIG_CREATE_COMPUTE_INSTANCE
            | MIG_DELETE_COMPUTE_INSTANCE
            | MIG_GET_COMPUTE_INSTANCE
            | MIG_GET_COMPUTE_IDS
            | MIG_EXPORT_COMPUTE_INSTANCE
            | MIG_IMPORT_COMPUTE_INSTANCE
            | MIG_COMPUTE_CAPACITY
    ) {
        match root_client
            .as_ref()
            .filter(|root| root.handle == word(header, 0))
        {
            None => NV_ERR_INVALID_CLIENT,
            Some(root) if !root.has_mig_partition(word(header, 4), state.mig.gpu_instance) => {
                NV_ERR_INVALID_OBJECT_HANDLE
            }
            Some(_) if state.mig.gpu_instance.is_none() => NV_ERR_INVALID_STATE,
            Some(_) => match command {
                MIG_CREATE_COMPUTE_INSTANCE => {
                    let count = word(request_params, 8);
                    let flags = word(request_params, 4);
                    let compute_size = word(request_params, 60);
                    let query = request_params[0];
                    if count != 1
                        || compute_size != 0
                        || query > 1
                        || flags & !3 != 0
                        || (flags & 1 != 0 && word(request_params, request_params.len() - 32) != 0)
                        || (flags & 2 != 0 && word(request_params, 56) != 0)
                        || state.mig.compute_instance.is_some()
                    {
                        NV_ERR_INVALID_ARGUMENT
                    } else if query == 0 {
                        match state.next_mig_instance_uuid() {
                            Ok(uuid) => {
                                state.mig.compute_instance = Some(uuid);
                                NV_OK
                            }
                            Err(status) => status,
                        }
                    } else {
                        NV_OK
                    }
                }
                MIG_DELETE_COMPUTE_INSTANCE => {
                    if word(request_params, 0) != 1
                        || word(request_params, 4) != 0
                        || state.mig.compute_instance.is_none()
                    {
                        NV_ERR_INVALID_ARGUMENT
                    } else {
                        state.mig.compute_instance = None;
                        NV_OK
                    }
                }
                MIG_EXPORT_COMPUTE_INSTANCE
                    if word(request_params, 0) != 0 || state.mig.compute_instance.is_none() =>
                {
                    NV_ERR_INVALID_ARGUMENT
                }
                MIG_IMPORT_COMPUTE_INSTANCE => {
                    let uuid: [u8; 16] = request_params[40..56].try_into().unwrap();
                    if word(request_params, 0) != 0
                        || word(request_params, 60) != 1
                        || word(request_params, 68) != 0
                        || word(request_params, 72) != MIG_VEID_COUNT
                        || uuid == [0; 16]
                        || state.mig.compute_instance.is_some()
                    {
                        NV_ERR_INVALID_ARGUMENT
                    } else {
                        match state.next_mig_instance_uuid() {
                            Ok(_) => {
                                state.mig.compute_instance = Some(uuid);
                                NV_OK
                            }
                            Err(status) => status,
                        }
                    }
                }
                _ => NV_OK,
            },
        }
    } else if matches!(
        command,
        GPU_GET_INFO_V2
            | BIOS_GET_INFO_V2
            | MIG_GET_CAPACITY
            | MIG_GET_GPU_INSTANCES
            | GSP_GET_FEATURES
            | GPU_LEGACY_FEATURE_QUERY
            | GPU_LEGACY_PEER_CAPS
            | PERF_BOOST_SET
            | FB_GET_INFO_V2
            | CE_GET_ALL_PHYSICAL_CAPS
            | MC_SERVICE_INTERRUPTS
            | GRMGR_GET_GR_FS_INFO
            | GPU_QUERY_ECC_STATUS
            | UVM_GET_ACCESS_COUNTER_BUFFER_ENABLED
            | UVM_REGISTER_ACCESS_COUNTER_BUFFER
            | UVM_UNREGISTER_ACCESS_COUNTER_BUFFER
            | CLK_DOMAIN_MASK
            | CLK_DOMAIN_DATA
            | CLK_DOMAIN_SELECT
            | CLK_LEGACY_REQUEST
            | PERF_CLOCK_INFO
            | PERF_CLOCK_CAPABILITIES
            | BUS_GET_PCIE_SUPPORTED_GPU_ATOMICS
            | BUS_GET_C2C_INFO
    ) {
        match root_client
            .as_ref()
            .filter(|root| root.handle == word(header, 0))
        {
            None => NV_ERR_INVALID_CLIENT,
            Some(root) if !root.has_subdevice(word(header, 4)) => NV_ERR_INVALID_OBJECT_HANDLE,
            Some(_) => match command {
                MIG_GET_CAPACITY | MIG_GET_GPU_INSTANCES if !state.supports_mig() => {
                    NV_ERR_NOT_SUPPORTED
                }
                MIG_GET_CAPACITY | MIG_GET_GPU_INSTANCES => NV_OK,
                CE_GET_ALL_PHYSICAL_CAPS
                | GSP_GET_FEATURES
                | GPU_LEGACY_PEER_CAPS
                | UVM_GET_ACCESS_COUNTER_BUFFER_ENABLED => NV_OK,
                // Commands retire synchronously and status events are published
                // when produced, so a valid poll has no deferred firmware ISR.
                MC_SERVICE_INTERRUPTS => match word(request_params, 0) {
                    1 | u32::MAX => NV_OK,
                    _ => NV_ERR_INVALID_ARGUMENT,
                },
                GRMGR_GET_GR_FS_INFO => {
                    let count = word(request_params, 0) & 0xffff;
                    if (1..=GR_FS_QUERY_COUNT as u32).contains(&count) {
                        NV_OK
                    } else {
                        NV_ERR_INVALID_ARGUMENT
                    }
                }
                UVM_REGISTER_ACCESS_COUNTER_BUFFER => {
                    let index = word(request_params, 0) as usize;
                    match state.access_counter_buffers.get_mut(index) {
                        Some(slot) if word(request_params, 4) as usize == ACCESS_COUNTER_BYTES => {
                            let pages =
                                std::array::from_fn(|i| double_word(request_params, 8 + i * 8));
                            if pages.iter().any(|&page| {
                                !page.is_multiple_of(PAGE as u64)
                                    || dma.check_write(page, PAGE).is_err()
                            }) {
                                NV_ERR_INVALID_ADDRESS
                            } else if slot.is_some_and(|registered| registered != pages) {
                                NV_ERR_INVALID_STATE
                            } else {
                                *slot = Some(pages);
                                NV_OK
                            }
                        }
                        _ => NV_ERR_INVALID_ARGUMENT,
                    }
                }
                UVM_UNREGISTER_ACCESS_COUNTER_BUFFER => {
                    if let Some(slot) = state
                        .access_counter_buffers
                        .get_mut(word(request_params, 0) as usize)
                    {
                        *slot = None;
                        NV_OK
                    } else {
                        NV_ERR_INVALID_ARGUMENT
                    }
                }
                GPU_GET_INFO_V2 => gpu_info_status(request_params),
                FB_GET_INFO_V2 => {
                    let count = word(request_params, 0) as usize;
                    if !(1..=FB_INFO_ENTRIES).contains(&count) {
                        NV_ERR_INVALID_ARGUMENT
                    } else if request_params[4..]
                        .chunks_exact(8)
                        .take(count)
                        .all(|entry| fb_info_value(word(entry, 0)).is_some())
                    {
                        NV_OK
                    } else {
                        NV_ERR_NOT_SUPPORTED
                    }
                }
                // The model's framebuffer has no ECC controller.
                GPU_QUERY_ECC_STATUS | BIOS_GET_INFO_V2 => NV_ERR_NOT_SUPPORTED,
                CLK_DOMAIN_MASK | CLK_DOMAIN_SELECT | PERF_CLOCK_CAPABILITIES => NV_OK,
                CLK_DOMAIN_DATA => clock_query_status(request_params, CLK_DOMAIN_DATA_HEADER_SIZE),
                PERF_CLOCK_INFO if word(request_params, 0) == PERF_CLOCK_STATIC_LIMITS => {
                    clock_query_status(request_params, PERF_CLOCK_INFO_HEADER_SIZE)
                }
                // The software GPU has no hardware clock controller.
                CLK_LEGACY_REQUEST | PERF_CLOCK_INFO => NV_ERR_NOT_SUPPORTED,
                PERF_BOOST_SET => {
                    let flags = word(request_params, 0);
                    let duration = word(request_params, 4);
                    if flags & !PERF_BOOST_ALLOWED_FLAGS != 0
                        || (flags & 3) == 3
                        || (duration > PERF_BOOST_MAX_DURATION && duration != u32::MAX)
                    {
                        NV_ERR_INVALID_ARGUMENT
                    } else {
                        NV_OK
                    }
                }
                GPU_LEGACY_FEATURE_QUERY => {
                    let count = word(request_params, 0) as usize;
                    if !(1..=(GPU_LEGACY_FEATURE_QUERY_SIZE - 4) / 8).contains(&count) {
                        NV_ERR_INVALID_ARGUMENT
                    } else if request_params[4..]
                        .chunks_exact(8)
                        .take(count)
                        .all(|entry| matches!(word(entry, 0), 0x0c | 0x25))
                    {
                        NV_OK
                    } else {
                        NV_ERR_NOT_SUPPORTED
                    }
                }
                BUS_GET_PCIE_SUPPORTED_GPU_ATOMICS => match word(request_params, 0) {
                    0 | 1 => NV_OK,            // System memory and GPU-local capability.
                    2 => NV_ERR_NOT_SUPPORTED, // There is no PCIe peer.
                    _ => NV_ERR_INVALID_ARGUMENT,
                },
                BUS_GET_C2C_INFO => NV_OK,
                _ => unreachable!(),
            },
        }
    } else if let Some((_, graphics_status)) = graphics_query {
        match root_client
            .as_ref()
            .filter(|root| root.handle == word(header, 0))
        {
            None => NV_ERR_INVALID_CLIENT,
            Some(root) if !root.has_subdevice(word(header, 4)) => NV_ERR_INVALID_OBJECT_HANDLE,
            Some(_) => graphics_status,
        }
    } else if command == CE_IS_DECOMP_LCE_ENABLED {
        let client = word(header, 0);
        let subdevice = word(header, 4);
        match (client, subdevice) {
            (INTERNAL_CLIENT, INTERNAL_SUBDEVICE) => NV_OK,
            (INTERNAL_CLIENT, _) => NV_ERR_INVALID_OBJECT_HANDLE,
            _ => match root_client.as_ref().filter(|root| root.handle == client) {
                None => NV_ERR_INVALID_CLIENT,
                Some(root) if !root.has_subdevice(subdevice) => NV_ERR_INVALID_OBJECT_HANDLE,
                Some(_) => NV_OK,
            },
        }
    } else if matches!(
        command,
        CHANNEL_SCHEDULE | CHANNEL_WORK_SUBMIT_TOKEN | CHANNEL_STOP
    ) {
        let result = root_client
            .as_mut()
            .filter(|root| root.handle == word(header, 0))
            .ok_or(NV_ERR_INVALID_CLIENT)
            .and_then(|root| {
                let channel = root.channel_mut(word(header, 4))?;
                match (command, request_params) {
                    (CHANNEL_WORK_SUBMIT_TOKEN, _) => (),
                    (CHANNEL_SCHEDULE, [0, 0, 0]) | (CHANNEL_STOP, [0 | 1]) => {
                        channel.enabled = false
                    }
                    (CHANNEL_SCHEDULE, [1, 0, 0]) if channel.object.is_some() => {
                        channel.enabled = true
                    }
                    _ => return Err(NV_ERR_INVALID_ARGUMENT),
                }
                Ok(())
            });
        result.err().unwrap_or(NV_OK)
    } else if command == GROUP_SCHEDULE {
        root_client
            .as_mut()
            .filter(|root| root.handle == word(header, 0))
            .ok_or(NV_ERR_INVALID_CLIENT)
            .and_then(|root| match request_params {
                [enable @ 0..=1, 0, 0] => root.schedule_group(word(header, 4), *enable == 1),
                _ => Err(NV_ERR_INVALID_ARGUMENT),
            })
            .err()
            .unwrap_or(NV_OK)
    } else if matches!(command, GROUP_SET_TIMESLICE | GROUP_GET_TIMESLICE) {
        let result = root_client
            .as_mut()
            .filter(|root| root.handle == word(header, 0))
            .ok_or(NV_ERR_INVALID_CLIENT)
            .and_then(|root| {
                let requested =
                    (command == GROUP_SET_TIMESLICE).then(|| double_word(request_params, 0));
                root.group_timeslice(word(header, 4), requested)
            });
        match result {
            Ok(timeslice) => {
                group_timeslice = timeslice;
                NV_OK
            }
            Err(status) => status,
        }
    } else if command == DEBUG_SET_EXCEPTION_MASK {
        let result = root_client
            .as_mut()
            .filter(|root| root.handle == word(header, 0))
            .ok_or(NV_ERR_INVALID_CLIENT)
            .and_then(|root| {
                root.set_debug_exception_mask(word(header, 4), word(request_params, 0))
            });
        result.err().unwrap_or(NV_OK)
    } else if matches!(
        command,
        DEBUG_CLEAR_ALL_SM_ERROR_STATES | DEBUG_READ_ALL_SM_ERROR_STATES
    ) {
        root_client
            .as_ref()
            .filter(|root| root.handle == word(header, 0))
            .ok_or(NV_ERR_INVALID_CLIENT)
            .and_then(|root| {
                root.check_sm_debugger_channel(word(header, 4), word(request_params, 0))
            })
            .err()
            .unwrap_or(if command == DEBUG_READ_ALL_SM_ERROR_STATES {
                // Software SMs report faults through the channel notifier.
                // They do not retain the hardware error registers read here.
                NV_ERR_NOT_SUPPORTED
            } else {
                NV_OK
            })
    } else if command == GROUP_PREEMPT {
        match root_client
            .as_ref()
            .filter(|root| root.handle == word(header, 0))
        {
            None => NV_ERR_INVALID_CLIENT,
            Some(root) if !root.has_channel_group(word(header, 4)) => NV_ERR_INVALID_OBJECT_HANDLE,
            Some(_)
                if request_params[0] > 1
                    || request_params[1] > 1
                    || (request_params[1] == 1
                        && word(request_params, 4) > GROUP_PREEMPT_MAX_TIMEOUT_US) =>
            {
                NV_ERR_INVALID_ARGUMENT
            }
            // Doorbell servicing is synchronous. By the time the RM control
            // runs, this group has already reached a wait-for-idle boundary.
            Some(_) => NV_OK,
        }
    } else if command == GPU_PROMOTE_CONTEXT {
        root_client
            .as_mut()
            .filter(|root| root.handle == word(header, 0))
            .ok_or(NV_ERR_INVALID_CLIENT)
            .and_then(|root| {
                if !root.has_subdevice(word(header, 4)) {
                    return Err(NV_ERR_INVALID_OBJECT_HANDLE);
                }
                root.promote_graphics_context(request_params, state.model)
            })
            .err()
            .unwrap_or(NV_OK)
    } else if command == GR_SET_CTXSW_PREEMPTION_MODE {
        let flags = word(request_params, 0);
        log::trace!(
            "Graphics preemption flags={flags:#x}, graphics={}, compute={}",
            word(request_params, 8),
            word(request_params, 12)
        );
        let result = root_client
            .as_mut()
            .filter(|root| root.handle == word(header, 0))
            .ok_or(NV_ERR_INVALID_CLIENT)
            .and_then(|root| {
                if !root.has_subdevice(word(header, 4)) {
                    return Err(NV_ERR_INVALID_OBJECT_HANDLE);
                }
                if flags & !3 != 0
                    || word(request_params, 16) != 0
                    || double_word(request_params, 24) != 0
                {
                    return Err(NV_ERR_INVALID_ARGUMENT);
                }
                if flags & 2 != 0 && word(request_params, 8) != 0 {
                    return Err(NV_ERR_NOT_SUPPORTED);
                }
                let mode = match (flags & 1, word(request_params, 12)) {
                    (0, _) => None,
                    (_, 0) => Some(ComputePreemption::WaitForIdle),
                    (_, 2) => Some(ComputePreemption::Instruction),
                    _ => return Err(NV_ERR_NOT_SUPPORTED),
                };
                root.set_compute_preemption(word(request_params, 4), mode)
            });
        result.err().unwrap_or(NV_OK)
    } else if command == GROUP_PROMOTE_FAULT_METHOD_BUFFERS {
        let result = root_client
            .as_mut()
            .filter(|root| root.handle == word(header, 0))
            .ok_or(NV_ERR_INVALID_CLIENT)
            .and_then(|root| {
                root.set_group_fault_buffers(word(header, 4), request_params, dma, state.model)
            });
        result.err().unwrap_or(NV_OK)
    } else if command == LOG_OOB_XID {
        let length = word(request_params, OOB_XID_LENGTH) as usize;
        if (word(header, 0), word(header, 4)) != (INTERNAL_CLIENT, INTERNAL_SUBDEVICE) {
            NV_ERR_INVALID_OBJECT_HANDLE
        } else if length >= OOB_XID_MESSAGE_SIZE || request_params[4 + length] != 0 {
            NV_ERR_INVALID_ARGUMENT
        } else {
            log::debug!("Guest driver reported GPU Xid {}", word(request_params, 0));
            NV_OK
        }
    } else if command == VASPACE_COPY_RESERVED_PDES {
        let result = root_client
            .as_mut()
            .filter(|root| root.handle == word(header, 0))
            .ok_or(NV_ERR_INVALID_CLIENT)
            .and_then(|root| {
                root.set_vaspace_directory(
                    word(header, 4),
                    GlobalDirectory::from_params(request_params, dma, state.model)?,
                )
            });
        result.err().unwrap_or(NV_OK)
    } else if command == EVENT_SET_NOTIFICATION {
        let result = root_client
            .as_mut()
            .filter(|root| root.handle == word(header, 0))
            .ok_or(NV_ERR_INVALID_CLIENT)
            .and_then(|root| {
                root.set_notification(
                    word(header, 4),
                    word(request_params, 0),
                    word(request_params, 4),
                )
            });
        result.err().unwrap_or(NV_OK)
    } else if command == SYNC_EXTERNAL_FABRIC_MANAGEMENT {
        if word(header, 0) != INTERNAL_CLIENT || word(header, 4) != INTERNAL_CLIENT {
            NV_ERR_INVALID_CLIENT
        } else if request_params[0] > 1 {
            NV_ERR_INVALID_ARGUMENT
        } else {
            state.externally_managed_fabric = request_params[0] == 1;
            NV_OK
        }
    } else if word(header, 0) != INTERNAL_CLIENT {
        NV_ERR_INVALID_CLIENT
    } else if word(header, 4) != INTERNAL_SUBDEVICE {
        NV_ERR_INVALID_OBJECT_HANDLE
    } else {
        match command {
            // CPU-RM interprets this control status as an absent capability.
            MIG_SET_PARTITIONING_MODE
            | MIG_SET_GPU_INSTANCE
            | MIG_EXPORT_GPU_INSTANCE
            | MIG_IMPORT_GPU_INSTANCE
            | MIG_SET_PARTITIONABLE_MEMORY
            | MIG_GET_PARTITIONABLE_ENGINES
            | MIG_GET_MEMORY_RANGES
            | MIG_GET_MEMORY_CONFIG
            | MIG_GET_MEMORY_PARTITION_TABLE
            | MIG_GET_COMPUTE_PROFILES
            | MIG_GET_GPU_PROFILES
                if !state.supports_mig() =>
            {
                NV_ERR_NOT_SUPPORTED
            }
            MIG_SET_PARTITIONABLE_MEMORY => {
                let size = double_word(request_params, 0);
                let start = double_word(request_params, 8);
                if size < MIG_VMMU_SEGMENT_SIZE
                    || start
                        .checked_add(size)
                        .is_none_or(|end| end > state.model.usable_framebuffer_bytes())
                {
                    NV_ERR_INVALID_ARGUMENT
                } else {
                    NV_OK
                }
            }
            MIG_GET_MEMORY_RANGES if state.mig.memory.1 < MIG_VMMU_SEGMENT_SIZE - 1 => {
                NV_ERR_INVALID_STATE
            }
            MIG_SET_PARTITIONING_MODE => match word(request_params, 0) {
                0 if state.mig.gpu_instance.is_some() => NV_ERR_STATE_IN_USE,
                0 | 2 => {
                    state.mig.enabled = word(request_params, 0) == 2;
                    NV_OK
                }
                _ => NV_ERR_INVALID_ARGUMENT,
            },
            MIG_SET_GPU_INSTANCE => {
                let count = word(request_params, 0);
                let id = word(request_params, 8);
                let flags = word(request_params, 28);
                let valid = request_params[32];
                match (
                    state.mig.enabled,
                    count,
                    id,
                    flags & !(1 << 31),
                    valid,
                    state.mig.gpu_instance,
                ) {
                    (false, ..) => NV_ERR_INVALID_STATE,
                    (true, 1, 0 | u32::MAX, 0, 1, None) => match state.next_mig_instance_uuid() {
                        Ok(uuid) => {
                            state.mig.gpu_instance = Some(uuid);
                            mig_response_uuid = Some(uuid);
                            NV_OK
                        }
                        Err(status) => status,
                    },
                    (true, 1, 0, _, 0, Some(_)) if state.mig.compute_instance.is_none() => {
                        state.mig.gpu_instance = None;
                        NV_OK
                    }
                    (true, 1, 0, _, 0, Some(_)) => NV_ERR_STATE_IN_USE,
                    _ => NV_ERR_INVALID_ARGUMENT,
                }
            }
            MIG_EXPORT_GPU_INSTANCE => {
                if word(request_params, 0) == 0 && state.mig.gpu_instance.is_some() {
                    NV_OK
                } else {
                    NV_ERR_INVALID_ARGUMENT
                }
            }
            MIG_IMPORT_GPU_INSTANCE => {
                if !state.mig.enabled || state.mig.gpu_instance.is_some() {
                    NV_ERR_INVALID_STATE
                } else if word(request_params, 0) != 0
                    || request_params[4..20] != [0; 16]
                    || word(request_params, 60) != 1
                    || word(request_params, 64) != 1
                    || word(request_params, 68) != 0
                    || word(request_params, 72) != MIG_VEID_COUNT
                {
                    NV_ERR_INVALID_ARGUMENT
                } else {
                    match state.next_mig_instance_uuid() {
                        Ok(uuid) => {
                            state.mig.gpu_instance = Some(uuid);
                            mig_response_uuid = Some(uuid);
                            NV_OK
                        }
                        Err(status) => status,
                    }
                }
            }
            GPU_GET_VMMU_SEGMENT_SIZE if state.supports_mig() => NV_OK,
            DISPLAY_GET_IP_VERSION | GPU_GET_VMMU_SEGMENT_SIZE | GET_OEM_BOARD_INFO => {
                NV_ERR_NOT_SUPPORTED
            }
            _ if nvlink_size.is_some() => nvlink::status(
                command,
                request_params,
                state.fabric_endpoint.as_ref(),
                &state.nvlink,
            ),
            NVLINK_ENABLE_COMPUTE_PEER if state.fabric_endpoint.is_some() => {
                state.compute_peer_enabled = true;
                NV_OK
            }
            NVLINK_ENABLE_COMPUTE_PEER => NV_ERR_NOT_SUPPORTED,
            SYNC_FABRIC_PROBE_INFO if state.r620 => {
                if request_params[0] > 2 {
                    NV_ERR_INVALID_ARGUMENT
                } else if state.fabric_endpoint.is_none()
                    || double_word(request_params, 8) != 0
                    || double_word(request_params, 16) != 0
                {
                    // The model runs the configured topology at full bandwidth.
                    NV_ERR_NOT_SUPPORTED
                } else {
                    NV_OK
                }
            }
            START_FABRIC_PROBE if state.fabric_endpoint.is_none() => NV_ERR_NOT_SUPPORTED,
            START_FABRIC_PROBE
                if request_params[0] > 4
                    || request_params[1] != 0
                    || (state.r620 && request_params[2] != 0) =>
            {
                NV_ERR_INVALID_ARGUMENT
            }
            START_FABRIC_PROBE => {
                state.probe_stopped = false;
                state.probe_to_start = Some(request_params[0]);
                NV_OK
            }
            STOP_FABRIC_PROBE => {
                state.probe_to_start = None;
                state.probe_stopped = true;
                NV_OK
            }
            NVLINK_INBAND_SEND_DATA => state.prepare_inband_send(request_params),
            GET_FABRIC_PROBE_INFO => NV_OK,
            FLA_BIND_INSTANCE_BLOCK => state.bind_fla(request_params, dma),
            NVLINK_FABRIC_ADDRESS => state.program_fabric_address(request_params),
            FIFO_GET_DEVICE_INFO_TABLE => fifo_device_info_status(word(request_params, 0)),
            CE_GET_PCE_MASK | CE_GET_PHYSICAL_CAPS
                if word(request_params, 0) != COPY_ENGINE_TYPE
                    && !(state.model.has_compute_channels()
                        && word(request_params, 0) == copy_channel::GRAPHICS_COPY_ENGINE_TYPE) =>
            {
                NV_ERR_INVALID_ARGUMENT
            }
            CE_GET_LCE_SHIM_INFO if !(9..17).contains(&word(request_params, 0)) => {
                NV_ERR_INVALID_ARGUMENT
            }
            CE_GET_HUB_PCE_MASK if word(request_params, CE_HUB_SHIM) != 0 => {
                NV_ERR_INVALID_ARGUMENT
            }
            CE_GET_PCE_CONFIG if !matches!(word(request_params, 0), 1..=9) => {
                NV_ERR_INVALID_ARGUMENT
            }
            MIG_CE_GET_PCE_CONFIG | MIG_CE_UPDATE_PCE_MAPPINGS
                if state.mig.gpu_instance.is_none() =>
            {
                NV_ERR_INVALID_STATE
            }
            MIG_CE_UPDATE_PCE_MAPPINGS
                if !matches!(word(request_params, 0), 4 | 15) || word(request_params, 260) != 0 =>
            {
                NV_ERR_INVALID_ARGUMENT
            }
            CE_UPDATE_PCE_LCE_MAPPINGS => {
                ce_mapping_status(request_params, state.model, state.r620)
            }
            FIFO_GET_NUM_CHANNELS
                if !matches!(
                    word(request_params, 0),
                    GRAPHICS_RUNLIST_ID | COPY_RUNLIST_ID
                ) =>
            {
                NV_ERR_INVALID_ARGUMENT
            }
            BUS_GET_INFO_V2 => bus_info_status(request_params),
            INIT_USER_SHARED_DATA => user_shared_data_status(request_params, dma),
            GMMU_REGISTER_FAULT_BUFFER => {
                let page = double_word(request_params, GMMU_FAULT_PAGE_OFFSET);
                // CPU-RM allocates the single page advertised by GMMU_GET_STATIC_INFO.
                if word(request_params, 8) != PAGE as u32 || !page.is_multiple_of(PAGE as u64) {
                    NV_ERR_INVALID_ARGUMENT
                } else if dma.check_write(page, PAGE).is_err() {
                    NV_ERR_INVALID_ADDRESS
                } else if state
                    .replayable_fault_page
                    .is_some_and(|registered| registered != page)
                {
                    NV_ERR_INVALID_STATE
                } else {
                    state.replayable_fault_page = Some(page);
                    NV_OK
                }
            }
            GMMU_UNREGISTER_FAULT_BUFFER => {
                state.replayable_fault_page = None;
                NV_OK
            }
            GMMU_REGISTER_SHADOW_FAULT_BUFFER => {
                let queue = double_word(request_params, 0);
                let page = double_word(request_params, GMMU_FAULT_PAGE_OFFSET);
                let index = word(request_params, GMMU_SHADOW_FAULT_BUFFER_TYPE) as usize;
                match state.shadow_fault_buffers.get_mut(index) {
                    Some(_)
                        if word(request_params, 8) != PAGE as u32
                            || word(request_params, 12) != 0
                            || double_word(
                                request_params,
                                GMMU_SHADOW_FAULT_BUFFER_SHARED_MEMORY,
                            ) != 0
                            || !page.is_multiple_of(PAGE as u64) =>
                    {
                        NV_ERR_INVALID_ARGUMENT
                    }
                    Some(_)
                        if dma.check_write(queue, PAGE).is_err()
                            || dma.check_write(page, PAGE).is_err() =>
                    {
                        NV_ERR_INVALID_ADDRESS
                    }
                    Some(slot) if slot.is_none_or(|registered| registered == (queue, page)) => {
                        *slot = Some((queue, page));
                        NV_OK
                    }
                    Some(_) => NV_ERR_INVALID_STATE,
                    None => NV_ERR_INVALID_ARGUMENT,
                }
            }
            GMMU_UNREGISTER_SHADOW_FAULT_BUFFER => {
                if let Some(slot) = state
                    .shadow_fault_buffers
                    .get_mut(word(request_params, 0) as usize)
                {
                    *slot = None;
                    NV_OK
                } else {
                    NV_ERR_INVALID_ARGUMENT
                }
            }
            CCU_MAP => ccu_map_status(request_params, &mut state.ccu_buffer, dma),
            CCU_UNMAP => match request_params {
                [1, 0 | 1] => {
                    state.ccu_buffer = None;
                    NV_OK
                }
                // Unmapping the absent MIG counter buffer is idempotent.
                [0, 0 | 1] => NV_OK,
                _ => NV_ERR_INVALID_ARGUMENT,
            },
            GR_GET_FECS_TRACE_HW_ENABLE
                if word(request_params, 0) != 0 || double_word(request_params, 8) != 0 =>
            {
                NV_ERR_INVALID_ARGUMENT
            }
            GMMU_COPY_RESERVED_GLOBAL_VA => {
                match GlobalDirectory::from_params(request_params, dma, state.model) {
                    Ok(directory)
                        if state
                            .global_directory
                            .is_none_or(|current| current == directory) =>
                    {
                        state.global_directory = Some(directory);
                        NV_OK
                    }
                    Ok(_) => NV_ERR_INVALID_ARGUMENT,
                    Err(status) => status,
                }
            }
            MEMSYS_L2_INVALIDATE_EVICT
                if word(request_params, 0) & !L2_INVALIDATE_EVICT_FLAGS != 0 =>
            {
                NV_ERR_INVALID_ARGUMENT
            }
            // The fixture can keep polling off but has no periodic data source.
            USER_SHARED_DATA_SET_DATA_POLL if double_word(request_params, 0) != 0 => {
                NV_ERR_NOT_SUPPORTED
            }
            _ => NV_OK,
        }
    };
    if status != NV_OK {
        let sequence = word(&rpc.data, RPC_SEQUENCE);
        log::debug!("GSP RM control {command:#010x}, sequence {sequence}, returned {status:#x}");
    }
    let mut body = vec![0; HEADER_SIZE + params_size];
    // Preserve the request's fields and leave the reserved word clear.
    body[..32].copy_from_slice(&header[..32]);
    put_word(&mut body, CONTROL_STATUS, status);
    if status == NV_OK {
        let params = &mut body[HEADER_SIZE..];
        match command {
            // The fixed software model exposes no optional performance mode.
            PERF_CLOCK_CAPABILITIES => {}
            CLK_DOMAIN_MASK => put_word(params, 4, CLOCK_DOMAINS),
            CLK_DOMAIN_SELECT => put_word(params, 0, CLOCK_DOMAINS),
            CLK_DOMAIN_DATA => {
                let count = word(request_params, CLK_DOMAIN_DATA_HEADER_SIZE - 4) as usize;
                params[..CLK_DOMAIN_DATA_HEADER_SIZE]
                    .copy_from_slice(&request_params[..CLK_DOMAIN_DATA_HEADER_SIZE]);
                for index in 0..count {
                    let offset = CLK_DOMAIN_DATA_HEADER_SIZE + index * CLOCK_DOMAIN_ENTRY_SIZE;
                    let domain = word(request_params, offset);
                    put_word(params, offset, domain);
                    put_word(params, offset + 4, domain);
                    put_word(params, offset + 12, 100);
                }
            }
            PERF_CLOCK_INFO => {
                // Preserve each domain ID. The rate fields stay zero because
                // the software GPU has no physical clock frequency.
                let count = word(request_params, PERF_CLOCK_INFO_HEADER_SIZE - 4) as usize;
                params[..PERF_CLOCK_INFO_HEADER_SIZE]
                    .copy_from_slice(&request_params[..PERF_CLOCK_INFO_HEADER_SIZE]);
                for index in 0..count {
                    let offset = PERF_CLOCK_INFO_HEADER_SIZE + index * CLOCK_DOMAIN_ENTRY_SIZE;
                    put_word(params, offset, word(request_params, offset));
                }
            }
            BINAPI_GET_LICENSABLE_FEATURES if state.r620 => {
                // R620's output record is zero when no vGPU features are licensed.
            }
            BINAPI_GET_LICENSABLE_FEATURES => {
                // Report the standalone PCI model's absence of vGPU features.
                params.copy_from_slice(request_params);
                params[0] = 0;
                put_word(params, BINAPI_FEATURE_COUNT, 0);
                params[BINAPI_HAS_FEATURE_INFO] = 0;
            }
            PERF_BOOST_SET => {
                // A fixed-performance software device has no clocks to raise.
                params.copy_from_slice(request_params);
            }
            GPU_GET_BRAND_CAPS => {
                // ctrl0080gpu.h defines Quadro, NVS, and Titan brand bits.
                // All currently implemented devices have distinct brands.
                put_word(params, 0, 0);
            }
            GPU_LEGACY_PEER_CAPS => {
                // CUDA combines this mask with the root client's P2P matrix.
                // The standalone endpoint contributes no extra peer capabilities.
            }
            GPU_LEGACY_FEATURE_QUERY => {
                // CUDA 580 reads the low bit of each indexed capability.
                // Neither optional capability is enabled on this model.
                let count = word(request_params, 0) as usize;
                put_word(params, 0, count as u32);
                for index in 0..count {
                    let offset = 4 + index * 8;
                    put_word(params, offset, word(request_params, offset));
                }
            }
            GSP_GET_FEATURES => {
                // The stock driver uses this bit to register the GPU with UVM.
                put_word(params, 0, u32::from(state.has_uvm()) * GSP_FEATURE_UVM);
                params[4..6].fill(1);
                const VERSION: &[u8] =
                    concat!(env!("CARGO_PKG_NAME"), " ", env!("CARGO_PKG_VERSION")).as_bytes();
                params[6..6 + VERSION.len()].copy_from_slice(VERSION);
            }
            VIDMEM_ACCESS_BIT_DUMP => {
                // An empty reservation has no access bits in any dump mode.
                put_word(params, 4, word(request_params, 4));
            }
            GPU_GET_INFO_V2 => {
                params.copy_from_slice(request_params);
                let count = word(params, 0) as usize;
                for entry in params[4..].chunks_exact_mut(8).take(count) {
                    if word(entry, 0) & GPU_INFO_FORWARD_TO_PHYSICAL != 0 {
                        // CUDA 580 consumes this GSP capability as a boolean.
                        put_word(entry, 4, 0);
                    }
                }
            }
            FB_GET_INFO_V2 => {
                params.copy_from_slice(request_params);
                let count = word(params, 0) as usize;
                for entry in params[4..].chunks_exact_mut(8).take(count) {
                    let value = fb_info_value(word(entry, 0)).unwrap();
                    put_word(entry, 4, value);
                }
            }
            CE_GET_PHYSICAL_CAPS => {
                let engine = word(request_params, 0);
                put_word(params, 0, engine);
                params[4] = if engine == copy_channel::GRAPHICS_COPY_ENGINE_TYPE {
                    CE_CAP_GRCE
                } else {
                    state.standalone_copy_capabilities()
                };
            }
            CE_GET_ALL_PHYSICAL_CAPS
                if root_client
                    .as_ref()
                    .is_some_and(|client| client.has_mig_subscription(state.mig.gpu_instance)) =>
            {
                let instance = copy_channel::mig_copy_engine_type(state.model)
                    - copy_channel::GRAPHICS_COPY_ENGINE_TYPE;
                params[instance as usize * 2] = state.standalone_copy_capabilities() & !CE_CAP_P2P;
                params[CE_CAPS_TABLE_SIZE..].copy_from_slice(&(1u64 << instance).to_le_bytes());
            }
            CE_GET_ALL_PHYSICAL_CAPS => {
                // Both entries are available, with CE0 sharing the graphics runlist.
                params[GRAPHICS_COPY_ENGINE_INSTANCE as usize * 2] = CE_CAP_GRCE;
                params[COPY_ENGINE_INSTANCE as usize * 2] = state.standalone_copy_capabilities();
                let present = u64::from(SCRUB_LCE_MASK | GRAPHICS_COPY_ENGINE_MASK);
                params[CE_CAPS_TABLE_SIZE..].copy_from_slice(&present.to_le_bytes());
            }
            BUS_GET_INFO_V2 => {
                params.copy_from_slice(request_params);
                let count = word(params, 0) as usize;
                for entry in params[4..].chunks_exact_mut(8).take(count) {
                    // Gen1 is the baseline for the model's unnegotiated link.
                    put_word(entry, 4, 0);
                }
            }
            BUS_GET_PCIE_SUPPORTED_GPU_ATOMICS => {
                // Each capability bit is clear for this PCI endpoint.
                params[..8].copy_from_slice(&request_params[..8]);
            }
            BUS_GET_C2C_INFO => {
                // The test attaches the GPU over PCIe, with no C2C links.
            }
            SYNC_FABRIC_PROBE_INFO if state.r620 => params.copy_from_slice(request_params),
            GET_CHIP_INFO => encode_chip_info(params, pci, state.model),
            GET_USER_REGISTER_ACCESS_MAP => encode_register_map(params),
            GET_DEVICE_INFO_TABLE => encode_device_info(params, state.model),
            FIFO_GET_DEVICE_INFO_TABLE => {
                encode_fifo_device_info(params, word(request_params, 0), state.model, state.r620);
            }
            FIFO_GET_NUM_CHANNELS => {
                let runlist_id = word(request_params, 0);
                put_word(params, 0, runlist_id);
                put_word(
                    params,
                    4,
                    copy_channel::channel_count(state.model, runlist_id),
                );
            }
            INTR_GET_KERNEL_TABLE => encode_kernel_interrupt_table(params),
            BUS_GET_PCI_BAR_INFO => encode_pci_bar_info(params, bar_offsets, state.model),
            GPU_GET_SMC_MODE => {
                let mode = if state.supports_mig() {
                    if state.mig.enabled {
                        1
                    } else {
                        2
                    }
                } else {
                    GPU_SMC_MODE_UNSUPPORTED
                };
                put_word(params, 0, mode);
            }
            CE_GET_FAULT_METHOD_BUFFER_SIZE => put_word(params, 0, CE_FAULT_METHOD_BUFFER_BYTES),
            GPU_PROMOTE_CONTEXT
            | GR_SET_CTXSW_PREEMPTION_MODE
            | CHANNEL_SCHEDULE
            | CHANNEL_STOP
            | GROUP_SCHEDULE
            | GROUP_PREEMPT
            | DEBUG_SET_EXCEPTION_MASK
            | DEBUG_CLEAR_ALL_SM_ERROR_STATES
            | DEVICE_DISABLE_PERF_CUDA_LIMIT
            | DEVICE_SET_PERF_CUDA_LIMIT
            | GMMU_REGISTER_FAULT_BUFFER
            | GMMU_UNREGISTER_FAULT_BUFFER
            | GMMU_REGISTER_SHADOW_FAULT_BUFFER
            | GMMU_UNREGISTER_SHADOW_FAULT_BUFFER
            | UVM_REGISTER_ACCESS_COUNTER_BUFFER
            | UVM_UNREGISTER_ACCESS_COUNTER_BUFFER
            | MC_SERVICE_INTERRUPTS => params.copy_from_slice(request_params),
            GROUP_SET_TIMESLICE | GROUP_GET_TIMESLICE => {
                params.copy_from_slice(&group_timeslice.to_le_bytes());
            }
            CHANNEL_WORK_SUBMIT_TOKEN => {
                let channel = root_client
                    .as_mut()
                    .unwrap()
                    .channel_mut(word(header, 4))
                    .unwrap();
                put_word(params, 0, channel.token());
            }
            CE_GET_LCE_SHIM_INFO => {
                let engine = word(request_params, 0);
                put_word(params, 0, engine);
                put_word(params, 8, engine - copy_channel::GRAPHICS_COPY_ENGINE_TYPE);
            }
            CE_GET_PCE_MASK => {
                let engine = word(request_params, 0);
                put_word(params, 0, engine);
                put_word(
                    params,
                    4,
                    match engine {
                        COPY_ENGINE_TYPE => SCRUB_PCE_MASK,
                        copy_channel::GRAPHICS_COPY_ENGINE_TYPE => GRAPHICS_COPY_PCE_MASK,
                        _ => 0,
                    },
                );
            }
            CE_UPDATE_CLASS_DB => {
                let engine_mask = match state.model {
                    Model::Gb100 | Model::Gb110 | Model::Gb202(_) | Model::Gr100 => {
                        BLACKWELL_COPY_ENGINE_MASK
                    }
                    Model::Gh100(_) => (1 << 10) - 1,
                };
                let enabled = if state.model.has_compute_channels() {
                    SCRUB_LCE_MASK | GRAPHICS_COPY_ENGINE_MASK
                } else {
                    SCRUB_LCE_MASK
                };
                put_word(params, 0, engine_mask & !enabled);
            }
            CE_GET_HUB_PCE_MASK => {
                match state.model {
                    Model::Gb100 | Model::Gb110 | Model::Gb202(_) | Model::Gr100 => {
                        put_word(params, 0, SCRUB_PCE_MASK);
                        put_word(params, 128, SCRUB_PCE_MASK);
                    }
                    Model::Gh100(_) => {
                        // Hopper's default async mapping assigns the first
                        // NVLink hub (index 2) to CE4 without a linked peer.
                        put_word(params, 2 * size_of::<u32>(), SCRUB_PCE_MASK);
                    }
                }
            }
            MIG_CE_GET_PCE_CONFIG => {
                params[..8].copy_from_slice(&request_params[..8]);
                let mask = word(request_params, 0);
                let count = word(request_params, 4);
                if mask & SCRUB_LCE_MASK != 0 && count != 0 {
                    for (offset, value) in
                        [(8, SCRUB_PCE_MASK), (12, 1), (16, SCRUB_LCE_MASK), (20, 1)]
                    {
                        put_word(params, offset, value);
                    }
                }
            }
            MIG_CE_UPDATE_PCE_MAPPINGS => params.copy_from_slice(request_params),
            CE_GET_PCE_CONFIG => {
                params[..8].copy_from_slice(&request_params[..8]);
                let engine_type = word(request_params, 0);
                if engine_type == SCRUB_LCE_TYPE
                    || (engine_type == NVLINK_PEER_LCE_TYPE && state.has_nvlink_copy_engine())
                {
                    // The one physical copy engine backs CE4 for framebuffer
                    // scrubbing during boot and for routed reads after NVLink setup.
                    put_word(params, 8, SCRUB_PCE_MASK.count_ones());
                    put_word(params, 12, SCRUB_LCE_MASK.count_ones());
                    put_word(params, 16, SCRUB_PCE_MASK);
                    put_word(params, 20, SCRUB_LCE_MASK);
                    put_word(params, 24, SCRUB_PCE_MASK.count_ones());
                    if state.r620 {
                        put_word(params, 28, 1); // NV2080_CTRL_CE_SHIM_PREFERENCE_SAME_SHIM.
                    }
                }
            }
            CE_UPDATE_PCE_LCE_MAPPINGS => {
                // The validated update retains the only PCE-to-LCE mapping.
                params.copy_from_slice(request_params);
            }
            CE_IS_DECOMP_LCE_ENABLED => {
                // This model's copy engine only supports clearing framebuffer
                // ranges. It has no decompression engine.
                put_word(params, 0, word(request_params, 0));
            }
            INIT_USER_SHARED_DATA => {
                params[0] = request_params[0];
                params[USER_SHARED_DATA_PHYS_ADDR..]
                    .copy_from_slice(&request_params[USER_SHARED_DATA_PHYS_ADDR..]);
            }
            USER_SHARED_DATA_SET_DATA_POLL => {
                params[..USER_SHARED_DATA_POLL_FIELDS_SIZE]
                    .copy_from_slice(&request_params[..USER_SHARED_DATA_POLL_FIELDS_SIZE]);
            }
            MASTER_GET_VIRTUAL_FUNCTION_ERROR_CONT_INTR_MASK => {
                put_word(params, 4, NVLINK_UNCONTAINED_ERROR_MASK);
            }
            EVENT_SET_NOTIFICATION => {
                // The control updates the action. Preserve the named ABI fields
                // and keep padding clear, since no initial event is generated.
                params[..NOTIFICATION_STATE_END]
                    .copy_from_slice(&request_params[..NOTIFICATION_STATE_END]);
                params[NOTIFICATION_INFO32..NOTIFICATION_INFO_END]
                    .copy_from_slice(&request_params[NOTIFICATION_INFO32..NOTIFICATION_INFO_END]);
            }
            GMMU_GET_STATIC_INFO => {
                // Reserve one page per ring. This gives CPU-RM positive backing
                // storage with no confidential-compute shadow metadata.
                put_word(params, 0, PAGE as u32);
                put_word(params, NON_REPLAYABLE_FAULT_BUFFER_SIZE, PAGE as u32);
            }
            MEMSYS_L2_INVALIDATE_EVICT => {
                // BAR2 walks the current page tables and writes backing storage
                // directly, so there are no stale L2 lines to evict.
                params.copy_from_slice(request_params);
            }
            BUS_FLUSH_WITH_SYSMEMBAR => {
                // Framebuffer writes go straight to backing memory. The IPC
                // handler completes each write before processing this barrier.
            }
            PERF_GPU_BOOST_SYNC_GET_INFO => {
                // The single-GPU fixture has no SLI boost synchronization.
            }
            GR_GET_FECS_TRACE_HW_ENABLE => {
                // Context-switch trace hardware is disabled for the default engine.
            }
            CCU_GET_SAMPLE_INFO => put_word(params, 0, CCU_SAMPLE_SIZE),
            CCU_MAP
            | CCU_UNMAP
            | LOG_OOB_XID
            | GMMU_COPY_RESERVED_GLOBAL_VA
            | VASPACE_COPY_RESERVED_PDES
            | GROUP_PROMOTE_FAULT_METHOD_BUFFERS => {
                params.copy_from_slice(request_params);
            }
            MEMSYS_GET_STATIC_CONFIG => {
                // The BAR1-backed framebuffer has no compression backing or
                // physical DRAM and L2 cache configuration to advertise.
                params[MEMSYS_DISABLE_COMPBIT_BACKING] = 1;
                params[MEMSYS_DISABLE_POST_L2_COMPRESSION] = 1;
            }
            CONF_COMPUTE_GET_STATIC_INFO => {
                // No protected memory is accessible through BAR1 or PCIe.
            }
            BIF_GET_STATIC_INFO => {
                // The single-function fixture has no Gen4 capability, C2C link,
                // or GCX PMU configuration-space restore.
            }
            GET_CONSTRUCTED_FALCON_INFO => {
                // No constructed Falcon engines are exposed to CPU-RM.
            }
            GRMGR_GET_GR_FS_INFO => {
                params.copy_from_slice(request_params);
                let count = (word(params, 0) & 0xffff) as usize;
                for query in params[8..].chunks_exact_mut(GR_FS_QUERY_SIZE).take(count) {
                    // The compute model has one GPC on chiplet zero.
                    let status = match (word(query, 0) & 0xffff, word(query, 8)) {
                        (GR_FS_QUERY_GPC_COUNT, _) => {
                            put_word(query, 8, 1);
                            NV_OK
                        }
                        (GR_FS_QUERY_CHIPLET_GPC_MAP, 0) => {
                            put_word(query, 12, 0);
                            NV_OK
                        }
                        (GR_FS_QUERY_TPC_MASK, 0) => {
                            put_word(query, 12, (1u32 << tpcs_per_gpc(state.model)) - 1);
                            NV_OK
                        }
                        (GR_FS_QUERY_CHIPLET_GPC_MAP | GR_FS_QUERY_TPC_MASK, _) => {
                            NV_ERR_INVALID_ARGUMENT
                        }
                        _ => NV_ERR_NOT_SUPPORTED,
                    };
                    put_word(query, 4, status);
                }
            }
            MIG_CHECK_CTS_ID
            | MIG_SET_PARTITIONABLE_MEMORY
            | MIG_GET_MEMORY_RANGES
            | MIG_GET_MEMORY_CONFIG
            | MIG_GET_MEMORY_PARTITION_TABLE
            | MIG_SET_PARTITIONING_MODE
            | MIG_CREATE_COMPUTE_INSTANCE
            | MIG_GET_COMPUTE_INSTANCE
            | MIG_DELETE_COMPUTE_INSTANCE
            | MIG_GET_COMPUTE_IDS
            | MIG_EXPORT_COMPUTE_INSTANCE
            | MIG_IMPORT_COMPUTE_INSTANCE
            | MIG_GET_CAPACITY
            | MIG_COMPUTE_CAPACITY
            | MIG_SET_GPU_INSTANCE
            | MIG_GET_GPU_INSTANCES
            | MIG_EXPORT_GPU_INSTANCE
            | MIG_IMPORT_GPU_INSTANCE
            | MIG_GET_PARTITIONABLE_ENGINES
            | MIG_GET_COMPUTE_PROFILES
            | MIG_GET_GPU_PROFILES => {
                mig::encode(state, command, request_params, params, mig_response_uuid);
            }
            GPU_GET_VMMU_SEGMENT_SIZE => {
                params.copy_from_slice(&MIG_VMMU_SEGMENT_SIZE.to_le_bytes())
            }
            GRMGR_GET_SKYLINE_INFO if state.supports_mig() => {
                let singleton = if state.r620 { 64 } else { 12 };
                for offset in [singleton, singleton + 4, params.len() - 4] {
                    put_word(params, offset, 1);
                }
            }
            // The driver also queries skyline information when MIG is unavailable.
            GRMGR_GET_SKYLINE_INFO => {}
            GR_GET_SM_ISSUE_RATE_MODIFIER => {
                // Each zero field selects the base rate without a throttle.
            }
            GR_GET_FLOORSWEEPING_MASKS if state.model.has_compute_channels() => {
                // Only GPC zero is enabled; its TPC mask matches the SM order.
                let tpc_counts = if state.r620 {
                    GR_TPC_MASKS + R620_GR_STATIC_MAX_GPCS * size_of::<u32>()
                } else {
                    GR_TPC_COUNTS
                };
                let physical_gpc_mask = 2 * tpc_counts - GR_TPC_MASKS;
                put_word(params, 0, 1);
                put_word(
                    params,
                    GR_TPC_MASKS,
                    (1u32 << tpcs_per_gpc(state.model)) - 1,
                );
                put_word(params, tpc_counts, u32::from(tpcs_per_gpc(state.model)));
                put_word(params, physical_gpc_mask, 1);
            }
            GR_GET_CONTEXT_BUFFERS_INFO if state.model.has_compute_channels() => {
                // Externally managed UVM contexts also preallocate the
                // performance-monitor context-switch buffer.
                for index in [GR_CONTEXT_MAIN, GR_CONTEXT_PATCH]
                    .into_iter()
                    .chain(state.has_uvm().then_some(GR_CONTEXT_PM))
                {
                    let offset = index * GR_CONTEXT_BUFFER_RECORD_SIZE;
                    put_word(params, offset, PAGE as u32);
                    put_word(params, offset + 4, PAGE as u32);
                }
            }
            GR_GET_GLOBAL_SM_ORDER if state.model.has_compute_channels() => {
                // Enumerate each complete TPC on GPC zero. Stock CUDA derives
                // its usable SM count from these records and their count.
                let (record_size, count_offset) = if state.r620 {
                    (20, 512 * 20)
                } else {
                    (GR_STATIC_SM_RECORD_SIZE, GR_STATIC_SM_COUNT_OFFSET)
                };
                let tpcs = tpcs_per_gpc(state.model);
                for tpc in 0..tpcs {
                    for sm in 0..SMS_PER_TPC {
                        let record = usize::from(tpc * SMS_PER_TPC + sm) * record_size;
                        // R620 inserts virtualDpcId before migratableTpcId;
                        // both versions end with virtualTpcId.
                        for offset in [
                            GR_STATIC_LOCAL_TPC_ID,
                            GR_STATIC_GLOBAL_TPC_ID,
                            record_size - 8,
                            record_size - 2,
                        ] {
                            params[record + offset..record + offset + 2]
                                .copy_from_slice(&tpc.to_le_bytes());
                        }
                        params[record + GR_STATIC_LOCAL_SM_ID..record + GR_STATIC_LOCAL_SM_ID + 2]
                            .copy_from_slice(&sm.to_le_bytes());
                    }
                }
                let counts = &mut params[count_offset..][..4];
                counts[..2].copy_from_slice(&(tpcs * SMS_PER_TPC).to_le_bytes());
                counts[2..].copy_from_slice(&tpcs.to_le_bytes());
            }
            GR_GET_INFO => {
                // The primary graphics record identifies each information slot.
                let entries = if state.r620 {
                    R620_GR_STATIC_INFO_ENTRIES
                } else {
                    58
                };
                for (index, entry) in params[..entries * 8].chunks_exact_mut(8).enumerate() {
                    put_word(entry, 0, index as u32);
                }
                if let Some((major, minor)) = state.model.compute_capability() {
                    // GB202 reports 1536 resident threads per SM to CUDA (48 warps).
                    // A one-warp limit rejects even the released 8-block,
                    // 64-thread cooperative launch before it reaches the emulator.
                    let max_warps_per_sm = if matches!(state.model, Model::Gb202(_)) {
                        48
                    } else {
                        1
                    };
                    for (index, value) in [
                        (GR_INFO_SM_VERSION, u32::from(major) << 8 | u32::from(minor)),
                        (GR_INFO_MAX_WARPS_PER_SM, max_warps_per_sm),
                        (GR_INFO_MAX_THREADS_PER_WARP, 32),
                        (GR_INFO_NUM_GPCS, 1),
                        (
                            GR_INFO_NUM_TPC_PER_GPC,
                            u32::from(tpcs_per_gpc(state.model)),
                        ),
                        (GR_INFO_NUM_SM_PER_TPC, u32::from(SMS_PER_TPC)),
                    ] {
                        put_word(params, index * 8 + 4, value);
                    }
                }
                if state.supports_mig() {
                    for (index, value) in [
                        (GR_INFO_MAX_MIG_ENGINES, 1),
                        (GR_INFO_MAX_PARTITIONABLE_GPCS, 1),
                        (GR_INFO_MIN_SUBCONTEXTS_PER_MIG_ENGINE, MIG_VEID_COUNT),
                    ] {
                        put_word(params, index * 8 + 4, value);
                    }
                }
                // CPU-RM obtains the FIFO's subcontext capacity from GR info.
                // The scrubber's legacy channel uses sync and async subcontexts.
                put_word(
                    params,
                    GR_INFO_MAX_SUBCONTEXT_COUNT * 8 + 4,
                    SUBCONTEXT_COUNT as u32,
                );
            }
            START_FABRIC_PROBE
            | SYNC_EXTERNAL_FABRIC_MANAGEMENT
            | FLA_BIND_INSTANCE_BLOCK
            | NVLINK_INBAND_SEND_DATA => params.copy_from_slice(request_params),
            NVLINK_FABRIC_ADDRESS => {
                params[0] = request_params[0];
                params[8..16]
                    .copy_from_slice(&state.fabric_address.unwrap_or(u64::MAX).to_le_bytes());
            }
            // The model does not expose an FBHUB access-counter buffer.
            UVM_GET_ACCESS_COUNTER_BUFFER_ENABLED => {}
            GET_FABRIC_PROBE_INFO => params.copy_from_slice(&state.probe_count.to_le_bytes()),
            STOP_FABRIC_PROBE => {}
            NVLINK_ENABLE_COMPUTE_PEER => {}
            GET_PCIE_P2P_CAPS => {
                // No PCIe peer reads or writes on these root ports.
                params[..3].copy_from_slice(&[0, 5, 5]); // P2P_CAPS_STATUS_NOT_SUPPORTED.
            }
            _ if nvlink_size.is_some() => nvlink::encode(
                command,
                request_params,
                params,
                state.fabric_endpoint.as_ref().unwrap(),
                &mut state.nvlink,
            ),
            _ if graphics_query.is_some() => {
                // These output-only records describe disabled capabilities and
                // empty topology, context-buffer, or trace-record data.
            }
            _ => unreachable!(),
        }
    }
    Some((rpc.reply(&body, NV_OK, status_sequence), status))
}

fn graphics_static_query(command: u32, model: Model, r620: bool) -> Option<(usize, u32)> {
    // NVIDIA 580.196.07 NV2080_CTRL_INTERNAL_STATIC_KGR_* parameter sizes.
    // CPU-RM accepts NV_ERR_NOT_SUPPORTED for the optional properties.
    let query = match command {
        0x2080_0a1f => (184, NV_OK), // caps
        GR_GET_INFO if r620 => (4032, NV_OK),
        GR_GET_INFO => (3712, NV_OK),
        GR_GET_FLOORSWEEPING_MASKS if r620 => (11392, NV_OK),
        GR_GET_FLOORSWEEPING_MASKS => (3008, NV_OK),
        GR_GET_GLOBAL_SM_ORDER if r620 => (super::msgq::GR_GLOBAL_SM_ORDER_BYTES, NV_OK),
        GR_GET_GLOBAL_SM_ORDER => (34592, NV_OK),
        0x2080_0a30 if r620 => (2048, NV_ERR_NOT_SUPPORTED),
        0x2080_0a30 => (512, NV_ERR_NOT_SUPPORTED), // PPC masks
        0x2080_0a2c => (320, NV_OK),                // ZCULL info
        0x2080_0a2e => (96, NV_OK),                 // ROP info
        GR_GET_SM_ISSUE_RATE_MODIFIER => (
            72,
            if model.has_compute_channels() {
                NV_OK
            } else {
                NV_ERR_NOT_SUPPORTED
            },
        ),
        0x2080_0b03 => (16352, NV_ERR_NOT_SUPPORTED), // SM issue rate modifier V2
        0x2080_0b05 => (16352, NV_ERR_NOT_SUPPORTED), // SM issue throttle control
        0x2080_0a3d => (32, NV_OK),                   // FECS record size
        0x2080_0a3f => (256, NV_ERR_NOT_SUPPORTED),   // FECS trace defines
        0x2080_0a48 => (8, NV_OK),                    // PDB properties
        GR_GET_CONTEXT_BUFFERS_INFO => (1664, NV_OK), // context buffer sizes and alignments
        _ => return None,
    };
    Some(query)
}

fn fb_info_value(index: u32) -> Option<u32> {
    match index {
        // One framebuffer aperture is backed by host memory.
        FB_INFO_FBP_COUNT | FB_INFO_FBP_MASK => Some(1),
        FB_INFO_BUS_WIDTH
        | FB_INFO_RAM_TYPE
        | FB_INFO_L2_CACHE_SIZE
        | FB_INFO_LTC_COUNT
        | FB_INFO_LTS_COUNT => Some(0),
        _ => {
            log::debug!("Unrecognized framebuffer information index {index:#x}");
            None
        }
    }
}

fn bus_info_status(params: &[u8]) -> u32 {
    let count = word(params, 0) as usize;
    if !(1..=BUS_INFO_ENTRIES).contains(&count) {
        return NV_ERR_INVALID_ARGUMENT;
    }
    if params[4..]
        .chunks_exact(8)
        .take(count)
        .any(|entry| word(entry, 0) != BUS_INFO_PCIE_GEN)
    {
        return NV_ERR_NOT_SUPPORTED;
    }
    NV_OK
}

fn gpu_info_status(params: &[u8]) -> u32 {
    let count = word(params, 0) as usize;
    let table_entries = (params.len() - 4) / 8;
    if !(1..=table_entries).contains(&count) {
        return NV_ERR_INVALID_ARGUMENT;
    }
    for entry in params[4..].chunks_exact(8).take(count) {
        let index = word(entry, 0);
        if (index & !GPU_INFO_FORWARD_TO_PHYSICAL) as usize >= table_entries {
            return NV_ERR_INVALID_ARGUMENT;
        }
        if index & GPU_INFO_FORWARD_TO_PHYSICAL != 0 && index != GPU_INFO_FORWARD_TO_PHYSICAL | 0x11
        {
            return NV_ERR_NOT_SUPPORTED;
        }
    }
    NV_OK
}

fn ce_mapping_status(params: &[u8], model: Model, r620: bool) -> u32 {
    let extra = if r620 { R620_CE_MAPPING_EXTRA } else { 0 };
    if word(params, CE_MAPPING_SHIM + extra) != 0 {
        return NV_ERR_INVALID_ARGUMENT;
    }
    let expose_mask = match model {
        Model::Gb100 | Model::Gb110 | Model::Gb202(_) | Model::Gr100 => SCRUB_LCE_MASK,
        // Hopper's topology calculation includes the four GR-related LCEs.
        // The class database still only enables the simulated async CE4.
        Model::Gh100(_) => (1 << (COPY_ENGINE_INSTANCE + 1)) - 1,
    };
    match params[CE_MAPPING_FLAGS + extra] {
        0 => NV_OK,
        // CPU-RM uses this flag for its local topology update even without
        // NVLink. Only the PCE0 route to the fixture's CE4 can be applied.
        1 if word(params, 0) == COPY_ENGINE_INSTANCE
            && word(params, CE_MAPPING_EXPOSE_MASK + extra) == expose_mask =>
        {
            NV_OK
        }
        _ => NV_ERR_INVALID_ARGUMENT,
    }
}

fn ccu_map_status(params: &[u8], buffer: &mut Option<u64>, dma: &DmaMappings) -> u32 {
    let address = double_word(params, 0);
    if word(params, 8) != CCU_DEVICE_SHARED_SIZE
        || word(params, 12) != CCU_COUNTER_BLOCK_SIZE
        || params[CCU_MAP_ENTRY_SIZE..].iter().any(|&byte| byte != 0)
        || buffer.is_some_and(|current| current != address)
    {
        return NV_ERR_INVALID_ARGUMENT;
    }
    if address == 0
        || !address.is_multiple_of(PAGE as u64)
        || dma
            .check_write(address, CCU_DEVICE_SHARED_SIZE as usize)
            .is_err()
    {
        return NV_ERR_INVALID_ADDRESS;
    }

    // CPU-RM initializes this buffer. No counters are generated by the fixture.
    *buffer = Some(address);
    NV_OK
}

fn user_shared_data_status(params: &[u8], dma: &DmaMappings) -> u32 {
    let address = double_word(params, USER_SHARED_DATA_PHYS_ADDR);
    match params[0] {
        0 if address == 0 => NV_OK,
        1 if address != 0
            && address.is_multiple_of(USER_SHARED_DATA_ALIGNMENT)
            && dma.check_write(address, USER_SHARED_DATA_SIZE).is_ok() =>
        {
            // CPU-RM already zeroed the data. The fixture produces no telemetry
            // and holds no mapping beyond this validation.
            NV_OK
        }
        1 => NV_ERR_INVALID_ADDRESS,
        _ => NV_ERR_INVALID_ARGUMENT,
    }
}

fn encode_chip_info(params: &mut [u8], pci: PciIdentity, model: Model) {
    put_word(params, PCI_DEVICE, pci.device_vendor_id());
    let subsystem = (u32::from(model.subsystem_id(pci)) << 16) | u32::from(pci.vendor);
    put_word(params, PCI_SUBSYSTEM, subsystem);
    put_word(params, PCI_REVISION, u32::from(PCI_REVISION_ID));
    // Physical RM uses all ones to mark each unavailable register group.
    params[REGISTER_BASES..].fill(0xff);
    put_word(
        params,
        REGISTER_BASES + USERMODE_REGISTER_BASE_INDEX * size_of::<u32>(),
        USERMODE_REGISTER_BASE,
    );
}

fn encode_register_map(params: &mut [u8]) {
    // The model exposes no registers through the user-mode RM interface.
    put_word(params, 0, BITMAP_SIZE);
    put_word(params, 4, COMPRESSED_REGISTER_MAP.len() as u32);
    params[8..8 + COMPRESSED_REGISTER_MAP.len()].copy_from_slice(COMPRESSED_REGISTER_MAP);
}

fn encode_device_info(params: &mut [u8], model: Model) {
    put_word(params, 0, 1); // numEntries
    put_word(params, 4, model.copy_engine_fault_id(COPY_ENGINE_INSTANCE)); // faultId
    put_word(params, 8, COPY_ENGINE_INSTANCE); // instanceId
    put_word(params, 12, LOGICAL_COPY_ENGINE_TYPE); // typeEnum
    put_word(params, 24, 1); // isEngine
    put_word(params, 32, COPY_RUNLIST_PRI_BASE); // runlistPriBase
}

fn fifo_device_info_status(base_index: u32) -> u32 {
    if base_index >= FIFO_MAX_DEVICES || !base_index.is_multiple_of(FIFO_DEVICES_PER_PAGE) {
        return NV_ERR_INVALID_ARGUMENT;
    }
    NV_OK
}

fn encode_fifo_device_info(params: &mut [u8], base_index: u32, model: Model, r620: bool) {
    put_word(params, 0, base_index);
    if base_index != 0 {
        return;
    }

    // Keep entries for the paired GR and CE adjacent. The asynchronous
    // scrubber has its own runlist. CPU-RM expects software at the end.
    let graphics = (
        GRAPHICS_ENGINE_DESCRIPTOR,
        GRAPHICS_ENGINE_TYPE,
        GRAPHICS_ENGINE_INDEX,
        GRAPHICS_RUNLIST_ID,
        b"GR",
    );
    let graphics_copy = (
        COPY_ENGINE_DESCRIPTOR & !COPY_ENGINE_INSTANCE,
        copy_channel::GRAPHICS_COPY_ENGINE_TYPE,
        15 + GRAPHICS_COPY_ENGINE_INSTANCE,
        GRAPHICS_RUNLIST_ID,
        b"CE",
    );
    let scrub = (
        COPY_ENGINE_DESCRIPTOR,
        COPY_ENGINE_TYPE,
        COPY_ENGINE_INDEX,
        COPY_RUNLIST_ID,
        b"CE",
    );
    let software = (
        SOFTWARE_ENGINE_DESCRIPTOR,
        SOFTWARE_ENGINE_TYPE,
        0,
        0,
        b"SW",
    );
    let paired = model.has_compute_channels();
    let engines = [
        Some(graphics),
        paired.then_some(graphics_copy),
        Some(scrub),
        Some(software),
    ];
    put_word(params, 4, if paired { 4 } else { 3 });
    // R620 adds two engineData words ahead of the PBDMA fields.
    let added_engine_bytes = if r620 { 8 } else { 0 };
    let entries = params[12..].chunks_exact_mut(FIFO_DEVICE_ENTRY_SIZE + added_engine_bytes);
    for (entry, (descriptor, engine_type, engine_index, runlist, name)) in
        entries.zip(engines.into_iter().flatten())
    {
        put_word(entry, 0, descriptor);
        put_word(entry, 8, engine_type);
        put_word(entry, 12, runlist);
        put_word(entry, 32, engine_index);
        entry[84 + added_engine_bytes..86 + added_engine_bytes].copy_from_slice(name);
        match engine_type {
            COPY_ENGINE_TYPE => {
                put_word(entry, 16, model.copy_engine_fault_id(COPY_ENGINE_INSTANCE));
                put_word(entry, 36, LOGICAL_COPY_ENGINE_TYPE);
                put_word(entry, 40, COPY_ENGINE_INSTANCE);
                put_word(entry, 44, COPY_RUNLIST_PRI_BASE);
                put_word(entry, 48, 1);
                put_word(entry, 56, COPY_CHRAM_PRI_BASE);
                put_word(entry, 72 + added_engine_bytes, COPY_PBDMA_FAULT_ID);
                put_word(entry, 80 + added_engine_bytes, 1);
            }
            GRAPHICS_ENGINE_TYPE | copy_channel::GRAPHICS_COPY_ENGINE_TYPE if paired => {
                if engine_type == copy_channel::GRAPHICS_COPY_ENGINE_TYPE {
                    put_word(
                        entry,
                        16,
                        model.copy_engine_fault_id(GRAPHICS_COPY_ENGINE_INSTANCE),
                    );
                    put_word(entry, 36, LOGICAL_COPY_ENGINE_TYPE);
                    put_word(entry, 40, GRAPHICS_COPY_ENGINE_INSTANCE);
                    put_word(entry, 4, 1); // FIFO tag.
                    put_word(entry, 52, 1); // RL engine slot after GR0.
                }
                put_word(entry, 44, GRAPHICS_RUNLIST_PRI_BASE);
                put_word(entry, 48, 1);
                put_word(entry, 56, GRAPHICS_CHRAM_PRI_BASE);
                put_word(entry, 60, 1);
                let pbdma = 64 + added_engine_bytes;
                if r620 && model.is_gh100() {
                    // Hopper's GR and its paired copy engine share the runlist's two queues.
                    put_word(entry, pbdma, 1);
                    put_word(entry, pbdma + 4, 2);
                    put_word(entry, pbdma + 8, GRAPHICS_PBDMA_FAULT_ID);
                    put_word(entry, pbdma + 12, GRAPHICS_PBDMA_FAULT_ID + 1);
                    put_word(entry, pbdma + 16, 2);
                } else {
                    put_word(entry, pbdma + 8, GRAPHICS_PBDMA_FAULT_ID);
                    put_word(entry, pbdma + 16, 1);
                }
            }
            _ => {}
        }
    }
}

fn encode_kernel_interrupt_table(params: &mut [u8]) {
    let entries = [
        (GSP_ENGINE_INDEX, INVALID_INTERRUPT_VECTOR),
        (REPLAYABLE_FAULT_ENGINE_INDEX, REPLAYABLE_FAULT_VECTOR),
        (ACCESS_COUNTER_ENGINE_INDEX, ACCESS_COUNTER_VECTOR),
    ];
    put_word(params, 0, entries.len() as u32);
    for (index, (engine, vector)) in entries.into_iter().enumerate() {
        let offset = 4 + index * INTERRUPT_ENTRY_SIZE;
        params[offset..offset + 2].copy_from_slice(&engine.to_le_bytes());
        put_word(params, offset + 8, vector);
        put_word(params, offset + 12, INVALID_INTERRUPT_VECTOR);
    }

    // dev_vm_addendum.h specifies the GH100 category subtrees in this order:
    // default, engine stall, engine notification, runlist stall, runlist
    // notification, UVM owned, and UVM shared.
    for (destination, mask) in params[INTERRUPT_SUBTREE_MAP_OFFSET..]
        .chunks_exact_mut(8)
        .zip([
            0u64,
            1 << 3,
            1,
            1 << 4,
            1 << 5,
            1 << UVM_OWNED_SUBTREE,
            1 << 2,
        ])
    {
        destination.copy_from_slice(&mask.to_le_bytes());
    }
}

fn encode_pci_bar_info(params: &mut [u8], bar_offsets: [u64; 3], model: Model) {
    let sizes = nvidia_bar_sizes(model);
    put_word(params, 0, sizes.len() as u32);
    let rows = params[PCI_BAR_INFO_HEADER_SIZE..].chunks_exact_mut(PCI_BAR_INFO_ROW_SIZE);
    for (row, (size, offset)) in rows.zip(sizes.into_iter().zip(bar_offsets)) {
        put_word(row, 4, (size >> 20) as u32);
        row[8..16].copy_from_slice(&size.to_le_bytes());
        row[16..24].copy_from_slice(&offset.to_le_bytes());
    }
}

#[cfg(test)]
mod tests {
    mod fault_buffers;

    use std::fs::File;

    use rustix::fs::{memfd_create, MemfdFlags};
    use vfio_user::DmaMapFlags;

    use super::super::{PAGE, RPC_HEADER_SIZE};
    use super::*;

    fn reply_without_dma(rpc: &Rpc, sequence: u32) -> Option<(Vec<u8>, u32)> {
        reply(
            rpc,
            PciIdentity::GB202,
            [0; 3],
            &DmaMappings::default(),
            &mut None,
            &mut State::new(Model::RTX_5090),
            sequence,
        )
    }

    #[test]
    fn mig_gpu_import_restores_one_instance_and_rejects_invalid_or_duplicate_imports() {
        let mut request = Rpc {
            data: vec![0; PAGE],
            length: RPC_HEADER_SIZE + HEADER_SIZE + 80,
        };
        put_word(&mut request.data, 80, INTERNAL_CLIENT);
        put_word(&mut request.data, 84, INTERNAL_SUBDEVICE);
        put_word(&mut request.data, 88, MIG_IMPORT_GPU_INSTANCE);
        put_word(&mut request.data, 96, 80);
        put_word(&mut request.data, 120 + 60, 1);
        put_word(&mut request.data, 120 + 64, 1);
        put_word(&mut request.data, 120 + 72, MIG_VEID_COUNT);

        let mut state = State::new(Model::H100_PCIE);
        state.mig.enabled = true;
        let send = |request: &Rpc, state: &mut State| {
            reply(
                request,
                PciIdentity {
                    vendor: 0x10de,
                    device: 0x2331,
                    class: 0x030200,
                },
                [0; 3],
                &DmaMappings::default(),
                &mut None,
                state,
                1,
            )
            .unwrap()
            .1
        };

        put_word(&mut request.data, 120 + 64, 2);
        assert_eq!(send(&request, &mut state), NV_ERR_INVALID_ARGUMENT);
        assert_eq!(state.mig.gpu_instance, None);
        assert_eq!(state.mig.generation, 0);

        put_word(&mut request.data, 120 + 64, 1);
        assert_eq!(send(&request, &mut state), NV_OK);
        assert!(state.mig.gpu_instance.is_some());
        assert_eq!(state.mig.generation, 1);
        assert_eq!(send(&request, &mut state), NV_ERR_INVALID_STATE);
        assert_eq!(state.mig.generation, 1);
    }

    #[test]
    fn ccu_registers_only_the_expected_writable_device_buffer() {
        let file = File::from(memfd_create("ccu-test", MemfdFlags::CLOEXEC).unwrap());
        file.set_len(5 * PAGE as u64).unwrap();
        let address = 0x10_0000u64;
        let mut dma = DmaMappings::default();
        for page in 0..5 {
            dma.map(
                DmaMapFlags::READ | DmaMapFlags::WRITE,
                page * PAGE as u64,
                address + page * PAGE as u64,
                PAGE as u64,
                Some(file.try_clone().unwrap()),
            )
            .unwrap();
        }
        let mut request = Rpc {
            data: vec![0; PAGE],
            length: 216,
        };
        put_word(&mut request.data, 80, INTERNAL_CLIENT);
        put_word(&mut request.data, 84, INTERNAL_SUBDEVICE);
        put_word(&mut request.data, 88, 0x2080_0ab3);
        put_word(&mut request.data, 96, 144);
        request.data[120..128].copy_from_slice(&address.to_le_bytes());
        put_word(&mut request.data, 128, 16405);
        put_word(&mut request.data, 132, 16384);

        let mut state = State::new(Model::RTX_5090);
        put_word(&mut request.data, 136, 1);
        let send = |request: &Rpc, state: &mut State| {
            reply(
                request,
                PciIdentity::GB202,
                [0; 3],
                &dma,
                &mut None,
                state,
                1,
            )
            .unwrap()
            .1
        };
        assert_eq!(send(&request, &mut state), NV_ERR_INVALID_ARGUMENT);
        assert_eq!(state.ccu_buffer, None);
        put_word(&mut request.data, 136, 0);
        assert_eq!(send(&request, &mut state), NV_OK);
        assert_eq!(state.ccu_buffer, Some(address));

        request.length = 74;
        put_word(&mut request.data, 88, 0x2080_0ab4);
        put_word(&mut request.data, 96, 2);
        request.data[120..122].copy_from_slice(&[1, 0]);
        assert_eq!(send(&request, &mut state), NV_OK);
        assert_eq!(state.ccu_buffer, None);
    }

    #[test]
    fn user_shared_data_polling_accepts_an_empty_mask_only() {
        let mut request = Rpc {
            data: vec![0; PAGE],
            length: 88,
        };
        put_word(&mut request.data, 60, 76);
        put_word(&mut request.data, 72, 19);
        put_word(&mut request.data, 80, INTERNAL_CLIENT);
        put_word(&mut request.data, 84, INTERNAL_SUBDEVICE);
        put_word(&mut request.data, 88, 0x2080_0aff);
        put_word(&mut request.data, 96, 16);
        request.data[132..136].fill(0xff);

        for (mask, interval, expected_status, returned_interval) in [
            (0u64, 1000, 0, 1000),
            (0, 0, 0, 0),
            (1, 1000, 0x56, 0),
            (1 << 63, 1000, 0x56, 0),
        ] {
            request.data[120..128].copy_from_slice(&mask.to_le_bytes());
            put_word(&mut request.data, 128, interval);

            let (response, status) = reply_without_dma(&request, 20).unwrap();
            assert_eq!(status, expected_status, "polling mask {mask:#x}");
            assert_eq!(word(&response, 56), 88);
            assert_eq!(word(&response, 64), 0);
            assert_eq!(word(&response, 92), expected_status);
            assert_eq!(double_word(&response, 120), 0);
            assert_eq!(word(&response, 128), returned_interval);
            assert_eq!(&response[132..136], &[0; 4]);
        }
    }

    #[test]
    fn user_shared_data_init_requires_the_complete_writable_buffer() {
        let file = File::from(memfd_create("gsp-user-data-test", MemfdFlags::CLOEXEC).unwrap());
        file.set_len(PAGE as u64).unwrap();
        let writable = 0x1_0020_0000u64;
        let read_only = writable + PAGE as u64;
        let too_short = read_only + PAGE as u64;
        let mut dma = DmaMappings::default();
        for (address, access, size) in [
            (writable, DmaMapFlags::WRITE, 2608),
            (read_only, DmaMapFlags::READ, 2608),
            (too_short, DmaMapFlags::WRITE, 2607),
        ] {
            dma.map(access, 0, address, size, Some(file.try_clone().unwrap()))
                .unwrap();
        }

        let mut request = Rpc {
            data: vec![0; PAGE],
            length: 88,
        };
        put_word(&mut request.data, 60, 76);
        put_word(&mut request.data, 72, 18);
        put_word(&mut request.data, 80, INTERNAL_CLIENT);
        put_word(&mut request.data, 84, INTERNAL_SUBDEVICE);
        put_word(&mut request.data, 88, 0x2080_0afe);
        put_word(&mut request.data, 96, 16);

        for (init, address, expected) in [
            (1, writable, 0),
            (0, 0, 0),
            (1, read_only, 0x1e),
            (1, too_short, 0x1e),
            (1, writable + 1, 0x1e),
            (1, 0, 0x1e),
            (0, writable, 0x1f),
            (2, writable, 0x1f),
        ] {
            request.data[120..128].fill(0xff);
            request.data[120] = init;
            request.data[128..136].copy_from_slice(&address.to_le_bytes());

            let (response, status) = reply(
                &request,
                PciIdentity::GB202,
                [0; 3],
                &dma,
                &mut None,
                &mut State::new(Model::RTX_5090),
                19,
            )
            .unwrap();
            assert_eq!(status, expected, "init {init}, address {address:#x}");
            assert_eq!(word(&response, 56), 88);
            assert_eq!(word(&response, 64), 0);
            assert_eq!(word(&response, 92), expected);
            assert_eq!(&response[121..128], &[0; 7]);
            if expected == 0 {
                assert_eq!(response[120], init);
                assert_eq!(double_word(&response, 128), address);
            } else {
                assert_eq!(&response[120..136], &[0; 16]);
            }
        }
    }

    #[test]
    fn rejects_malformed_chip_info_and_preserves_unknown_controls() {
        let mut request = Rpc {
            data: vec![0; PAGE],
            length: 160,
        };
        put_word(&mut request.data, 88, 0x2080_0a35);
        assert!(reply_without_dma(&request, 0).is_none());

        put_word(&mut request.data, 88, 0x2080_0a36);
        put_word(&mut request.data, 96, 87);
        let (response, _) = reply_without_dma(&request, 0).unwrap();
        assert_eq!(word(&response, 64), 0x25);
        assert_eq!(word(&response, 56), 32);

        put_word(&mut request.data, 96, 88);
        let (response, _) = reply_without_dma(&request, 0).unwrap();
        assert_eq!(word(&response, 64), 0);
        assert_eq!(word(&response, 92), 0x23);
        assert_eq!(&response[120..208], &[0; 88]);

        put_word(&mut request.data, 80, 0xc1e0_0000);
        let (response, _) = reply_without_dma(&request, 0).unwrap();
        assert_eq!(word(&response, 64), 0);
        assert_eq!(word(&response, 92), 0x33);
    }

    #[test]
    fn returns_discovery_parameters_with_exact_lengths() {
        for (command, size, pages, words) in [
            (0x2080_01b0, 1284, 1, &[][..]),
            (
                0x2080_0a40,
                24580,
                7,
                &[1, 69, 4, 0x13, 0, 0, 1, 0, 0x0030_0000][..],
            ),
            (0x2080_0af3, 2, 1, &[][..]),
            (0x2080_0aac, 4, 1, &[][..]),
            (0x2080_2a08, 4, 1, &[4096][..]),
        ] {
            let mut request = Rpc {
                data: vec![0; pages * PAGE],
                length: 72 + size,
            };
            put_word(&mut request.data, 60, 76);
            put_word(&mut request.data, 72, 5);
            put_word(&mut request.data, 80, 0xc1e0_0000);
            put_word(&mut request.data, 84, 0xabcd_2080);
            put_word(&mut request.data, 88, command);
            put_word(&mut request.data, 96, size as u32);
            request.data[120..120 + size].fill(0xff);

            let (response, status) = reply_without_dma(&request, 6).unwrap();
            assert_eq!(status, 0);
            assert_eq!(word(&response, 40), pages as u32);
            assert_eq!(word(&response, 56), (72 + size) as u32);
            assert_eq!(word(&response, 60), 76);
            assert_eq!(word(&response, 72), 5);
            assert_eq!(word(&response, 88), command);
            assert_eq!(word(&response, 92), 0);
            assert_eq!(word(&response, 96), size as u32);
            for (index, &expected) in words.iter().enumerate() {
                assert_eq!(word(&response, 120 + 4 * index), expected);
            }
            assert!(
                response[120 + 4 * words.len()..(120 + size).next_multiple_of(8)]
                    .iter()
                    .all(|&byte| byte == 0)
            );
        }
    }

    #[test]
    fn reports_nvlink_and_display_as_unavailable_in_the_control_status() {
        for (command, size, sequence) in [(0x2080_0a87, 1056, 7), (0x2080_0a4b, 4, 13)] {
            let mut request = Rpc {
                data: vec![0; PAGE],
                length: 72 + size,
            };
            put_word(&mut request.data, 60, 76);
            put_word(&mut request.data, 72, sequence);
            put_word(&mut request.data, 80, 0xc1e0_0000);
            put_word(&mut request.data, 84, 0xabcd_2080);
            put_word(&mut request.data, 88, command);
            put_word(&mut request.data, 96, size as u32);
            request.data[120..120 + size].fill(0xff);

            let (response, status) = reply_without_dma(&request, 8).unwrap();
            assert_eq!(status, 0x56);
            assert_eq!(word(&response, 56), (72 + size) as u32);
            assert_eq!(word(&response, 60), 76);
            assert_eq!(word(&response, 64), 0);
            assert_eq!(word(&response, 72), sequence);
            assert_eq!(word(&response, 88), command);
            assert_eq!(word(&response, 92), 0x56);
            assert_eq!(word(&response, 96), size as u32);
            assert!(response[120..120 + size].iter().all(|&byte| byte == 0));
        }
    }

    #[test]
    fn fifo_table_distinguishes_the_graphics_copy_engine_and_standalone_copy_engine() {
        let mut request = Rpc {
            data: vec![0; PAGE],
            length: 3284,
        };
        put_word(&mut request.data, 60, 76);
        put_word(&mut request.data, 72, 9);
        put_word(&mut request.data, 80, 0xc1e0_0000);
        put_word(&mut request.data, 84, 0xabcd_2080);
        put_word(&mut request.data, 88, 0x2080_1112);
        put_word(&mut request.data, 96, 3212);
        request.data[120..3332].fill(0xff);

        put_word(&mut request.data, 120, 0);
        let (first, status) = reply_without_dma(&request, 10).unwrap();
        assert_eq!(status, 0);
        assert_eq!(word(&first, 56), 3284);
        assert_eq!(word(&first, 72), 9);
        assert_eq!(word(&first, 120), 0);
        assert_eq!(word(&first, 124), 4);
        assert_eq!(first[128], 0);
        let graphics = &first[132..232];
        let graphics_copy = &first[232..332];
        let standalone_copy = &first[332..432];
        let software = &first[432..532];

        assert_eq!(word(graphics, 0), 0xd334_df00);
        assert_eq!(word(graphics, 8), 1);
        assert_eq!(word(graphics, 32), 84);
        assert_eq!(word(graphics, 72), GRAPHICS_PBDMA_FAULT_ID);
        assert_eq!(&graphics[84..87], b"GR\0");

        assert_eq!(word(graphics_copy, 8), 9);
        assert_eq!(word(graphics_copy, 12), word(graphics, 12));
        assert_eq!(word(graphics_copy, 16), 65);
        assert_eq!(word(graphics_copy, 44), word(graphics, 44));

        assert_eq!(word(standalone_copy, 0), 0x793c_eb04);
        assert_eq!(word(standalone_copy, 8), 13);
        assert_eq!(word(standalone_copy, 12), 1);
        assert_eq!(word(standalone_copy, 16), 69);
        assert_eq!(word(standalone_copy, 32), 19);
        assert_eq!(word(standalone_copy, 48), 1);
        assert_eq!(word(standalone_copy, 72), 85);
        assert_eq!(word(standalone_copy, 80), 1);
        assert_eq!(&standalone_copy[84..87], b"CE\0");

        assert_eq!(word(software, 0), 0x95a6_f500);
        assert_eq!(word(software, 8), 0x2d);
        assert_eq!(word(software, 48), 0);
        assert_eq!(word(software, 80), 0);
        assert_eq!(&software[84..87], b"SW\0");
        assert!(first[532..3332].iter().all(|&byte| byte == 0));

        put_word(&mut request.data, 120, 32);
        let (later, status) = reply_without_dma(&request, 10).unwrap();
        assert_eq!(status, 0);
        assert_eq!(word(&later, 120), 32);
        assert!(later[124..3332].iter().all(|&byte| byte == 0));

        for base in [1, 256] {
            put_word(&mut request.data, 120, base);
            let (invalid, status) = reply_without_dma(&request, 10).unwrap();
            assert_eq!(status, 0x1f);
            assert_eq!(word(&invalid, 64), 0);
            assert_eq!(word(&invalid, 92), 0x1f);
        }
    }

    #[test]
    fn fifo_channel_counts_cover_the_graphics_and_copy_runlists() {
        let mut request = Rpc {
            data: vec![0; PAGE],
            length: 80,
        };
        put_word(&mut request.data, 60, 76);
        put_word(&mut request.data, 80, 0xc1e0_0000);
        put_word(&mut request.data, 84, 0xabcd_2080);
        put_word(&mut request.data, 88, 0x2080_0a61);
        put_word(&mut request.data, 96, 8);

        put_word(&mut request.data, 124, u32::MAX);
        let (response, status) = reply_without_dma(&request, 17).unwrap();
        assert_eq!(status, 0);
        assert_eq!(word(&response, 56), 80);
        assert_eq!(word(&response, 64), 0);
        assert_eq!(word(&response, 92), 0);
        assert_eq!(word(&response, 120), 0);
        assert_eq!(word(&response, 124), 32);

        put_word(&mut request.data, 120, 1);
        let (response, status) = reply_without_dma(&request, 17).unwrap();
        assert_eq!(status, 0);
        assert_eq!(word(&response, 120), 1);
        assert_eq!(word(&response, 124), 32);

        put_word(&mut request.data, 120, 2);
        let (response, status) = reply_without_dma(&request, 17).unwrap();
        assert_eq!(status, 0x1f);
        assert_eq!(word(&response, 64), 0);
        assert_eq!(word(&response, 92), 0x1f);
        assert_eq!(&response[120..128], &[0; 8]);
    }

    #[test]
    fn kernel_interrupt_table_routes_uvm_in_a_single_owned_leaf() {
        let mut request = Rpc {
            data: vec![0; PAGE],
            length: 2184,
        };
        put_word(&mut request.data, 60, 76);
        put_word(&mut request.data, 72, 10);
        put_word(&mut request.data, 80, 0xc1e0_0000);
        put_word(&mut request.data, 84, 0xabcd_2080);
        put_word(&mut request.data, 88, 0x2080_0a5c);
        put_word(&mut request.data, 96, 2112);
        request.data[120..2232].fill(0xff);

        let (response, status) = reply_without_dma(&request, 11).unwrap();
        assert_eq!(status, 0);
        assert_eq!(word(&response, 56), 2184);
        assert_eq!(word(&response, 72), 10);
        assert_eq!(word(&response, 88), 0x2080_0a5c);
        assert_eq!(word(&response, 96), 2112);
        assert_eq!(word(&response, 120), 3);
        assert_eq!(&response[124..126], &50u16.to_le_bytes());
        assert_eq!(word(&response, 128), 0);
        assert_eq!(word(&response, 132), u32::MAX);
        assert_eq!(word(&response, 136), u32::MAX);
        assert_eq!(&response[140..142], &59u16.to_le_bytes());
        assert_eq!(&response[156..158], &60u16.to_le_bytes());
        let replayable_fault = word(&response, 148);
        let access_counter = word(&response, 164);
        assert_ne!(replayable_fault, access_counter);
        assert_eq!(replayable_fault / 32, access_counter / 32);
        let owned = double_word(&response, 2176 + 5 * 8);
        let shared = double_word(&response, 2176 + 6 * 8);
        assert_eq!(owned, 1u64 << (access_counter / 64));
        assert_eq!(shared.count_ones(), 1);
        assert_eq!(owned & shared, 0);
    }

    #[test]
    fn static_memory_config_explicitly_disables_compression() {
        let mut request = Rpc {
            data: vec![0; PAGE],
            length: 112,
        };
        put_word(&mut request.data, 60, 76);
        put_word(&mut request.data, 72, 11);
        put_word(&mut request.data, 80, 0xc1e0_0000);
        put_word(&mut request.data, 84, 0xabcd_2080);
        put_word(&mut request.data, 88, 0x2080_0a1c);
        put_word(&mut request.data, 96, 40);
        request.data[120..160].fill(0xff);

        let (response, status) = reply_without_dma(&request, 12).unwrap();
        assert_eq!(status, 0);
        assert_eq!(word(&response, 56), 112);
        assert_eq!(word(&response, 72), 11);
        assert_eq!(word(&response, 88), 0x2080_0a1c);
        assert_eq!(word(&response, 96), 40);
        let mut expected = [0; 40];
        expected[3..5].fill(1);
        assert_eq!(&response[120..160], &expected);
    }
}
