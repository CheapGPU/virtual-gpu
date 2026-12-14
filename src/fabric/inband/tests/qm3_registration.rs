/* SPDX-License-Identifier: MIT */

use super::*;

impl GpuEndpoint {
    pub(crate) fn complete_test_qm3_registration(&self, clid: u32, alid: u16) {
        let pending = self.pending_probe().expect("GPU registration is pending");
        let request_id = u64::from_le_bytes(pending[2..10].try_into().unwrap());
        let mut body = [0; PROBE_RESPONSE_SIZE];
        body[87..91].copy_from_slice(&clid.to_le_bytes());
        assert!(self.receive_managed_probe(request_id, 0, &body, Some((clid, alid))));
    }
}
