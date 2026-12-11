/* SPDX-License-Identifier: MIT */

// One host channel adapter and one virtual switch on an InfiniBand management
// link. SMP attribute layouts follow ib_smi.h and rdma-core's libibmad fields.
pub(crate) const MAD_SIZE: usize = 256;
const ATTRIBUTE_SIZE: usize = 64;
const SUBNET_DIRECTED_ROUTE: u8 = 0x81;
const NODE_DESCRIPTION: u16 = 0x0010;
const NODE_INFO: u16 = 0x0011;
const SWITCH_INFO: u16 = 0x0012;
const PORT_INFO: u16 = 0x0015;
const PKEY_TABLE: u16 = 0x0016;
const LINEAR_FORWARDING_TABLE: u16 = 0x0019;
const UNSUPPORTED: u8 = 0x0c;
const INVALID_FIELD: u8 = 0x1c;
const PKEY_ENTRIES: u16 = 128;
const LFT_ENTRIES: u16 = 256;
const NO_ROUTE: u8 = 0xff;
pub(crate) const HOST_GUID: u64 = 0x0200_0000_0000_0001;
pub(crate) const HOST_PORT_GUID: u64 = 0x0200_0000_0000_0002;
const SWITCH_GUID: u64 = 0x0200_0000_0000_0100;
pub(crate) const PREFIX: u64 = 0xfe80_0000_0000_0000;
pub(crate) const DEFAULT_PKEY: u16 = 0xffff;

pub(crate) struct Port {
    pub(crate) cap_flags: u32,
    pub(crate) lid: u16,
    pub(crate) sm_lid: u16,
    pub(crate) state: u8,
    pub(crate) lmc: u8,
    pub(crate) sm_sl: u8,
    pub(crate) subnet_timeout: u8,
    pkeys: [u16; PKEY_ENTRIES as usize],
}

impl Default for Port {
    fn default() -> Self {
        let mut pkeys = [0; PKEY_ENTRIES as usize];
        pkeys[0] = DEFAULT_PKEY;
        Self {
            cap_flags: 0,
            lid: 0,
            sm_lid: 0,
            state: 2, // Init.
            lmc: 0,
            sm_sl: 0,
            subnet_timeout: 0,
            pkeys,
        }
    }
}

impl Port {
    pub(crate) fn pkey(&self, index: usize) -> Option<u16> {
        self.pkeys.get(index).copied()
    }

    pub(crate) fn smp(&mut self, request: &[u8; MAD_SIZE]) -> Option<[u8; MAD_SIZE]> {
        if request[7] != 0 {
            return None;
        }
        let message = Request::parse(request)?;
        let result = match (message.attribute, message.modifier, message.set) {
            (PORT_INFO, 0 | 1, _) => self.port_info(message, 1),
            (PKEY_TABLE, block, _) => self.pkey_table(message, block),
            (NODE_INFO | NODE_DESCRIPTION, 0, false) => Ok(node_data(message.attribute, false)),
            _ => Err(UNSUPPORTED),
        };
        Some(message.reply(result))
    }

    fn port_info(&mut self, message: Request<'_>, port: u8) -> AttributeResult {
        if message.set {
            let data = &message.packet[64..128];
            let lid = half(data, 16);
            let sm_lid = half(data, 18);
            let state = data[32] & 0xf;
            if lid >= 0xc000 || sm_lid >= 0xc000 || state > 4 {
                return Err(INVALID_FIELD);
            }
            self.lid = lid;
            self.sm_lid = sm_lid;
            if state != 0 {
                self.state = state;
            }
            self.lmc = data[34] & 7;
            self.sm_sl = data[36] & 0xf;
            self.subnet_timeout = data[51] & 0x1f;
        }
        let mut data = [0; ATTRIBUTE_SIZE];
        data[8..16].copy_from_slice(&PREFIX.to_be_bytes());
        data[16..18].copy_from_slice(&self.lid.to_be_bytes());
        data[18..20].copy_from_slice(&self.sm_lid.to_be_bytes());
        data[20..24].copy_from_slice(&self.cap_flags.to_be_bytes());
        data[28..32].copy_from_slice(&[port, 2, 2, 2]);
        data[32] = 0x40 | self.state; // QDR compatibility speed.
        data[33] = 0x52; // Physical LinkUp, Polling default.
        data[34] = self.lmc;
        data[35] = 0x44;
        data[36] = 0x50 | self.sm_sl; // Neighbor MTU 4096.
        data[37] = 0x10; // One data VL.
        data[41] = 5; // Maximum MTU 4096.
        data[43] = 0x10; // One operational VL.
        data[51] = self.subnet_timeout;
        Ok(data)
    }

    fn pkey_table(&mut self, message: Request<'_>, block: u32) -> AttributeResult {
        const PER_BLOCK: usize = ATTRIBUTE_SIZE / 2;
        if block >= u32::from(PKEY_ENTRIES) / PER_BLOCK as u32 {
            return Err(INVALID_FIELD);
        }
        let first = block as usize * PER_BLOCK;
        let keys = &mut self.pkeys[first..first + PER_BLOCK];
        let mut data = [0; ATTRIBUTE_SIZE];
        for (i, key) in keys.iter_mut().enumerate() {
            if message.set {
                *key = half(message.packet, 64 + i * 2);
            }
            data[i * 2..i * 2 + 2].copy_from_slice(&key.to_be_bytes());
        }
        Ok(data)
    }
}

pub(crate) struct ManagementSwitch {
    ports: [Port; 2], // Management port 0 and directly attached external port 1.
    lft: [u8; LFT_ENTRIES as usize],
    lft_top: u16,
    lifetime: u8,
    port_state_change: bool,
}

impl Default for ManagementSwitch {
    fn default() -> Self {
        Self {
            ports: Default::default(),
            lft: [NO_ROUTE; LFT_ENTRIES as usize],
            lft_top: 0,
            lifetime: 0,
            port_state_change: false,
        }
    }
}

impl ManagementSwitch {
    pub(crate) fn smp(&mut self, request: &[u8; MAD_SIZE]) -> Option<[u8; MAD_SIZE]> {
        if request[1] != SUBNET_DIRECTED_ROUTE || request[6..8] != [1, 1] || request[129] != 1 {
            return None;
        }
        let message = Request::parse(request)?;
        let result = match (message.attribute, message.modifier, message.set) {
            (NODE_INFO | NODE_DESCRIPTION, 0, false) => Ok(node_data(message.attribute, true)),
            (SWITCH_INFO, 0, _) => self.switch_info(message),
            (PORT_INFO, port @ 0..=1, _) => {
                let port_state = &mut self.ports[port as usize];
                let previous = port_state.state;
                let result = port_state.port_info(message, port as u8);
                self.port_state_change |= previous != port_state.state;
                result
            }
            (PKEY_TABLE, modifier, _) if modifier >> 16 <= 1 => {
                self.ports[(modifier >> 16) as usize].pkey_table(message, modifier & 0xffff)
            }
            (LINEAR_FORWARDING_TABLE, block, _) => self.linear_forwarding_table(message, block),
            _ => Err(UNSUPPORTED),
        };
        let mut response = message.reply(result);
        response[193] = 1; // Return path starts on the switch ingress port.
        Some(response)
    }

    fn switch_info(&mut self, message: Request<'_>) -> AttributeResult {
        if message.set {
            let data = &message.packet[64..128];
            let lft_top = half(data, 6);
            if lft_top >= LFT_ENTRIES {
                return Err(INVALID_FIELD);
            }
            self.lft_top = lft_top;
            self.lifetime = data[11] >> 3;
            if data[11] & 4 != 0 {
                self.port_state_change = false;
            }
        }
        let mut data = [0; ATTRIBUTE_SIZE];
        data[..2].copy_from_slice(&LFT_ENTRIES.to_be_bytes());
        data[6..8].copy_from_slice(&self.lft_top.to_be_bytes());
        data[11] = (self.lifetime << 3) | (u8::from(self.port_state_change) << 2);
        Ok(data)
    }

    fn linear_forwarding_table(&mut self, message: Request<'_>, block: u32) -> AttributeResult {
        if block >= u32::from(LFT_ENTRIES) / ATTRIBUTE_SIZE as u32 {
            return Err(INVALID_FIELD);
        }
        let first = block as usize * ATTRIBUTE_SIZE;
        let entries = &mut self.lft[first..first + ATTRIBUTE_SIZE];
        if message.set {
            let data = &message.packet[64..128];
            if !data.iter().all(|&port| matches!(port, 0 | 1 | NO_ROUTE)) {
                return Err(INVALID_FIELD);
            }
            entries.copy_from_slice(data);
        }
        Ok(entries.try_into().unwrap())
    }
}

type AttributeResult = Result<[u8; ATTRIBUTE_SIZE], u8>;

#[derive(Clone, Copy)]
struct Request<'a> {
    packet: &'a [u8; MAD_SIZE],
    attribute: u16,
    modifier: u32,
    set: bool,
}

impl<'a> Request<'a> {
    fn parse(packet: &'a [u8; MAD_SIZE]) -> Option<Self> {
        if packet[0] != 1
            || !matches!(packet[1], 1 | SUBNET_DIRECTED_ROUTE)
            || packet[2] != 1
            || !matches!(packet[3], 1 | 2)
        {
            return None;
        }
        Some(Self {
            packet,
            attribute: half(packet, 16),
            modifier: u32::from_be_bytes(packet[20..24].try_into().unwrap()),
            set: packet[3] == 2,
        })
    }

    fn reply(self, result: AttributeResult) -> [u8; MAD_SIZE] {
        let mut response = *self.packet;
        response[3] = 0x81; // GetResponse.
        response[4] = if self.packet[1] == SUBNET_DIRECTED_ROUTE {
            0x80
        } else {
            0
        };
        response[5] = result.as_ref().err().copied().unwrap_or(0);
        response[64..128].copy_from_slice(&result.unwrap_or([0; ATTRIBUTE_SIZE]));
        response
    }
}

fn node_data(attribute: u16, switch: bool) -> [u8; ATTRIBUTE_SIZE] {
    let mut data = [0; ATTRIBUTE_SIZE];
    if attribute == NODE_DESCRIPTION {
        let name: &[u8] = if switch {
            b"Virtual NVLink 5 NVSwitch"
        } else {
            b"Virtual CX7 Bridge"
        };
        data[..name.len()].copy_from_slice(name);
    } else {
        let (kind, node, port, id, oui) = if switch {
            (2, SWITCH_GUID, SWITCH_GUID, 0u16, [0, 0, 0])
        } else {
            (1, HOST_GUID, HOST_PORT_GUID, 0x1021u16, [0, 2, 0xc9])
        };
        data[..4].copy_from_slice(&[1, 1, kind, 1]);
        data[4..12].copy_from_slice(&node.to_be_bytes());
        data[12..20].copy_from_slice(&node.to_be_bytes());
        data[20..28].copy_from_slice(&port.to_be_bytes());
        data[28..30].copy_from_slice(&PKEY_ENTRIES.to_be_bytes());
        data[30..32].copy_from_slice(&id.to_be_bytes());
        data[36] = 1;
        data[37..40].copy_from_slice(&oui);
    }
    data
}

fn half(data: &[u8], offset: usize) -> u16 {
    u16::from_be_bytes(data[offset..offset + 2].try_into().unwrap())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn invalid_lft_write_preserves_the_installed_routes() {
        let mut switch = ManagementSwitch::default();
        let mut request = [0; MAD_SIZE];
        request[..4].copy_from_slice(&[1, SUBNET_DIRECTED_ROUTE, 1, 2]);
        request[6..8].copy_from_slice(&[1, 1]);
        request[16..18].copy_from_slice(&LINEAR_FORWARDING_TABLE.to_be_bytes());
        request[129] = 1;
        request[64..128].fill(NO_ROUTE);
        request[65] = 1;
        assert_eq!(switch.smp(&request).unwrap()[5], 0);

        request[65..67].copy_from_slice(&[0, 2]); // Port 2 does not exist.
        assert_eq!(switch.smp(&request).unwrap()[5], INVALID_FIELD);
        request[3] = 1;
        let readback = switch.smp(&request).unwrap();
        assert_eq!(readback[64..67], [NO_ROUTE, 1, NO_ROUTE]);
    }
}
