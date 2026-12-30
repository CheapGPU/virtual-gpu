"""Verify complete RC SEND payloads through Ubuntu's rdma-core Pyverbs."""

import socket
import struct
import sys
import time

from pyverbs import libibverbs_enums as verbs
from pyverbs.addr import AHAttr
from pyverbs.cq import CQ
from pyverbs.device import Context
from pyverbs.mr import MR
from pyverbs.pd import PD
from pyverbs.qp import QP, QPAttr, QPCap, QPInitAttr
from pyverbs.wr import SGE, RecvWR, SendWR

CONTROL_PORT = 18516
SIZE = 8192
QPN_LID_PSN = struct.Struct("!IHI")


def pattern(lid):
    return bytes((index * 17 + (index // 256) * 13 + lid * 71) % 256 for index in range(SIZE))


def verify(sock, device, lid):
    with Context(name=device) as ctx, PD(ctx) as pd, CQ(ctx, 4) as cq:
        access = verbs.ibv_access_flags.IBV_ACCESS_LOCAL_WRITE
        with MR(pd, SIZE, access) as tx, MR(pd, SIZE, access) as rx:
            qia = QPInitAttr(
                qp_type=verbs.ibv_qp_type.IBV_QPT_RC, scq=cq, rcq=cq, cap=QPCap(max_recv_wr=1)
            )
            with QP(pd, qia) as qp, sock.makefile("rb") as control:
                psn = 1000 * lid
                sock.sendall(QPN_LID_PSN.pack(qp.qp_num, lid, psn))
                remote_qpn, remote_lid, remote_psn = QPN_LID_PSN.unpack(
                    control.read(QPN_LID_PSN.size),
                )
                if remote_lid != 3 - lid:
                    raise RuntimeError(f"Unexpected peer LID {remote_lid}")

                attr = QPAttr()
                attr.ah_attr = AHAttr(dlid=remote_lid)
                attr.dest_qp_num = remote_qpn
                attr.rq_psn = remote_psn
                attr.sq_psn = psn
                qp.to_rts(attr)
                rx.write(bytes(SIZE), SIZE)
                qp.post_recv(RecvWR(wr_id=1, num_sge=1, sg=[SGE(rx.buf, SIZE, rx.lkey)]))
                # Both receive buffers have been posted before either guest sends.
                sock.sendall(b"R")
                if control.read(1) != b"R":
                    raise RuntimeError("Peer did not post a receive")

                tx.write(pattern(lid), SIZE)
                qp.post_send(SendWR(wr_id=2, num_sge=1, sg=[SGE(tx.buf, SIZE, tx.lkey)]))
                pending = {1: verbs.ibv_wc_opcode.IBV_WC_RECV, 2: verbs.ibv_wc_opcode.IBV_WC_SEND}
                while pending:
                    _, completions = cq.poll(2)
                    for wc in completions:
                        if (
                            wc.status != verbs.ibv_wc_status.IBV_WC_SUCCESS
                            or wc.opcode != pending.pop(wc.wr_id, None)
                        ):
                            raise RuntimeError(f"Unexpected RC completion {wc}")
                        if wc.wr_id == 1 and wc.byte_len != SIZE:
                            raise RuntimeError(f"Received {wc.byte_len} bytes, expected {SIZE}")
                    if not completions:
                        time.sleep(0.001)
                if rx.read(SIZE, 0) != pattern(remote_lid):
                    raise RuntimeError("RC receive payload differs from the peer's byte pattern")

    print(f"CX7_RDMA_PAYLOAD_VERIFIED endpoint={lid} bytes={SIZE}", flush=True)


if __name__ == "__main__":
    lid, name = int(sys.argv[1]), sys.argv[2]
    if lid == 1:
        with socket.create_server(("192.0.2.1", CONTROL_PORT)) as listener:
            connection, _ = listener.accept()
            with connection:
                verify(connection, name, lid)
    else:
        with socket.create_connection(("192.0.2.1", CONTROL_PORT)) as connection:
            verify(connection, name, lid)
