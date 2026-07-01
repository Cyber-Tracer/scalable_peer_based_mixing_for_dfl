import logging
from typing import TYPE_CHECKING

from sphinxmix.SphinxClient import Relay_flag, Dest_flag, Surb_flag, receive_forward, pack_message
from sphinxmix.SphinxParams import SphinxParams

from communication.packages import deserialize_msg, PackageType
from communication.peer_session import find_session_by_surb
from metrics.node_metrics import metrics, MetricField
from metrics import wiretap
from utils.exception_decorator import log_exceptions

if TYPE_CHECKING:
    from communication.message_store import MessageStore
    from communication.peer_session import PeerSession
    from communication.sphinx.sphinx_router import SphinxRouter
    from communication.sphinx.sphinx_transport import SphinxTransport


class PacketRouter:
    def __init__(
            self,
            node_id: int,
            params: SphinxParams,
            sphinx_router: "SphinxRouter",
            message_store: "MessageStore",
            sessions: "dict[int, PeerSession]",
            sphinx_transport: "SphinxTransport",
    ):
        self._node_id = node_id
        self._params = params
        self._sphinx_router = sphinx_router
        self._message_store = message_store
        self._sessions = sessions
        self._sphinx_transport = sphinx_transport

    @log_exceptions
    async def on_packet_received(self, data: bytes, peer_id: int) -> None:
        metrics().increment(MetricField.TOTAL_MBYTES_RECEIVED, len(data) / 1048576)
        metrics().increment(MetricField.TOTAL_MSG_RECEIVED)

        # E2 trace: a passive observer sees every overlay edge crossing (predecessor
        # -> this node), the packet size, and a per-hop wire hash. Covers and real
        # packets are indistinguishable here, by design.
        win = None
        if wiretap.enabled():
            win = wiretap.wire_hash(data)
            wiretap.obs(frm=peer_id, to=self._node_id, size=len(data), wire=win)

        try:
            routing, header, delta, mac_key = await self._sphinx_router.process_incoming(data)
        except Exception as e:
            logging.warning(f"PacketRouter: Failed to decrypt packet from peer {peer_id}: {e}")
            return

        try:
            await self._handle_routing_decision(routing, header, delta, mac_key, peer_id, win)
        except Exception as e:
            logging.exception(f"PacketRouter: Error handling routing decision from peer {peer_id}: {e}")

    @log_exceptions
    async def _handle_routing_decision(self, routing, header, delta, mac_key, peer_id=None, win=None) -> None:
        flag = routing[0]

        if flag == Relay_flag:
            await self._handle_relay(routing, header, delta, peer_id, win)

        elif flag == Dest_flag:
            await self._handle_destination(delta, mac_key, peer_id)

        elif flag == Surb_flag:
            await self._handle_surb(routing, delta)

        else:
            logging.warning(f"PacketRouter: Unexpected routing flag: {flag}")

    async def _handle_relay(self, routing, header, delta, peer_id=None, win=None) -> None:
        next_hop = routing[1]
        msg = pack_message(self._params, (header, delta))

        # E2 trace: a compromised relay can link its own input to its output, so it
        # reveals the (predecessor -> r -> next_hop) path segment.
        if wiretap.is_compromised():
            wiretap.relay(frm=peer_id, nxt=next_hop, win=win, wout=wiretap.wire_hash(msg))

        await self._sphinx_transport.on_forward_packet(next_hop=next_hop, packet_data=msg)

    async def _handle_destination(self, delta, mac_key, peer_id=None) -> None:
        _, payload_data = receive_forward(self._params, mac_key, delta)
        nymtuple, payload = payload_data

        fragment = deserialize_msg(payload)
        package_type = fragment.get("type")

        if package_type == PackageType.COVER:
            metrics().increment(MetricField.COVERS_RECEIVED)
            return

        if package_type == PackageType.PROBE:
            metrics().increment(MetricField.PROBES_RECEIVED)
            await self._sphinx_transport.on_surb_reply_needed(nymtuple=nymtuple)
            return

        is_dup = self._message_store.is_duplicate(payload)

        if is_dup:
            metrics().increment(MetricField.RECEIVED_DUPLICATE_MSG)
        else:
            round_id = fragment.get("round")
            if round_id is None:
                logging.debug("PacketRouter: model fragment missing round, dropping")
            else:
                metrics().increment(MetricField.FRAGMENTS_RECEIVED)
                # E2 oracle: ground-truth (uid, true origin) for the delivered target,
                # plus its last-hop predecessor. These fields rode inside the onion and
                # were never visible to the attacker; used only for offline scoring.
                if wiretap.enabled():
                    wiretap.deliver(
                        frm=peer_id,
                        uid=fragment.get("__e2_uid__"),
                        origin=fragment.get("__e2_origin__"),
                        round_id=round_id,
                    )
                self._message_store.enqueue_incoming(fragment, round_id)

        # ack even on dups, the sender's first ack may have been lost
        await self._sphinx_transport.on_surb_reply_needed(nymtuple=nymtuple)

    async def _handle_surb(self, routing, delta) -> None:
        surb_id = routing[2]
        metrics().increment(MetricField.SURB_RECEIVED)

        msg = self._sphinx_router.decrypt_surb(delta, surb_id)
        if msg is None:
            return

        session = find_session_by_surb(self._sessions, surb_id)
        if session is None:
            return
        rtt = session.record_surb_ack(surb_id)
        if rtt is not None:
            self._message_store.record_rtt(rtt)
